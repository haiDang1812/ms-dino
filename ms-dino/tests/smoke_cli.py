"""Smoke test for the three CLI stages — no GPU, no weights, no dataset.

Drives ``cmd_fit`` / ``cmd_infer`` / ``cmd_run`` through ``cli.main`` with a
stub encoder and a generated dataset, so everything except the GPU math is
executed: argument wiring, category discovery, config overrides, the bank
provenance guard, output paths, resume, and logging.

Not a pytest module — run it directly, because it owns the process (it
monkey-patches ``cli.Pipeline`` and mutates ``config``):

    python tests/smoke_cli.py

It exists because three defects on the default happy path survived unit tests
and only this caught them:

  1. ``infer`` without ``--splits`` passed the ``(bad, good, gt_for)`` tuple of
     ``find_test_split`` where a split *name* was needed — TypeError on every
     default invocation. Fixed by ``data.default_test_split``.
  2. ``build_pipeline`` read ``args.sam``, which only the infer/run subparsers
     define, so ``fit`` died with AttributeError before doing anything.
  3. Output paths used the basename alone, so ``test_public/good/000_regular``
     and ``test_public/bad/000_regular`` overwrote each other — half the
     predictions silently lost.
"""
import os, sys, types, shutil, tempfile, traceback
sys.path.insert(0, os.getcwd())
import numpy as np
from PIL import Image
import torch

import msdinosam.cli as cli
from msdinosam import config
from msdinosam.pipeline import CategoryModel, fit_meta

CATS = ['can', 'vial']
FAKE_BACKBONE = types.SimpleNamespace(name='v3_large', patch=16)


class FakePipeline:
    """Same surface cli.py touches; no weights, no CUDA."""
    def __init__(self, device='cpu', model=None, layers=None, sam=None,
                 enc_batch=None, load_sam_model=True):
        self.device = 'cpu'
        self.backbone = FAKE_BACKBONE
        self.layers = [4, 6, 8, 10, 12, 14, 16, 18]
        self.sam_loaded = load_sam_model
        FakePipeline.sam_loads.append(load_sam_model)

    sam_loads = []

    def fit_meta(self, scales=None, bank_size=None, cand_size=None,
                 max_train=None, n_val=None, seed=0):
        return fit_meta(self.backbone, self.layers, scales, bank_size,
                        cand_size, max_train, n_val, seed)

    def fit_category(self, root, scales=None, bank_size=None, cand_size=None,
                     max_train=None, n_val=None, seed=0, log=print):
        assert os.path.isdir(os.path.join(root, 'train', 'good')), root
        scales = scales or list(config.SCALES)
        log('  building banks (stub)')
        meta = self.fit_meta(scales, bank_size, cand_size, max_train, n_val, seed)
        meta.update({'n_bank_images': 20, 'n_held': 4, 'fitted_at': 'stub',
                     'fit_seconds': 0.0})
        return CategoryModel(banks=[torch.zeros(8, 16) for _ in scales],
                             stats=[(0.0, 1.0)] * len(scales),
                             threshold=0.5, scales=list(scales),
                             overlap=config.OVERLAP, meta=meta)

    def fit_or_load(self, *a, **k):
        from msdinosam.pipeline import Pipeline
        return Pipeline.fit_or_load(self, *a, **k)

    def predict(self, pil, model, **kw):
        w, h = pil.size
        arr = np.random.default_rng(0).random((h, w)).astype(np.float32)
        return arr, arr > 0.9


def make_dataset(root, with_private=False):
    rng = np.random.default_rng(0)
    for cat in CATS:
        for sub in ['train/good', 'test_public/good', 'test_public/bad']:
            d = os.path.join(root, cat, sub); os.makedirs(d, exist_ok=True)
            n = 20 if 'train' in sub else 3
            for i in range(n):
                cond = ['regular', 'overexposed', 'shift_1'][i % 3]
                name = f'{i:03d}_{cond}.png'
                Image.fromarray(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)).save(
                    os.path.join(d, name))
        if with_private:
            d = os.path.join(root, cat, 'test_private'); os.makedirs(d, exist_ok=True)
            for i in range(2):
                Image.fromarray(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8)).save(
                    os.path.join(d, f'{i:03d}_regular.png'))


def count(root, *parts):
    d = os.path.join(root, *parts)
    return sum(len(f) for _, _, f in os.walk(d)) if os.path.isdir(d) else 0


CHECKS = []
def check(name, fn):
    # Each real invocation is its own process; config.SCALES is module-level
    # mutable by design, so reset it between in-process checks.
    config.SCALES = [(3, 48), (2, 36)]
    config.OVERLAP = 2
    config.AMP = True
    try:
        fn(); CHECKS.append((name, None))
    except BaseException:
        CHECKS.append((name, traceback.format_exc()))


def main():
    cli.Pipeline = FakePipeline
    tmp = tempfile.mkdtemp()
    data = os.path.join(tmp, 'data'); banks = os.path.join(tmp, 'banks')
    out = os.path.join(tmp, 'out')
    make_dataset(data, with_private=True)

    # ---- 1. fit ----
    def t_fit():
        FakePipeline.sam_loads = []
        rc = cli.main(['fit', '--data', data, '--banks', banks])
        assert rc == 0
        for c in CATS:
            assert os.path.exists(os.path.join(banks, f'{c}.pt')), c
            assert os.path.exists(os.path.join(banks, f'{c}.json')), c
        assert os.path.exists(os.path.join(banks, 'fit_log.txt'))
        assert FakePipeline.sam_loads == [False], 'fit must not load SAM'
    check('fit writes .pt + .json, never loads SAM', t_fit)

    # ---- 2. fit again reuses ----
    def t_reuse():
        before = os.path.getmtime(os.path.join(banks, 'can.pt'))
        cli.main(['fit', '--data', data, '--banks', banks])
        log = open(os.path.join(banks, 'fit_log.txt'), encoding='utf-8').read()
        assert 'reusing' in log
        assert os.path.getmtime(os.path.join(banks, 'can.pt')) == before
    check('fit reuses a matching bank', t_reuse)

    # ---- 3. infer, default split ----
    def t_infer():
        FakePipeline.sam_loads = []
        rc = cli.main(['infer', '--data', data, '--banks', banks, '--out', out])
        assert rc == 0
        n_map = count(out, 'anomaly_images')
        n_mask = count(out, 'anomaly_images_thresholded')
        assert n_map == 12, n_map     # 2 cats x (3 good + 3 bad)
        assert n_mask == 12, n_mask
        assert os.path.isdir(os.path.join(out, 'anomaly_images', 'can', 'test_public'))
        assert FakePipeline.sam_loads == [True]
    check('infer auto-detects test_public and writes 12+12', t_infer)

    # ---- 4. resume ----
    def t_resume():
        cli.main(['infer', '--data', data, '--banks', banks, '--out', out])
        log = open(os.path.join(out, 'infer_log.txt'), encoding='utf-8').read()
        assert '0 written, 6 skipped' in log, log[-400:]
    check('infer resume skips existing outputs', t_resume)

    # ---- 5. explicit private split ----
    def t_private():
        o2 = os.path.join(tmp, 'out_priv')
        cli.main(['infer', '--data', data, '--banks', banks, '--out', o2,
                  '--splits', 'test_private'])
        assert count(o2, 'anomaly_images') == 4
    check('infer --splits test_private', t_private)

    # ---- 6. mismatched scales must be refused ----
    def t_guard():
        try:
            cli.main(['infer', '--data', data, '--banks', banks,
                      '--out', os.path.join(tmp, 'o3'), '--scales', '1:28'])
        except SystemExit as e:
            assert 'scales' in str(e) and '--force' in str(e), str(e)
            return
        raise AssertionError('infer accepted a bank built for other scales')
    check('infer refuses a bank with other --scales', t_guard)

    # ---- 7. --force proceeds ----
    def t_force():
        o4 = os.path.join(tmp, 'o4')
        cli.main(['infer', '--data', data, '--banks', banks, '--out', o4,
                  '--scales', '1:28', '--force', '1'])
        log = open(os.path.join(o4, 'infer_log.txt'), encoding='utf-8').read()
        assert 'not comparable' in log
    check('infer --force 1 proceeds with a warning', t_force)

    # ---- 8. infer without fit ----
    def t_nofit():
        try:
            cli.main(['infer', '--data', data, '--banks', os.path.join(tmp, 'empty'),
                      '--out', os.path.join(tmp, 'o5')])
        except SystemExit as e:
            assert 'fit' in str(e)
            return
        raise AssertionError('infer ran without any bank')
    check('infer without fit gives an actionable error', t_nofit)

    # ---- 9. run does both ----
    def t_run():
        b2 = os.path.join(tmp, 'banks2'); o6 = os.path.join(tmp, 'o6')
        rc = cli.main(['run', '--data', data, '--banks', b2, '--out', o6])
        assert rc == 0
        assert os.path.exists(os.path.join(b2, 'can.pt'))
        assert count(o6, 'anomaly_images') == 12
        assert os.path.exists(os.path.join(o6, 'run_log.txt'))
    check('run fits then infers in one process', t_run)

    # ---- 10. --cats subset, --refine 0 skips SAM ----
    def t_subset():
        FakePipeline.sam_loads = []
        b3 = os.path.join(tmp, 'banks3'); o7 = os.path.join(tmp, 'o7')
        cli.main(['run', '--data', data, '--banks', b3, '--out', o7,
                  '--cats', 'vial', '--refine', '0'])
        assert os.path.exists(os.path.join(b3, 'vial.pt'))
        assert not os.path.exists(os.path.join(b3, 'can.pt'))
        assert FakePipeline.sam_loads == [False], 'refine 0 must not load SAM'
    check('run --cats vial --refine 0', t_subset)

    # ---- 11. map_size resizes the saved map ----
    def t_mapsize():
        o8 = os.path.join(tmp, 'o8')  # fresh out dir, production scales
        cli.main(['infer', '--data', data, '--banks', banks, '--out', o8,
                  '--map_size', '32'])
        import tifffile, glob
        f = glob.glob(os.path.join(o8, 'anomaly_images', '**', '*.tiff'),
                      recursive=True)[0]
        assert tifffile.imread(f).shape == (32, 32)
    check('infer --map_size 32', t_mapsize)

    # ---- 12. json sidecar is readable without torch ----
    def t_json():
        import json
        m = json.load(open(os.path.join(banks, 'can.json'), encoding='utf-8'))
        assert m['scales'] == [[3, 48], [2, 36]]
        assert m['bank_size'] == 50000 and m['rule_gain'] == 1.15
        assert 'threshold' in m and 'bank_rows' in m
    check('bank .json sidecar carries the provenance', t_json)

    ok = sum(1 for _, e in CHECKS if e is None)
    print(f'\n{ok}/{len(CHECKS)} checks passed\n')
    for name, err in CHECKS:
        print(('  PASS  ' if err is None else '  FAIL  ') + name)
        if err: print('\n' + err)
    shutil.rmtree(tmp, ignore_errors=True)
    return 0 if ok == len(CHECKS) else 1


if __name__ == '__main__':
    sys.exit(main())

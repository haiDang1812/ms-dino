"""Command-line entry point — the pipeline as three separable stages.

    python -m msdinosam fit    --data <root> --banks ./banks
    python -m msdinosam infer  --data <root> --banks ./banks --out ./out
    python -m msdinosam run    --data <root> --banks ./banks --out ./out

``fit`` reads defect-free training images and writes one ``<category>.pt`` per
category holding the memory banks, the fusion statistics and the threshold.
``infer`` reads those files and scores test images. ``run`` does both in one
process, which is the only way to avoid loading the encoder twice.

The original ``infer_lsb.py`` fused these stages into one script, so a bank was
never addressable on its own. Splitting them is worth two concrete things:

* ``fit`` does not load SAM, and ``infer`` does not touch ``train/good`` — each
  stage holds only what it needs.
* A bank becomes an artefact that can be inspected, copied and re-scored. That
  only works if it carries its own provenance, so every ``.pt`` is stamped with
  the settings that produced it and ``infer`` refuses a bank that does not match
  the configuration it was asked to run. Without that check, passing a different
  ``--scales`` to ``infer`` than to ``fit`` would silently score against the
  wrong memory and still print plausible numbers.

Reproducing a paper table is a different job — see ``docs/REPRO.md``. This
entry point runs one configuration; it does not sweep arms or print tables.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

from . import config
from .data import default_test_split, discover_categories, list_images
from .pipeline import CategoryModel, Pipeline, compare_meta


# --------------------------------------------------------------------------
# plumbing
# --------------------------------------------------------------------------
def make_logger(out_dir, name='log.txt'):
    """``log(msg)`` printing to stdout and appending to ``out_dir/name``."""
    if not out_dir:
        return print
    os.makedirs(out_dir, exist_ok=True)
    handle = open(os.path.join(out_dir, name), 'a', encoding='utf-8')

    def log(message):
        print(message, flush=True)
        handle.write(str(message) + '\n')
        handle.flush()

    return log


def parse_scales(spec):
    """``'3:48,2:36'`` -> ``[(3, 48), (2, 36)]``; empty -> None (keep production)."""
    if not spec:
        return None
    out = []
    for part in spec.split(','):
        if ':' not in part:
            raise argparse.ArgumentTypeError(
                f"--scales expects 'tiles:grid' pairs, e.g. '3:48,2:36'; got {part!r}")
        tiles, grid = part.split(':', 1)
        out.append((int(tiles), int(grid)))
    return out


def bank_path(banks_dir, category):
    return os.path.join(banks_dir, f'{category}.pt')


def resolve_categories(args):
    """Explicit ``--cats``, else the categories actually present under --data."""
    if args.cats:
        return list(args.cats)
    found = discover_categories(args.data)
    if not found:
        raise SystemExit(f'no categories with train/good found under {args.data}')
    return found


def apply_overrides(args):
    """Push CLI values into the module-level config before anything reads it."""
    scales = parse_scales(args.scales)
    if scales:
        config.SCALES = scales
    if args.overlap is not None:
        config.OVERLAP = args.overlap
    config.AMP = bool(args.amp)
    config.ENC_BATCH = args.enc_batch
    return list(config.SCALES)


def build_pipeline(args, need_sam, log):
    # `fit` has no --sam flag: it never refines a mask, so the parser does not
    # offer a checkpoint to choose. getattr keeps one builder for all three
    # commands instead of duplicating it per subparser.
    sam = getattr(args, 'sam', config.DEFAULT_SAM)
    device = args.device or ('cuda:0' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(args.seed)
    pipe = Pipeline(device=device, model=args.model, layers=args.layers,
                    sam=sam, enc_batch=args.enc_batch,
                    load_sam_model=need_sam)
    log(f'device={device} backbone={args.model} patch={pipe.backbone.patch} '
        f'layers={pipe.layers}')
    log(f'sam={sam if need_sam else "not loaded"} scales={config.SCALES} '
        f'overlap={config.OVERLAP} bank={args.bank_size}')
    log(f'rule=p{config.RULE_PCT:g}x{config.RULE_GAIN} '
        f'min_area={config.MIN_AREA} max_prompts={config.MAX_PROMPTS} '
        f'max_area_frac={config.MAX_AREA_FRAC} amp={config.AMP}')
    return pipe


# --------------------------------------------------------------------------
# stage 1 — fit
# --------------------------------------------------------------------------
def fit_one(pipe, category, args, scales, log):
    """Fit one category and persist it, or reuse a matching bank.

    The reuse decision lives in ``Pipeline.fit_or_load`` so that this command
    and ``experiments/submit_private.py`` cannot drift apart on what counts as a
    usable cache.
    """
    path = bank_path(args.banks, category)
    model, reused = pipe.fit_or_load(
        os.path.join(args.data, category), path, scales=scales,
        bank_size=args.bank_size, cand_size=args.cand_size,
        max_train=args.max_train, n_val=args.n_val, seed=args.seed,
        refit=bool(args.refit), log=log, tag=f'  [{category}]')

    if not reused:
        # Human-readable twin of the .pt stamp, so a bank's provenance can be
        # read without loading torch.
        with open(os.path.splitext(path)[0] + '.json', 'w', encoding='utf-8') as fh:
            json.dump({**model.meta, 'threshold': model.threshold,
                       'bank_rows': [int(b.shape[0]) for b in model.banks],
                       'stats': model.stats}, fh, indent=2, sort_keys=True)
    return model


def cmd_fit(args):
    scales = apply_overrides(args)
    log = make_logger(args.banks, 'fit_log.txt')
    log(f'=== fit === {time.strftime("%Y-%m-%d %H:%M:%S")}')
    pipe = build_pipeline(args, need_sam=False, log=log)
    log(f'data={args.data} banks={args.banks}')

    for category in resolve_categories(args):
        started = time.time()
        model = fit_one(pipe, category, args, scales, log)
        del model
        torch.cuda.empty_cache()
        log(f'  [{category}] {time.time() - started:.0f}s')
    log('fit done')
    return 0


# --------------------------------------------------------------------------
# stage 2 — infer
# --------------------------------------------------------------------------
def load_for_infer(pipe, category, args, scales, log):
    """Load a fitted bank and refuse it if it was built for other settings."""
    path = bank_path(args.banks, category)
    if not os.path.exists(path):
        raise SystemExit(
            f'{path} not found. Run:\n'
            f'    python -m msdinosam fit --data {args.data} --banks {args.banks}')

    model = CategoryModel.load(path, pipe.device)
    expected = pipe.fit_meta(scales, args.bank_size, args.cand_size,
                             args.max_train, args.n_val, args.seed)
    drift = compare_meta(model.meta, expected)
    if drift:
        lines = '\n'.join(f'    {k}: bank has {g!r}, this run asks for {w!r}'
                          for k, w, g in drift)
        message = (f'{path} was not built for this configuration:\n{lines}\n'
                   f'  Refit it, or pass --force to score against it anyway.')
        if not args.force:
            raise SystemExit(message)
        log('WARNING: ' + message)
        log('WARNING: --force given; numbers from this run are not comparable '
            'to the paper.')
    log(f'  [{category}] {model.describe()}')
    return model


def infer_one(pipe, category, model, args, log):
    """Score every requested split of one category and write the outputs."""
    root = os.path.join(args.data, category)
    splits = args.splits or [default_test_split(root)]
    totals = {}

    for split in splits:
        paths = (list_images(os.path.join(root, split, '*'))
                 or list_images(os.path.join(root, split)))
        if not paths:
            log(f'  [{category}] {split}: no images')
            continue

        split_root = os.path.join(root, split)
        map_dir = os.path.join(args.out, 'anomaly_images', category, split)
        mask_dir = os.path.join(args.out, 'anomaly_images_thresholded',
                                category, split)
        os.makedirs(map_dir, exist_ok=True)
        os.makedirs(mask_dir, exist_ok=True)
        log(f'  [{category}] {split}: {len(paths)} images')

        written = skipped = 0
        started = time.time()
        for path in paths:
            # Mirror the path *below* the split, not just the basename:
            # test_public holds good/ and bad/ whose numbering restarts, so
            # good/000_regular.png and bad/000_regular.png would otherwise
            # write to the same output file. The private splits are flat, where
            # this reduces to the basename and the submission layout is
            # unchanged.
            stem = os.path.splitext(os.path.relpath(path, split_root))[0]
            tiff_path = os.path.join(map_dir, stem + '.tiff')
            png_path = os.path.join(mask_dir, stem + '.png')
            os.makedirs(os.path.dirname(tiff_path), exist_ok=True)
            os.makedirs(os.path.dirname(png_path), exist_ok=True)
            if args.resume and os.path.exists(tiff_path) and os.path.exists(png_path):
                skipped += 1
                continue

            pil = Image.open(path)
            arr, mask = pipe.predict(
                pil, model,
                close=bool(args.close), refine=bool(args.refine),
                fill=bool(args.fill))

            out = arr
            if args.map_size > 0:
                out = torch.nn.functional.interpolate(
                    torch.from_numpy(arr)[None, None],
                    size=(args.map_size, args.map_size),
                    mode='bilinear', align_corners=False)[0, 0].numpy()

            import tifffile
            tifffile.imwrite(tiff_path, out.astype(np.float16),
                             compression=args.compression or None)
            Image.fromarray((mask * 255).astype(np.uint8)).save(png_path)
            written += 1

        elapsed = time.time() - started
        per = f'{elapsed / written:.1f}s/img' if written else 'n/a'
        log(f'  [{category}] {split}: {written} written, {skipped} skipped '
            f'({elapsed:.0f}s, {per})')
        totals[split] = written

    return totals


def cmd_infer(args):
    scales = apply_overrides(args)
    log = make_logger(args.out, 'infer_log.txt')
    log(f'=== infer === {time.strftime("%Y-%m-%d %H:%M:%S")}')
    pipe = build_pipeline(args, need_sam=bool(args.refine), log=log)
    log(f'data={args.data} banks={args.banks} out={args.out} '
        f'splits={args.splits or "auto"}')
    log(f'stages: close={bool(args.close)} refine={bool(args.refine)} '
        f'fill={bool(args.fill)} map_size={args.map_size or "native"}')

    for category in resolve_categories(args):
        model = load_for_infer(pipe, category, args, scales, log)
        infer_one(pipe, category, model, args, log)
        del model
        torch.cuda.empty_cache()
    log('infer done')
    return 0


# --------------------------------------------------------------------------
# stage 3 — both
# --------------------------------------------------------------------------
def cmd_run(args):
    """Fit then infer, one category at a time, with the encoder loaded once.

    Per-category rather than all-fits-then-all-infers so a bank is released as
    soon as its category is scored; eight 50k x 1024 banks at once is 1.6 GB of
    GPU memory held for no reason.
    """
    scales = apply_overrides(args)
    log = make_logger(args.out, 'run_log.txt')
    log(f'=== run (fit + infer) === {time.strftime("%Y-%m-%d %H:%M:%S")}')
    pipe = build_pipeline(args, need_sam=bool(args.refine), log=log)
    log(f'data={args.data} banks={args.banks} out={args.out} '
        f'splits={args.splits or "auto"}')

    for category in resolve_categories(args):
        started = time.time()
        model = fit_one(pipe, category, args, scales, log)
        infer_one(pipe, category, model, args, log)
        del model
        torch.cuda.empty_cache()
        log(f'  [{category}] total {time.time() - started:.0f}s')
    log('run done')
    return 0


# --------------------------------------------------------------------------
# argument wiring
# --------------------------------------------------------------------------
def add_shared(ap):
    ap.add_argument('--data', required=True,
                    help='dataset root (the directory holding the categories)')
    ap.add_argument('--banks', default='./banks',
                    help='where fitted banks are written / read')
    ap.add_argument('--cats', nargs='+', default=None,
                    help='categories to process; default = all found under --data')
    ap.add_argument('--device', default=None, help='default: cuda:0 if available')
    ap.add_argument('--model', default=config.DEFAULT_MODEL)
    ap.add_argument('--layers', type=int, nargs='+', default=config.DEFAULT_LAYERS,
                    help='indices on a 12-layer scale, rescaled to the backbone')
    ap.add_argument('--scales', default='',
                    help="'tiles:grid' pairs, e.g. '3:48,2:36'; empty = production")
    ap.add_argument('--overlap', type=int, default=None)
    ap.add_argument('--bank_size', type=int, default=config.BANK_SIZE)
    ap.add_argument('--cand_size', type=int, default=config.CAND_SIZE)
    ap.add_argument('--max_train', type=int, default=config.MAX_TRAIN)
    ap.add_argument('--n_val', type=int, default=config.N_VAL)
    ap.add_argument('--seed', type=int, default=config.SEED)
    ap.add_argument('--enc_batch', type=int, default=config.ENC_BATCH)
    ap.add_argument('--amp', type=int, default=1,
                    help='fp16 autocast in the encoder (affects the bank)')


def add_infer_only(ap):
    ap.add_argument('--out', default='./out', help='where maps and masks are written')
    ap.add_argument('--splits', nargs='+', default=None,
                    help='e.g. test_private test_private_mixed; '
                         'default = the test split found under the category')
    ap.add_argument('--sam', default=config.DEFAULT_SAM)
    ap.add_argument('--close', type=int, default=1, help='morphological closing')
    ap.add_argument('--refine', type=int, default=1,
                    help='SAM box-prompt refinement; 0 also skips loading SAM')
    ap.add_argument('--fill', type=int, default=1, help='hole filling')
    ap.add_argument('--map_size', type=int, default=0,
                    help='resize the saved map to NxN; 0 = native resolution')
    ap.add_argument('--compression', default='zlib', help="'' for none")
    ap.add_argument('--resume', type=int, default=1,
                    help='skip images whose outputs already exist')
    ap.add_argument('--force', type=int, default=0,
                    help='score against a bank whose configuration differs')


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog='python -m msdinosam', description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True)

    p = sub.add_parser('fit', help='build the memory banks and the threshold',
                       description='Stage 1. Reads train/good only; SAM is not '
                                   'loaded. Writes <banks>/<category>.pt plus a '
                                   'readable .json of the same provenance.')
    add_shared(p)
    p.add_argument('--refit', type=int, default=0,
                   help='rebuild even if a matching bank already exists')
    p.set_defaults(func=cmd_fit)

    p = sub.add_parser('infer', help='score test images with fitted banks',
                       description='Stage 2. Requires banks from `fit` and '
                                   'refuses any built for other settings.')
    add_shared(p)
    add_infer_only(p)
    p.set_defaults(func=cmd_infer)

    p = sub.add_parser('run', help='fit then infer in one process',
                       description='Both stages, encoder loaded once. Reuses a '
                                   'matching bank if one is already on disk.')
    add_shared(p)
    add_infer_only(p)
    p.add_argument('--refit', type=int, default=0,
                   help='rebuild even if a matching bank already exists')
    p.set_defaults(func=cmd_run)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == '__main__':
    sys.exit(main())

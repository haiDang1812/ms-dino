#!/usr/bin/env python3
"""Tables IX and X — the pipeline against itself at a matched input budget,
and on two further datasets.

The pipeline runs the encoder 34 times per image (25 windows at 768^2 plus 9 at
576^2) = 69,264 patch tokens, where single-pass methods run it once at 448^2 =
784 tokens. That 88x factor, not the choice of a large backbone, is the honest
cost of the method, and the obvious objection is that any advantage it shows is
bought rather than earned. This script tests that objection by running the
*same* pipeline at the baseline's budget, changing nothing else.

**Change no hyper-parameter for a new dataset.** Tuning one would void the
purpose of the experiment. The configuration is the AD 2 production one in
every case; only ``--scales`` and ``--bank`` move, and only to express the
budget being matched.

    # Table IX — AD 2 at one 448^2 window
    python -m experiments.transfer --data /data/mvtec_ad_2 --scales 1:28 --overlap 1

    # Table X — transfer, nothing changed
    python -m experiments.transfer --data /data/visa_ad2
    python -m experiments.transfer --data /data/visa_ad2 --scales 1:28
    python -m experiments.transfer --data /data/visa_ad2 --scales 1:28 --bank 2000
    python -m experiments.transfer --data /data/mvtec_ad

    # Seed variance (paper §VI): three coreset seeds, four categories
    python -m experiments.transfer --data /data/mvtec_ad_2 --seed 1 \\
        --cats can fabric vial walnuts

**Three SegF1 columns, and how to read them.** ``SegF1_thr`` and ``SegF1best``
are threshold-only — no SAM:

    SegF1best - SegF1_thr   the cost of mis-calibrating the threshold
    SegF1     - SegF1_thr   what SAM and morphology contribute (can be negative)

Do NOT read ``SegF1best - SegF1`` as "the cost of the threshold": it conflates
both causes. ``P_F1max`` is not a substitute either — it is computed at 512 px
on anomalous images only, a different resolution and a different image set.

Archived runs: ``docs/logs/ad2_budget/``, ``docs/logs/transfer_*/``,
``docs/logs/seedvar_s{0,1,2}/``.
"""
import argparse
import os
import time

import numpy as np
import torch
from PIL import Image

from experiments._common import make_logger, parse_scales
from msdinosam import (CategoryModel, Pipeline, best_f1_from_histogram, config,
                       discover_categories, find_test_split, load_mask,
                       pooled_f1, resize_mask, standard_suite, tpfpfn)

#: Histogram bins for the threshold sweep. 800 is enough to place the optimum
#: to within a fraction of a SegF1 point at this score range.
N_BINS = 800

COLUMNS = ['I_AUROC', 'I_AP', 'I_F1max', 'P_AUROC', 'P_AP', 'P_F1max',
           'AUPRO', 'AUPRO005', 'SegF1', 'SegF1_thr', 'SegF1best']
COLUMNS_256 = ['P_AUROC@256', 'P_AP@256', 'P_F1max@256', 'AUPRO@256', 'AUPRO005@256']


def evaluate_category(pipe, category, args, scales, log):
    root = os.path.join(args.data, category)
    started = time.time()

    bad, good, gt_for = find_test_split(root)
    if args.max_good:
        good = good[:args.max_good]
    if not bad:
        log(f'  [{category}] no test/bad -> skipped')
        return None

    tag = ('_'.join(f'{t}x{g}' for t, g in scales)
           + f'_ov{config.OVERLAP}_b{args.bank}_s{args.seed}')
    cache = os.path.join(args.out, 'banks', f'{category}__{tag}.pt')
    if os.path.exists(cache):
        model = CategoryModel.load(cache, pipe.device)
        log(f'  [{category}] bank+thr from cache thr={model.threshold:.4f}')
    else:
        model = pipe.fit_category(root, scales=scales, bank_size=args.bank,
                                  cand_size=args.cand, max_train=args.max_train,
                                  n_val=args.n_val, seed=args.seed,
                                  log=lambda m: log(f'  [{category}]{m}'))
        model.save(cache)

    thr = model.threshold
    counts = np.zeros(3)
    px_eval, px_256, gt_eval, gt_256, scores, labels = [], [], [], [], [], []

    # Pooled F1 over all thresholds, at the SAME native resolution, the SAME
    # image set (good images included) and the SAME pooling as SegF1 — the only
    # pair of numbers that can be read against each other.
    edges = np.linspace(0.0, max(thr * 3.0, 1e-6), N_BINS + 1)
    h_pos = np.zeros(N_BINS)
    h_neg = np.zeros(N_BINS)

    for label, paths in ((1, bad), (0, good)):
        for path in paths:
            pil = Image.open(path)
            width, height = pil.size
            gt_native = (load_mask(gt_for(path), (height, width)) if label == 1
                         else np.zeros((height, width), bool))

            arr, pred = pipe.predict(pil, model)
            counts += tpfpfn(gt_native, pred)

            if gt_native.any():
                h_pos += np.histogram(arr[gt_native], bins=edges)[0]
            h_neg += np.histogram(arr[~gt_native], bins=edges)[0]

            px_eval.append(_resize(arr, args.eval_res).astype(np.float32))
            px_256.append(_resize(arr, config.EVAL_RES_CLASSIC).astype(np.float16))
            gt_eval.append(resize_mask(gt_native, args.eval_res))
            gt_256.append(resize_mask(gt_native, config.EVAL_RES_CLASSIC))
            scores.append(float(arr.max()))
            labels.append(label)

    best, thr_best, at_frozen = best_f1_from_histogram(h_pos, h_neg, edges, thr)
    np.savez_compressed(os.path.join(args.out, f'hist_{category}.npz'),
                        edges=edges, h_pos=h_pos, h_neg=h_neg, thr=thr)

    px = np.stack(px_eval)
    px2 = np.stack(px_256).astype(np.float32)
    gt = np.stack(gt_eval)
    gt2 = np.stack(gt_256)
    sp = np.array(scores)
    gs = np.array(labels)
    bad_mask = gs == 1

    np.savez_compressed(os.path.join(args.out, f'maps256_{category}.npz'),
                        px=px2.astype(np.float16),
                        gt=np.packbits(gt2, axis=None),
                        gt_shape=np.array(gt2.shape), sp=sp, gs=gs)

    result = standard_suite(gt[bad_mask], px[bad_mask], gs, sp)
    result.update(SegF1=pooled_f1(counts), SegF1best=best, SegF1_thr=at_frozen,
                  thr_used=thr, thr_best=thr_best)
    at_256 = standard_suite(gt2[bad_mask], px2[bad_mask], gs, sp)
    result.update({f'{k}@256': at_256[k] for k in
                   ['P_AUROC', 'P_AP', 'P_F1max', 'AUPRO', 'AUPRO005']})

    log(f'  [{category}] n={len(sp)} (bad={int(bad_mask.sum())}) ' +
        ' '.join(f'{k}={result[k]:.4f}' for k in COLUMNS) +
        f'  thr={thr:.2f}/best={thr_best:.2f}  ({time.time() - started:.0f}s)')
    log(f'  [{category}] @256  ' + ' '.join(
        f'{k}={result[k]:.4f}' for k in COLUMNS_256))

    del model
    if not args.keep_banks and os.path.exists(cache):
        os.remove(cache)
    torch.cuda.empty_cache()
    return result


def _resize(arr, res):
    return torch.nn.functional.interpolate(
        torch.from_numpy(arr)[None, None].float(), size=(res, res),
        mode='bilinear', align_corners=False)[0, 0].numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True)
    ap.add_argument('--cats', nargs='+', default=None)
    ap.add_argument('--sam', default=config.DEFAULT_SAM)
    ap.add_argument('--scales', default='',
                    help="e.g. '1:28' = one 448^2 window (784 tokens); "
                         "empty = production 3:48 + 2:36")
    ap.add_argument('--overlap', type=int, default=0, help='0 = keep production')
    ap.add_argument('--bank', type=int, default=config.BANK_SIZE,
                    help='entries per scale; PatchCore uses ~2000')
    ap.add_argument('--cand', type=int, default=config.CAND_SIZE)
    ap.add_argument('--max_train', type=int, default=config.MAX_TRAIN)
    ap.add_argument('--n_val', type=int, default=config.N_VAL)
    ap.add_argument('--max_good', type=int, default=0, help='0 = all good images')
    ap.add_argument('--seed', type=int, default=config.SEED,
                    help='coreset seed — vary to measure run-to-run variance')
    ap.add_argument('--eval_res', type=int, default=config.EVAL_RES_AD2)
    ap.add_argument('--keep_banks', type=int, default=1)
    ap.add_argument('--out', default='./transfer')
    args = ap.parse_args()

    os.makedirs(os.path.join(args.out, 'banks'), exist_ok=True)
    log = make_logger(args.out)

    scales = parse_scales(args.scales) or list(config.SCALES)
    config.SCALES = scales
    if args.overlap:
        config.OVERLAP = args.overlap

    cats = args.cats or discover_categories(args.data)
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    pipe = Pipeline(device=device, sam=args.sam)

    log('=' * 104)
    log(f'transfer data={args.data} cats={cats}')
    log(f'AD2 PRODUCTION CONFIG: layers={pipe.layers} scales={config.SCALES} '
        f'ov={config.OVERLAP} bank={args.bank} cand={args.cand} '
        f'max_train={args.max_train} rule=p{config.RULE_PCT:g}x{config.RULE_GAIN} '
        f'seed={args.seed}')

    results = {}
    for category in cats:
        r = evaluate_category(pipe, category, args, scales, log)
        if r is not None:
            results[category] = r

    log('=' * 104)
    log(f'{"cat":<13}' + ''.join(f'{k:>10}' for k in COLUMNS))
    for c in results:
        log(f'{c:<13}' + ''.join(f'{results[c][k]:>10.4f}' for k in COLUMNS))
    log(f'{"MEAN":<13}' + ''.join(
        f'{float(np.nanmean([results[c][k] for c in results])):>10.4f}'
        for k in COLUMNS))

    log('')
    log('--- @256 (protocol of the VisA / MVTec AD literature: map and GT both '
        'resized to 256) ---')
    log(f'{"cat":<13}' + ''.join(f'{k:>14}' for k in COLUMNS_256))
    for c in results:
        log(f'{c:<13}' + ''.join(f'{results[c][k]:>14.4f}' for k in COLUMNS_256))
    log(f'{"MEAN":<13}' + ''.join(
        f'{float(np.nanmean([results[c][k] for c in results])):>14.4f}'
        for k in COLUMNS_256))


if __name__ == '__main__':
    main()

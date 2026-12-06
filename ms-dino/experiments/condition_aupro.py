#!/usr/bin/env python3
"""Table VII — AUPRO0.05 on ``test_public`` split by capture condition, at 256 px.

Reads the ``maps256_<cat>.npz`` cache written by ``main_eval.py`` rather than
re-running the pipeline, so this is seconds of CPU work rather than hours of GPU
time. The condition of each image comes from its filename.

The point of the table is the *difference* between the two metrics. Exposure
change is nearly harmless. Position shift degrades the continuous map by 5.5%
of its AUPRO at worst, but the thresholded mask by 14.6% of its SegF1 — a factor
of 2.7. ``wallplugs`` makes the mechanism unmistakable: SegF1 62.23 -> 14.48
under ``shift_3`` (-76.7%) while its AUPRO0.05 falls only 76.55 -> 60.00
(-21.6%). The map still finds the defect; the frozen threshold no longer
separates it.

    python -m experiments.condition_aupro --maps ./paper_eval

Archived run: ``docs/logs/paper_eval_v2/aupro_by_cond.txt``.
"""
import argparse
import os

import numpy as np

from experiments._common import make_logger
from msdinosam import compute_pro_with_limit, config

CONDITIONS = list(config.CONDITIONS)


def load_maps(path):
    """Unpack one ``maps256_<cat>.npz`` into (maps, masks, conditions)."""
    z = np.load(path, allow_pickle=True)
    shape = tuple(z['gt_shape'])
    gt = np.unpackbits(z['gt'])[:int(np.prod(shape))].reshape(shape).astype(np.uint8)
    return z['px'].astype(np.float32), gt, z['cond']


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--maps', default='./paper_eval',
                    help='directory holding maps256_<cat>.npz')
    ap.add_argument('--cats', nargs='+', default=config.CATEGORIES)
    ap.add_argument('--conditions', nargs='+', default=CONDITIONS)
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    out_dir = args.out or args.maps
    log = make_logger(out_dir, stamp=False)

    results = {}
    for category in args.cats:
        path = os.path.join(args.maps, f'maps256_{category}.npz')
        if not os.path.exists(path):
            continue
        maps, masks, conditions = load_maps(path)

        results[category] = {}
        for condition in args.conditions:
            idx = [i for i, c in enumerate(conditions) if str(c) == condition]
            if not idx or masks[idx].sum() == 0:
                results[category][condition] = np.nan
                continue
            results[category][condition] = compute_pro_with_limit(
                masks[idx], maps[idx], config.FPR_LIMIT_AD2)

        log(f'  [{category}] ' + ' '.join(
            f'{c}={results[category][c]:.4f}' for c in args.conditions
            if results[category][c] == results[category][c]))

    log('')
    log(f'TABLE VII — AUPRO{config.FPR_LIMIT_AD2:g} @{config.EVAL_RES_CLASSIC}px '
        f'by capture condition')
    log(f'{"cat":14s}' + ''.join(f'{c:>13s}' for c in args.conditions))
    for category, row in results.items():
        log(f'{category:14s}' + ''.join(
            f'{row[c]:13.4f}' if row[c] == row[c] else f'{"---":>13s}'
            for c in args.conditions))
    log(f'{"MEAN":14s}' + ''.join(
        f'{float(np.nanmean([results[k][c] for k in results])):13.4f}'
        for c in args.conditions))

    if 'regular' in args.conditions and results:
        base = float(np.nanmean([results[k]['regular'] for k in results]))
        log(f'{"rel. regular":14s}' + ''.join(
            f'{"—":>13s}' if c == 'regular' else
            f'{100 * (float(np.nanmean([results[k][c] for k in results])) / base - 1):12.1f}%'
            for c in args.conditions))


if __name__ == '__main__':
    main()

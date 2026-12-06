#!/usr/bin/env python3
"""Paper §IV-A — measure the AUPRO normalisation error on saved maps.

A widely reused implementation of the PRO metric normalises the FPR axis by the
largest FPR *observed* below the integration limit rather than by the limit
itself. Whenever the curve does not reach the limit, that stretches a partial
curve over the full width and inflates the score.

This script recomputes both variants from the ``maps256_<cat>.npz`` caches so
the gap can be quoted rather than assumed. Measured here: 5.8 points at the 0.30
limit and 5.6 at 0.05, reaching 19.7 for one category.

**Every AUPRO figure in the paper uses the correct normalisation.** Any AUPRO
printed in this project before 2026-09-05 does not — including the numbers
inside ``docs/logs/transfer_visa/log.txt``. The original fix script wrote to a
separate ``.out`` file and never overwrote ``log.txt``, which makes it easy to
quote a stale number by accident. Check the date before trusting a log.

    python -m diagnostics.aupro_normalisation ./paper_eval ./transfer_visa
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from msdinosam import compute_pro_inflated, compute_pro_with_limit  # noqa: E402


def load_run(path):
    """Yield ``(category, masks, maps)`` for the anomalous images of each cache."""
    for f in sorted(glob.glob(os.path.join(path, 'maps256_*.npz'))):
        category = os.path.basename(f)[len('maps256_'):-len('.npz')]
        d = np.load(f)
        shape = tuple(d['gt_shape'])
        gt = np.unpackbits(d['gt'])[:int(np.prod(shape))].reshape(shape).astype(np.uint8)
        bad = d['gs'] == 1
        yield category, gt[bad], d['px'].astype(np.float32)[bad]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+', help='directories holding maps256_*.npz')
    args = ap.parse_args()

    for run in args.runs:
        rows = []
        print(f'\n===== {run} =====')
        print(f'{"cat":<13}{"AUPRO30 inflated":>18}{"AUPRO30 correct":>17}'
              f'{"AUPRO05 inflated":>18}{"AUPRO05 correct":>17}')
        for category, masks, maps in load_run(run):
            row = (compute_pro_inflated(masks, maps, 0.30),
                   compute_pro_with_limit(masks, maps, 0.30),
                   compute_pro_inflated(masks, maps, 0.05),
                   compute_pro_with_limit(masks, maps, 0.05))
            rows.append(row)
            print(f'{category:<13}{row[0]:>18.4f}{row[1]:>17.4f}'
                  f'{row[2]:>18.4f}{row[3]:>17.4f}', flush=True)

        if not rows:
            print(f'{run}: no maps256_*.npz -> skipped')
            continue
        a = np.array(rows)
        print(f'{"MEAN":<13}{a[:, 0].mean():>18.4f}{a[:, 1].mean():>17.4f}'
              f'{a[:, 2].mean():>18.4f}{a[:, 3].mean():>17.4f}')
        print(f'{"":13}{"":18}{"inflation@0.30 = %+.4f" % (a[:, 0].mean() - a[:, 1].mean()):>17}'
              f'{"":18}{"inflation@0.05 = %+.4f" % (a[:, 2].mean() - a[:, 3].mean()):>17}')


if __name__ == '__main__':
    main()

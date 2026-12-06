#!/usr/bin/env python3
"""Table I — ground-truth defect area as a fraction of image size, per category.

The number that motivates the whole method. Mean defect area ranges from 0.0075%
(``can``) to 2.83% (``walnuts``), with five of eight categories below 1%. On
``can`` the median connected component measures 12x12 pixels inside a 2232x1024
image, so resizing the full image to a conventional encoder input destroys the
defect before it is ever scored.

Masks are read at their ORIGINAL resolution — no resize, no crop. Resizing here
would be measuring the measurement.

    python -m diagnostics.defect_area_stats /data/mvtec_ad_2 --out ./defect_area
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

Image.MAX_IMAGE_PIXELS = None


def load_mask_raw(path):
    """Ground-truth mask as bool at native resolution."""
    return np.array(Image.open(path).convert('L')) > 0


def collect(root_path):
    """Walk every category's ``test_public/ground_truth/bad`` directory."""
    root_path = Path(root_path)
    per_category, per_image = [], []

    for cat_path in sorted(d for d in root_path.iterdir() if d.is_dir()):
        category = cat_path.name
        gt_dir = cat_path / 'test_public' / 'ground_truth' / 'bad'
        if not gt_dir.exists():
            print(f'  [SKIP] {category}: no ground_truth/bad folder')
            continue

        masks = sorted(sum([list(gt_dir.glob(p))
                            for p in ('*.png', '*.jpg', '*.bmp')], []))
        if not masks:
            print(f'  [SKIP] {category}: no mask files')
            continue

        ratios, shapes = [], []
        for mask_file in masks:
            raw = load_mask_raw(mask_file)
            ratio = raw.sum() / raw.size
            ratios.append(ratio)
            shapes.append(raw.shape)
            per_image.append({
                'category': category, 'mask_file': mask_file.name,
                'H': raw.shape[0], 'W': raw.shape[1],
                'defect_px': int(raw.sum()), 'total_px': raw.size,
                'defect_%': round(ratio * 100, 4),
            })

        arr = np.array(ratios)
        per_category.append({
            'category': category, 'n_masks': len(masks),
            'H': shapes[0][0], 'W': shapes[0][1],
            'mean_%': round(arr.mean() * 100, 4),
            'median_%': round(float(np.median(arr)) * 100, 4),
            'min_%': round(arr.min() * 100, 4),
            'max_%': round(arr.max() * 100, 4),
            'std_%': round(arr.std() * 100, 4),
        })
        print(f'  [OK] {category:15s} | {len(masks):3d} masks | '
              f'mean={arr.mean() * 100:.4f}%  median={np.median(arr) * 100:.4f}%  '
              f'min={arr.min() * 100:.4f}%  max={arr.max() * 100:.4f}%')

    return pd.DataFrame(per_category), pd.DataFrame(per_image)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('data_root', help='dataset root containing the category folders')
    ap.add_argument('--out', default='./defect_area', help='directory for the CSVs')
    args = ap.parse_args()

    print(f'Defect area at original resolution: {args.data_root}\n')
    by_category, by_image = collect(args.data_root)
    if by_category.empty:
        print('no categories found')
        return

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cat_csv = out_dir / 'defect_area_per_category.csv'
    img_csv = out_dir / 'defect_area_per_image.csv'
    by_category.to_csv(cat_csv, index=False)
    by_image.to_csv(img_csv, index=False)

    print('\n' + '=' * 70)
    print('TABLE I — defect area per category, original resolution')
    print('=' * 70)
    print(by_category.sort_values('mean_%').to_string(index=False))
    below_one = int((by_category['mean_%'] < 1.0).sum())
    print(f'\n{below_one} of {len(by_category)} categories sit below 1%.')
    print(f'\nSaved:\n  {cat_csv}\n  {img_csv}')


if __name__ == '__main__':
    main()

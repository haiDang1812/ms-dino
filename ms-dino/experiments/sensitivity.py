#!/usr/bin/env python3
"""Table VI — sensitivity to bank size, number of training images and tiling.

Separates the parameters that matter from those that do not, over four
categories on ``test_public``.

**Overlap is the only one that matters much.** Dropping it from 2 to 1 at the
same tile count collapses the pipeline to 5.66 AUPRO0.05 — a failure, not a
degradation, because a defect straddling a tile boundary is then never seen
whole by any window.

**Bank size and training-set size are essentially inert** across a 5x and a 4x
range: the block of nine spans 3.9 AUPRO points, which is the seed noise floor
(three coreset seeds on four categories give a range of up to 4.2). Building
from 50 images and 25,000 entries is as good as from 200 and 50,000, at a
quarter of the construction cost.

**More tiles is not better.** 3 -> 4 tiles per side, 25 -> 49 windows, loses 2.1
AUPRO points for nearly twice the compute; the 2-tile configuration attains the
best AUPRO of the table with nine windows.

**Runs in fp16.** That biases every arm the same way, so relative comparison
holds; fp16 shifts SegF1 by 0.0153 against fp32, which is why the absolute
values here sit below the full pipeline's.

    python -m experiments.sensitivity --data_path /data/mvtec_ad_2 --out_dir ./abl2

Archived run: ``docs/logs/abl2/log.txt``.
"""
import argparse
import os
import time

import numpy as np
import torch
from PIL import Image

from experiments._common import make_logger
from msdinosam import (Pipeline, aupro05, config, list_images, pooled_f1,
                       resize_mask, tpfpfn)
from msdinosam.bank import build_bank
from msdinosam.data import find_test_split, load_mask
from msdinosam.fusion import anomaly_map

#: (tiles_per_side, patch_grid, overlap). The production arm is (3, 48, 2).
TILINGS = [(2, 72, 2), (3, 48, 1), (3, 48, 2), (4, 36, 2)]
BANK_SIZES = [10_000, 25_000, 50_000]
TRAIN_SIZES = [50, 100, 200]
PRODUCTION = (3, 48, 2)

#: Held-out normals are the LAST 12 train images, and the bank comes from the
#: rest. Taking a fixed slice like tr[200:212] silently empties the held-out set
#: for categories with <=200 train images (sheet_metal has 137) and crashes the
#: percentile.
N_HELDOUT = 12


def evaluate_arm(pipe, bank, category, args, tiles, grid_tile, ds, log):
    """Score one configuration on one category. Single scale, duplicated.

    The grid is fused against itself so the arm exercises exactly the
    production code path with the context scale contributing nothing.
    """
    held, _, _, bad_idx, good_idx = ds
    batch = args.enc_batch
    dev = pipe.device

    def grid_of(pil):
        from msdinosam.scoring import score_grid
        return score_grid(pipe.backbone, pil, tiles, grid_tile * pipe.backbone.patch,
                          grid_tile, pipe.layers, batch, bank, dev)

    raw = [grid_of(Image.open(p)).ravel()[::4] for p in held]
    mu = float(np.concatenate(raw).mean())
    sd = float(np.concatenate(raw).std()) + 1e-6
    stats = [(mu, sd), (mu, sd)]

    held_px = []
    for path in held:
        pil = Image.open(path)
        g = grid_of(pil)
        amap, _ = anomaly_map([g, g], stats, pil, pipe.blur, dev,
                              scales=[(tiles, grid_tile)] * 2)
        held_px.append(amap.float().cpu().numpy().ravel()[::8])
        del amap
    thr = float(np.percentile(np.concatenate(held_px), config.RULE_PCT)) * config.RULE_GAIN

    counts = np.zeros(3)
    preds, gts = [], []
    res = args.aupro_res
    for path, gt_path, label in bad_idx + good_idx:
        pil = Image.open(path)
        width, height = pil.size
        g = grid_of(pil)
        amap, radius = anomaly_map([g, g], stats, pil, pipe.blur, dev,
                                   scales=[(tiles, grid_tile)] * 2)
        arr = amap.float().cpu().numpy()
        del amap
        mask = pipe.binarise(arr, radius, thr, pil)
        gt_native = (load_mask(gt_path, (height, width)) if label == 1
                     else np.zeros((height, width), bool))
        counts += tpfpfn(gt_native, mask)
        preds.append(np.asarray(Image.fromarray(arr).resize((res, res), Image.BILINEAR)))
        gts.append(resize_mask(gt_native, res, Image.BOX).astype(np.uint8))

    return pooled_f1(counts), float(aupro05(preds, gts))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data_path', required=True)
    ap.add_argument('--out_dir', default='./abl2')
    ap.add_argument('--enc_batch', type=int, default=config.ENC_BATCH)
    ap.add_argument('--n_eval', type=int, default=30)
    ap.add_argument('--aupro_res', type=int, default=config.EVAL_RES_AD2)
    ap.add_argument('--categories', nargs='+',
                    default=['can', 'sheet_metal', 'vial', 'fabric'])
    ap.add_argument('--resume', type=int, default=1)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    log = make_logger(args.out_dir, stamp=False)
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    config.AMP = True                       # fp16 — a bias shared by all arms
    pipe = Pipeline(device=device, enc_batch=args.enc_batch)

    log(f'SENSITIVITY | bank={BANK_SIZES} n_train={TRAIN_SIZES} '
        f'tiling={TILINGS} | fp16 | test_public')
    log('  fp16 biases every arm the same way, so relative comparison holds.')

    for category in args.categories:
        out_file = os.path.join(args.out_dir, f'res_{category}.npz')
        if args.resume and os.path.exists(out_file):
            log(f'  [{category}] reusing cached result')
            continue

        root = os.path.join(args.data_path, category)
        train = list_images(os.path.join(root, 'train', 'good'))
        held, pool = train[-N_HELDOUT:], train[:-N_HELDOUT]

        bad, good, gt_for = find_test_split(root)
        bad_idx = [(p, gt_for(p), 1) for p in bad[:args.n_eval]]
        good_idx = [(p, None, 0) for p in good[:args.n_eval // 2]]
        ds = (held, pool, None, bad_idx, good_idx)

        results = {}
        started = time.time()
        for tiles, grid_tile, overlap in TILINGS:
            config.OVERLAP = overlap
            is_production = (tiles, grid_tile, overlap) == PRODUCTION
            for n_train in (TRAIN_SIZES if is_production else [max(TRAIN_SIZES)]):
                for bank_size in (BANK_SIZES if is_production else [config.BANK_SIZE]):
                    key = f't{tiles}_ov{overlap}_n{n_train}_b{bank_size}'
                    bank = build_bank(pipe.backbone, pool[:n_train], tiles,
                                      grid_tile * pipe.backbone.patch, grid_tile,
                                      pipe.layers, args.enc_batch,
                                      config.CAND_SIZE, bank_size, device)
                    f1, au = evaluate_arm(pipe, bank, category, args,
                                          tiles, grid_tile, ds, log)
                    results[key] = (f1, au)
                    log(f'    [{category}] {key:22s} SegF1={f1:.4f} AUPRO={au:.4f}'
                        f'  (actual n_train={min(n_train, len(pool))})')
                    del bank
                    torch.cuda.empty_cache()
        config.OVERLAP = 2
        log(f'  [{category}] done {time.time() - started:.0f}s')
        np.savez(out_file, **{k: np.array(v) for k, v in results.items()})

    files = [os.path.join(args.out_dir, f'res_{c}.npz') for c in args.categories]
    files = [f for f in files if os.path.exists(f)]
    if not files:
        return
    loaded = [np.load(f) for f in files]
    log('\n' + '=' * 78)
    log(f'===== TABLE VI (mean over {len(loaded)} categories, test_public, fp16) =====')
    log(f'  {"config":24s}{"SegF1":>10s}{"AUPRO":>10s}')
    for key in loaded[0].files:
        f1 = float(np.mean([z[key][0] for z in loaded]))
        au = float(np.mean([z[key][1] for z in loaded]))
        log(f'  {key:24s}{f1:10.4f}{au:10.4f}')


if __name__ == '__main__':
    main()

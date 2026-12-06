#!/usr/bin/env python3
"""Table III — generate the masks submitted to the MVTec AD 2 server.

Runs the production configuration over ``test_private`` and
``test_private_mixed`` and writes, per image, the float16 TIFF anomaly map and
the thresholded PNG the server expects. The scores in Table III come back from
benchmark.mvtec.com; nothing here computes them, because those splits have no
public ground truth.

    python -m experiments.submit_private --data_path /data/mvtec_ad_2 --out_dir ./submission

Archived run: ``docs/logs/submission/log.txt``.
"""
import argparse
import os
import time

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from experiments._common import make_logger, parse_scales
from msdinosam import Pipeline, config, list_images
from tools.hf_upload import mark_done, push_split, was_done


def run_category(pipe, category, args, log):
    root = os.path.join(args.data_path, category)
    started = time.time()

    # Same admission check as `python -m msdinosam fit`: a cached bank is used
    # only if every field of COMPAT_KEYS matches this run.
    cache_path = (os.path.join(args.out_dir, 'banks', f'{category}.pt')
                  if args.cache_banks else None)
    model, _ = pipe.fit_or_load(root, cache_path, scales=list(config.SCALES),
                                bank_size=args.bank_size,
                                cand_size=args.cand_size,
                                max_train=args.max_train, n_val=args.n_val,
                                seed=args.seed, log=log,
                                tag=f'  [{category}]')

    for split in args.splits:
        key = f'{category}/{split}'
        if args.hf_repo and was_done(args.out_dir, key):
            log(f'  [{category}] {split}: already pushed to HF, skipping')
            continue

        paths = (list_images(os.path.join(root, split, '*'))
                 or list_images(os.path.join(root, split)))
        if not paths:
            log(f'  [{category}] {split}: no images')
            continue

        tiff_dir = os.path.join(args.out_dir, 'anomaly_images', category, split)
        png_dir = os.path.join(args.out_dir, 'anomaly_images_thresholded',
                               category, split)
        os.makedirs(tiff_dir, exist_ok=True)
        os.makedirs(png_dir, exist_ok=True)
        log(f'  [{category}] {split}: {len(paths)} images')

        import tifffile
        split_root = os.path.join(root, split)
        for path in tqdm(paths, ncols=70, desc=f'    {category} {split}'):
            # Relative to the split, so a nested layout (test_public/{good,bad},
            # whose numbering restarts per folder) cannot collide. The private
            # splits this script runs on are flat, where this is the basename.
            name = os.path.splitext(os.path.relpath(path, split_root))[0]
            tiff_path = os.path.join(tiff_dir, name + '.tiff')
            png_path = os.path.join(png_dir, name + '.png')
            os.makedirs(os.path.dirname(tiff_path), exist_ok=True)
            os.makedirs(os.path.dirname(png_path), exist_ok=True)
            if args.resume and os.path.exists(tiff_path) and os.path.exists(png_path):
                continue

            pil = Image.open(path)
            arr, mask = pipe.predict(pil, model)

            out_arr = arr
            if args.tiff_size > 0:
                out_arr = torch.nn.functional.interpolate(
                    torch.from_numpy(arr)[None, None],
                    size=(args.tiff_size, args.tiff_size),
                    mode='bilinear', align_corners=False)[0, 0].numpy()
            tifffile.imwrite(tiff_path, out_arr.astype(np.float16),
                             compression=args.tiff_compression or None)
            Image.fromarray((mask * 255).astype(np.uint8)).save(png_path)

        log(f'  [{category}] {split}: {len(paths)} images written')
        if args.hf_repo:
            push_split(args, category, split, tiff_dir, png_dir, log)
            mark_done(args.out_dir, key)

    del model
    torch.cuda.empty_cache()
    log(f'  [{category}] done in {time.time() - started:.0f}s')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data_path', required=True, help='MVTec AD 2 root directory')
    ap.add_argument('--out_dir', default='./submission')
    ap.add_argument('--model', default=config.DEFAULT_MODEL)
    ap.add_argument('--sam', default=config.DEFAULT_SAM,
                    help='sam-vit-huge is stronger but much slower')
    ap.add_argument('--layers', type=int, nargs='+', default=config.DEFAULT_LAYERS,
                    help='indices on a 12-layer scale, rescaled to the backbone')
    ap.add_argument('--splits', nargs='+',
                    default=['test_private', 'test_private_mixed'])
    ap.add_argument('--categories', nargs='+', default=config.CATEGORIES)
    ap.add_argument('--scales', default='', help="e.g. '2:36,1:18'; empty = production")
    ap.add_argument('--bank_size', type=int, default=config.BANK_SIZE)
    ap.add_argument('--cand_size', type=int, default=config.CAND_SIZE)
    ap.add_argument('--enc_batch', type=int, default=config.ENC_BATCH)
    ap.add_argument('--max_train', type=int, default=config.MAX_TRAIN)
    ap.add_argument('--n_val', type=int, default=config.N_VAL)
    ap.add_argument('--seed', type=int, default=config.SEED)
    ap.add_argument('--amp', type=int, default=1)
    ap.add_argument('--cache_banks', type=int, default=1)
    ap.add_argument('--resume', type=int, default=1)
    ap.add_argument('--tiff_compression', default='zlib')
    ap.add_argument('--tiff_size', type=int, default=0)
    ap.add_argument('--hf_repo', default='', help="e.g. 'user/ad2-submission'")
    ap.add_argument('--hf_private', type=int, default=1)
    ap.add_argument('--hf_delete', type=int, default=1)
    ap.add_argument('--hf_retry', type=int, default=4)
    args = ap.parse_args()

    scales = parse_scales(args.scales)
    if scales:
        config.SCALES = scales
    config.AMP = bool(args.amp)
    config.ENC_BATCH = args.enc_batch

    log = make_logger(args.out_dir, stamp=False)
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    torch.manual_seed(args.seed)

    pipe = Pipeline(device=device, model=args.model, layers=args.layers,
                    sam=args.sam, enc_batch=args.enc_batch)

    log(f'device={device} backbone={args.model} patch={pipe.backbone.patch} '
        f'layers={pipe.layers}')
    log(f'sam={args.sam} scales={config.SCALES} overlap={config.OVERLAP} '
        f'bank={args.bank_size}')
    log(f'rule=p{config.RULE_PCT:g}x{config.RULE_GAIN} min_area={config.MIN_AREA} '
        f'max_prompts={config.MAX_PROMPTS} max_area_frac={config.MAX_AREA_FRAC}')
    log(f'splits={args.splits} out={args.out_dir}')
    if args.hf_repo:
        log(f'hf_repo={args.hf_repo} private={bool(args.hf_private)} '
            f'delete_after_push={bool(args.hf_delete)}')
    log(f'amp={config.AMP} tf32=True cache_banks={bool(args.cache_banks)} '
        f'resume={bool(args.resume)} '
        f'tiff_compression={args.tiff_compression or "none"} '
        f'tiff_size={args.tiff_size or "native"}')

    for category in args.categories:
        run_category(pipe, category, args, log)
    log('all categories done')


if __name__ == '__main__':
    main()

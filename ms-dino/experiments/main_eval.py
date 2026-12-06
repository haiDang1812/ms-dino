#!/usr/bin/env python3
"""Tables IV, V and the SegF1 block of Table VII — ``test_public``.

Three things in one pass over the public split:

  Table IV   full metric suite for the complete pipeline
  Table V    component ablation, seven arms
  Table VII  SegF1 split by the capture condition in each filename

**The arms.** Columns 1-4 add one stage each; 5-7 remove one from the complete
pipeline. Only ``noGuided`` and ``noCtx`` alter the continuous map, which is why
AUPRO0.05 is bit-identical at 56.96 across the others and Table V reports SegF1.

  thr        map -> threshold                      (no closing / fill / SAM)
  close      + morphological closing
  fill       + hole filling
  SAM        + box-prompt refinement               = complete pipeline
  noGuided   complete, minus the guided filter
  noCtx      complete, fine scale only (drops 2:36)
  noClose    complete, minus closing before SAM

**SegF1 is pooled** over every image of a category including defect-free ones,
so false positives on normal images count. Per-image F1 averaged is a different
number and is not comparable to the server's.

Also writes ``maps256_<cat>.npz`` — the 256 px map cache that
``condition_aupro.py`` reads for Table VII rather than re-running the pipeline.

    python -m experiments.main_eval --data /data/mvtec_ad_2 --out ./paper_eval

With ``--cache`` it reuses pre-computed score grids instead of re-encoding;
without it the pipeline is run from scratch.

Archived run: ``docs/logs/paper_eval_v2/log.txt``.
"""
import argparse
import os
import time

import numpy as np
import torch
from PIL import Image

from experiments._common import make_logger
from msdinosam import (Pipeline, capture_condition, config, find_test_split,
                       load_mask, pooled_f1, resize_mask, standard_suite,
                       tpfpfn, SUITE_KEYS)
from msdinosam.fusion import anomaly_map, fuse_max_z, upsample_grid
from msdinosam.postproc import guided_filter, load_gray, to_native

ARMS = ['thr', 'close', 'fill', 'SAM', 'noGuided', 'noCtx', 'noClose']
METRIC_ARMS = ['thr', 'fill', 'SAM']

#: Which binarisation stages each arm enables.
ARM_STAGES = {
    'thr':      dict(close=False, refine=False, fill=False),
    'close':    dict(close=True,  refine=False, fill=False),
    'fill':     dict(close=True,  refine=False, fill=True),
    'SAM':      dict(close=True,  refine=True,  fill=True),
    'noGuided': dict(close=True,  refine=True,  fill=True),
    'noCtx':    dict(close=True,  refine=True,  fill=True),
    'noClose':  dict(close=False, refine=True,  fill=True),
}


def variant_maps(pipe, grids, stats, pil):
    """The three continuous maps the arms need, for one image.

    ``full`` is the complete map. ``noGuided`` skips the guided filter.
    ``noCtx`` re-fuses the fine grid against itself, which is how dropping the
    context scale is expressed without changing the rest of the chain.
    """
    width, height = pil.size
    side = config.SCALES[0][0] * config.SCALES[0][1]
    dev = pipe.device

    full, radius = anomaly_map(grids, stats, pil, pipe.blur, dev)

    fused = fuse_max_z(grids[0], upsample_grid(grids[1], side, dev), stats)
    no_guided = to_native(fused, pipe.blur, (height, width), dev)

    fine_stats = (float(grids[0].mean()), float(grids[0].std()) + 1e-6)
    fine_only = fuse_max_z(grids[0], grids[0], (stats[0], fine_stats))
    no_ctx = guided_filter(to_native(fine_only, pipe.blur, (height, width), dev),
                           load_gray(pil, dev), radius)

    return {'full': full, 'noGuided': no_guided, 'noCtx': no_ctx}, radius


def evaluate_category(pipe, category, args, log):
    root = os.path.join(args.data, category)
    started = time.time()

    cache = os.path.join(args.cache, f'grids_{category}.npz') if args.cache else None
    if cache and os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        meta = np.load(os.path.join(args.cache, f'meta_{category}.npz'),
                       allow_pickle=True)
        paths = [str(p) for p in z['paths']]
        labels = np.array(z['labels'])
        grids_fine, grids_ctx = z['te_fine'], z['te_ctx']
        stats = [(float(m), float(s)) for m, s in meta['st']]
        threshold = float(meta['thr'])
        model = None
    else:
        model = pipe.fit_category(root, log=lambda m: log(f'[{category}]{m}'))
        stats, threshold = model.stats, model.threshold
        bad, good, gt_for = find_test_split(root)
        paths = list(bad) + list(good)
        labels = np.array([1] * len(bad) + [0] * len(good))
        grids_fine = grids_ctx = None

    log(f'[{category}] {len(paths)} images '
        f'(bad={int((labels == 1).sum())} good={int((labels == 0).sum())}) '
        f'thr={threshold:.4f}')

    counts = {a: np.zeros(3) for a in ARMS}
    cond_counts = {}
    store = {a: {'px': [], 'sp': []} for a in METRIC_ARMS}
    gt_eval, gt_256, gt_image, conditions = [], [], [], []

    for i, path in enumerate(paths):
        pil = Image.open(path)
        width, height = pil.size
        gt_native = (load_mask(path.replace('/bad/', '/ground_truth/bad/')
                                   .replace('.png', '_mask.png'), (height, width))
                     if labels[i] == 1 else np.zeros((height, width), bool))

        if grids_fine is not None:
            grids = [grids_fine[i], grids_ctx[i]]
        else:
            grids = pipe.score_grids(pil, model.banks, model.scales)

        maps, radius = variant_maps(pipe, grids, stats, pil)

        for arm in ARMS:
            key = {'noGuided': 'noGuided', 'noCtx': 'noCtx'}.get(arm, 'full')
            amap = maps[key]
            arr = amap.float().cpu().numpy()
            pred = pipe.binarise(arr, radius, threshold, pil, **ARM_STAGES[arm])
            counts[arm] += tpfpfn(gt_native, pred)

            if arm == 'SAM':
                cond = capture_condition(path)
                cond_counts[cond] = cond_counts.get(cond, np.zeros(3)) + \
                    tpfpfn(gt_native, pred)

            if arm in METRIC_ARMS:
                store[arm]['px'].append(_resize_map(amap, args.eval_res))
                store[arm]['sp'].append(float(arr.max()))
                if arm == 'SAM':
                    store[arm].setdefault('px256', []).append(
                        _resize_map(amap, config.EVAL_RES_CLASSIC).astype(np.float16))

        gt_eval.append(resize_mask(gt_native, args.eval_res))
        gt_256.append(resize_mask(gt_native, config.EVAL_RES_CLASSIC))
        gt_image.append(int(labels[i]))
        conditions.append(capture_condition(path))
        del maps

    gt_eval = np.stack(gt_eval)
    gt_image = np.array(gt_image)
    bad_mask = gt_image == 1

    segf1 = {a: pooled_f1(counts[a]) for a in ARMS}
    metrics = {}
    for arm in METRIC_ARMS:
        px = np.stack(store[arm]['px'])
        sp = np.array(store[arm]['sp'])
        metrics[arm] = standard_suite(gt_eval[bad_mask], px[bad_mask], gt_image, sp)

    log(f'[{category}] SegF1 ' + ' '.join(f'{a}={segf1[a]:.4f}' for a in ARMS)
        + f'  ({time.time() - started:.0f}s)')
    log(f'[{category}] complete-pipeline metrics ' +
        ' '.join(f'{k}={v:.4f}' for k, v in metrics['SAM'].items()))

    np.savez_compressed(
        os.path.join(args.out, f'maps256_{category}.npz'),
        px=np.stack(store['SAM']['px256']),
        gt=np.packbits(np.stack(gt_256), axis=None),
        gt_shape=np.array(np.stack(gt_256).shape),
        sp=np.array(store['SAM']['sp']), gs=gt_image,
        cond=np.array(conditions))

    by_condition = {c: pooled_f1(v) for c, v in sorted(cond_counts.items())}
    log(f'[{category}] SegF1 by capture condition: ' +
        '  '.join(f'{c}={v:.4f}' for c, v in by_condition.items()))

    if model is not None:
        del model
        torch.cuda.empty_cache()
    return segf1, metrics, by_condition


def _resize_map(amap, res):
    return torch.nn.functional.interpolate(
        amap[None, None].float(), size=(res, res),
        mode='bilinear', align_corners=False)[0, 0].cpu().numpy().astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default='../data')
    ap.add_argument('--cache', default='', help='directory of pre-computed grids')
    ap.add_argument('--cats', nargs='+', default=config.CATEGORIES)
    ap.add_argument('--sam', default=config.DEFAULT_SAM)
    ap.add_argument('--eval_res', type=int, default=config.EVAL_RES_AD2)
    ap.add_argument('--out', default='./paper_eval')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    log = make_logger(args.out)
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    pipe = Pipeline(device=device, sam=args.sam)

    log('=' * 100)
    log(f'main_eval cats={args.cats} eval_res={args.eval_res} sam={args.sam}')

    segf1, metrics, conditions = {}, {}, {}
    for category in args.cats:
        segf1[category], metrics[category], conditions[category] = \
            evaluate_category(pipe, category, args, log)

    log('=' * 100)
    log('TABLE V — component ablation, pooled SegF1, test_public')
    log(f'{"cat":<13}' + ''.join(f'{a:>13}' for a in ARMS))
    for c in args.cats:
        log(f'{c:<13}' + ''.join(f'{segf1[c][a]:>13.4f}' for a in ARMS))
    log(f'{"MEAN":<13}' + ''.join(
        f'{float(np.mean([segf1[c][a] for c in args.cats])):>13.4f}' for a in ARMS))

    log('')
    log('TABLE IV — full metric suite, test_public')
    for arm in METRIC_ARMS:
        log(f'-- {arm}')
        log(f'{"cat":<13}' + ''.join(f'{k:>10}' for k in SUITE_KEYS) + f'{"SegF1":>10}')
        for c in args.cats:
            log(f'{c:<13}' + ''.join(f'{metrics[c][arm][k]:>10.4f}' for k in SUITE_KEYS)
                + f'{segf1[c][arm]:>10.4f}')
        log(f'{"MEAN":<13}' + ''.join(
            f'{float(np.mean([metrics[c][arm][k] for c in args.cats])):>10.4f}'
            for k in SUITE_KEYS)
            + f'{float(np.mean([segf1[c][arm] for c in args.cats])):>10.4f}')
        log('')

    all_conditions = sorted({c for d in conditions.values() for c in d})
    if all_conditions:
        log('TABLE VII (SegF1 block) — by capture condition, complete pipeline')
        log(f'{"cat":<13}' + ''.join(f'{c:>15}' for c in all_conditions))
        for cat in conditions:
            log(f'{cat:<13}' + ''.join(
                f'{conditions[cat].get(c, float("nan")):>15.4f}'
                for c in all_conditions))
        log(f'{"MEAN":<13}' + ''.join(
            f'{float(np.nanmean([conditions[k].get(c, np.nan) for k in conditions])):>15.4f}'
            for c in all_conditions))


if __name__ == '__main__':
    main()

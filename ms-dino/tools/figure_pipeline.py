#!/usr/bin/env python3
"""Fig. 1 — render every stage of the pipeline on one image.

Writes one PNG per stage into ``<out_dir>/<category>__<image>/``, in the order
they appear in the method section, so the overview figure can be assembled from
real intermediates rather than redrawn.

    01  input + ground-truth contour
    02  window grid, one panel per scale
    03  the 25 fine crops as they enter the encoder
    04  1-NN distance grid, fine scale (144^2)
    05  1-NN distance grid, context scale (72^2)
    06  max-z fusion
    07  canvas 256 + Gaussian
    08  interpolated to native resolution, before guided filtering
    09  after the guided filter   <- this is the .tiff scored by AUPRO
    10  frozen threshold
    11  after morphological closing (the SAM seed)
    12  connected components -> box prompts
    13  the three masks SAM returns for the largest box
    14  union + hole fill        <- this is the .png scored by SegF1
    15  before/after SAM comparison
    16  zoom around the ground truth

Images are picked to span the defect-size range: ``--n`` images taken at even
quantiles of ground-truth area, so the smallest and largest defects both appear.

    python -m tools.figure_pipeline --data_path /data/mvtec_ad_2 --cats vial --out_dir ./figures

Needs the score-grid cache (``grids_<cat>.npz``, ``meta_<cat>.npz``); pass
``--cache_dir``. Without a cache the grids are recomputed, which is slow.
"""
import argparse
import os
import sys
import warnings

import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.ndimage import binary_fill_holes, find_objects, label as cc_label

matplotlib.use('Agg')
import matplotlib.patches as mp                              # noqa: E402
import matplotlib.pyplot as plt                              # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from msdinosam import config, contrast, load_sam                       # noqa: E402
from msdinosam.data import find_test_split, load_mask                  # noqa: E402
from msdinosam.fusion import fuse_max_z, upsample_grid                 # noqa: E402
from msdinosam.postproc import (gaussian_blur_module, guided_filter,   # noqa: E402
                                load_gray, morphological_closing, to_native)
from msdinosam.windowing import n_windows_per_side                     # noqa: E402

warnings.filterwarnings('ignore')
Image.MAX_IMAGE_PIXELS = None


def save(fig, directory, name):
    path = os.path.join(directory, name)
    fig.savefig(path, dpi=90, bbox_inches='tight')
    plt.close(fig)
    print('  ' + path)


def panel(img, title, cmap=None, figw=9):
    h, w = img.shape[:2]
    fig, ax = plt.subplots(figsize=(figw, figw * h / w))
    im = ax.imshow(img, cmap=cmap)
    ax.set_title(title, fontsize=11)
    ax.axis('off')
    if cmap is not None:
        fig.colorbar(im, ax=ax, fraction=0.03)
    return fig, ax


def overlay(ax, mask, colour=(1, 0, 0), alpha=0.75):
    r, g, b = colour
    ax.imshow(np.dstack([mask * r, mask * g, mask * b,
                         mask * alpha]).astype(float))


def window_boxes(width, height, tiles):
    """Window rectangles in image coordinates, for the grid panel."""
    n = n_windows_per_side(tiles)
    out = []
    for i in range(n):
        for j in range(n):
            x0 = round(j * width / (tiles * config.OVERLAP))
            y0 = round(i * height / (tiles * config.OVERLAP))
            out.append((x0, y0,
                        min(width, x0 + round(width / tiles)),
                        min(height, y0 + round(height / tiles))))
    return out, n


def pooled_f1_single(pred, gt):
    tp = (pred & gt).sum()
    return 2 * tp / (2 * tp + (pred & ~gt).sum() + (~pred & gt).sum() + 1e-9)


def render(path, gt_path, grids, stats, thr, args, blur, sam, proc, device):
    pil = Image.open(path)
    width, height = pil.size
    rgb = np.asarray(pil.convert('RGB'))
    gt = load_mask(gt_path, (height, width))
    name = os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(args.out_dir, f'{args.category}__{name}')
    os.makedirs(out, exist_ok=True)
    side = config.SCALES[0][0] * config.SCALES[0][1]
    print(f'[{args.category}] {name}  {width}x{height}  '
          f'GT={gt.sum()}px ({100 * gt.sum() / (height * width):.3f}%)  thr={thr:.2f}')

    # 01 input
    fig, ax = panel(rgb, f'Stage 0 — input  {width}x{height}\n{args.category}/{name}')
    ax.contour(gt, levels=[0.5], colors='lime', linewidths=1.4)
    save(fig, out, '01_input_and_GT.png')

    # 02/03 windowing
    for si, (tiles, grid_tile) in enumerate(config.SCALES):
        boxes, n = window_boxes(width, height, tiles)
        res = grid_tile * 16
        fig, ax = panel(rgb, f'Stage 1a — windowing, scale {tiles}:{grid_tile}\n'
                             f'{n}x{n} = {n * n} windows of '
                             f'{round(width / tiles)}x{round(height / tiles)}px '
                             f'-> {res}x{res} = {grid_tile}x{grid_tile} patches\n'
                             f'effective grid {tiles * grid_tile}x{tiles * grid_tile}')
        for x0, y0, x1, y1 in boxes:
            ax.add_patch(mp.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                                      ec='yellow', lw=0.7, alpha=0.45))
        x0, y0, x1, y1 = boxes[len(boxes) // 2]
        ax.add_patch(mp.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                                  ec='red', lw=2.5))
        ax.contour(gt, levels=[0.5], colors='lime', linewidths=1.2)
        save(fig, out, f'02_window_grid_scale{si + 1}_{tiles}x{tiles}.png')

        if si == 0:
            fig, axes = plt.subplots(n, n, figsize=(11, 11 * height / width))
            for q, (a, b, c, e) in enumerate(boxes):
                sub = axes[q // n][q % n]
                sub.imshow(pil.crop((a, b, c, e)).resize((160, 160), Image.BILINEAR))
                sub.axis('off')
            fig.suptitle(f'Stage 1b — the {n * n} crops entering ViT-L at {res}^2\n'
                         f'(half-crop stride: every interior cell seen 4 times)',
                         fontsize=11)
            save(fig, out, '03_crops_fine_scale.png')

    # 04/05 per-scale 1-NN grids
    fine, ctx = grids
    fig, _ = panel(fine, f'Stage 2 — 1-NN distance, fine {fine.shape[0]}x{fine.shape[0]}\n'
                         f'25 windows of 48x48 laid at stride 24, divided by visit count',
                   cmap='inferno')
    save(fig, out, '04_grid_1NN_fine.png')
    fig, _ = panel(ctx, f'Stage 2 — 1-NN distance, context {ctx.shape[0]}x{ctx.shape[0]}\n'
                        f'9 windows of 36x36, wider field and coarser',
                   cmap='inferno')
    save(fig, out, '05_grid_1NN_context.png')

    # 06 fusion
    fused = fuse_max_z(fine, upsample_grid(ctx, side, device), stats)
    fig, _ = panel(fused, 'Stage 3 — max-z fusion\n'
                          'z_c = (d_c - mu_c)/sigma_c ; out = mu_f + sigma_f * max(z_f, z_c)\n'
                          '(mu, sigma) measured on held-out train/good',
                   cmap='inferno')
    save(fig, out, '06_fusion_maxz.png')

    # 07 canvas + blur
    t = torch.from_numpy(np.ascontiguousarray(fused))[None, None].to(device).float()
    canvas = blur(F.interpolate(t, size=config.CANVAS, mode='bilinear',
                                align_corners=False))
    fig, _ = panel(canvas[0, 0].cpu().numpy(),
                   f'Stage 4a — canvas {config.CANVAS} + Gaussian '
                   f'k={config.SMOOTH_K} sigma={config.SMOOTH_SIGMA:g}',
                   cmap='inferno')
    save(fig, out, '07_canvas_blur.png')

    # 08 native, pre guided filter
    dense = to_native(fused, blur, (height, width), device)
    fig, ax = panel(dense.cpu().numpy(),
                    f'Stage 4b — interpolated to native {width}x{height}\n'
                    f'(before the guided filter — still blocky)', cmap='inferno')
    ax.contour(gt, levels=[0.5], colors='cyan', linewidths=0.9)
    save(fig, out, '08_native_pre_guided.png')

    # 09 guided filter — the scored continuous output
    radius = max(1, round(min(height, width) / side))
    nat = guided_filter(dense, load_gray(pil, device), radius)
    amap = nat.float().cpu().numpy()
    fig, ax = panel(amap, f'Stage 5 — GUIDED FILTER (r={radius}, eps={config.GUIDED_EPS:g}), '
                          f'guide = grayscale\nthe map snaps to real object boundaries\n'
                          f'>>> this is the .tiff scored by AUPRO0.05', cmap='inferno')
    ax.contour(gt, levels=[0.5], colors='cyan', linewidths=0.9)
    save(fig, out, '09_guided_filter_TIFF_OUTPUT.png')

    # 10 threshold
    raw = amap > thr
    fig, ax = panel(rgb, f'Stage 6 — frozen threshold\n'
                         f'tau = P{config.RULE_PCT:g}(held-out train/good) x {config.RULE_GAIN} '
                         f'= {thr:.2f}\npositive = {raw.sum()}px')
    overlay(ax, raw)
    ax.contour(gt, levels=[0.5], colors='lime', linewidths=1.2)
    save(fig, out, '10_threshold.png')

    # 11 closing -> SAM seed
    seed = morphological_closing(nat > thr, 2 * radius + 1).cpu().numpy().astype(bool)
    fig, ax = panel(rgb, f'Stage 7 — closing {2 * radius + 1}x{2 * radius + 1} '
                         f'(dilate then erode)\n{raw.sum()} -> {seed.sum()}px')
    overlay(ax, seed)
    ax.contour(gt, levels=[0.5], colors='lime', linewidths=1.2)
    save(fig, out, '11_closing_SEED.png')

    # 12 components -> box prompts
    labels, n_comp = cc_label(seed)
    boxes = []
    if n_comp:
        areas = np.bincount(labels.ravel(), minlength=n_comp + 1)
        areas[0] = 0
        slices = find_objects(labels)
        for i in [int(q) for q in np.argsort(-areas)
                  if areas[q] >= config.MIN_AREA][:config.MAX_PROMPTS]:
            sl = slices[i - 1]
            if sl is not None:
                boxes.append([float(sl[1].start), float(sl[0].start),
                              float(sl[1].stop), float(sl[0].stop)])
    fig, ax = panel(rgb, f'Stage 8 — connected components -> SAM box prompts\n'
                         f'{n_comp} components, drop <{config.MIN_AREA}px, '
                         f'keep {len(boxes)} largest (max {config.MAX_PROMPTS})')
    overlay(ax, seed, alpha=0.5)
    for x0, y0, x1, y1 in boxes:
        ax.add_patch(mp.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                                  ec='yellow', lw=2.2))
    ax.contour(gt, levels=[0.5], colors='lime', linewidths=1.2)
    save(fig, out, '12_components_and_prompts.png')

    # 13/14 SAM
    final = np.zeros((height, width), bool)
    if boxes:
        cap = config.MAX_AREA_FRAC * height * width
        with torch.no_grad():
            inputs = proc(pil.convert('RGB'), input_boxes=[boxes],
                          return_tensors='pt').to(device)
            outputs = sam(**inputs, multimask_output=True)
            masks = proc.image_processor.post_process_masks(
                outputs.pred_masks.cpu(), inputs['original_sizes'].cpu(),
                inputs['reshaped_input_sizes'].cpu())[0]
            iou = outputs.iou_scores.cpu()[0]

        candidates = [masks[0, q].numpy() for q in range(masks.shape[1])]
        scores = [contrast(amap, c, radius) if c.sum() <= cap else -1e9
                  for c in candidates]
        by_iou, by_contrast = int(torch.argmax(iou[0])), int(np.argmax(scores))
        fig, axes = plt.subplots(1, 3, figsize=(16, 16 * height / width / 2.6))
        for q in range(3):
            axes[q].imshow(rgb, alpha=0.6)
            overlay(axes[q], candidates[q], alpha=0.8)
            tags = []
            if q == by_iou:
                tags.append('<- kept (highest IoU)')
            if q == by_contrast:
                tags.append('<- highest contrast')
            axes[q].set_title(f'mask {q}: {candidates[q].sum()}px\n'
                              f'iou={float(iou[0][q]):.3f} contrast={scores[q]:.2f}\n'
                              + ' '.join(tags), fontsize=9)
            axes[q].axis('off')
        fig.suptitle('Stage 9 — SAM returns 3 masks per box (shown for the largest)',
                     fontsize=12)
        save(fig, out, '13_sam_three_masks.png')

        for j in range(masks.shape[0]):
            best = masks[j, int(torch.argmax(iou[j]))].numpy()
            if best.sum() <= cap:
                final |= best
        torch.cuda.empty_cache()
    final = binary_fill_holes(final)

    before_sam = binary_fill_holes(seed)
    fig, ax = panel(rgb, f'Stage 10 — mask union + hole fill\n'
                         f'>>> this is the .png scored by SegF1   '
                         f'F1={pooled_f1_single(final, gt):.4f}')
    overlay(ax, final, alpha=0.7)
    ax.contour(gt, levels=[0.5], colors='lime', linewidths=1.4)
    save(fig, out, '14_FINAL_PNG_OUTPUT.png')

    # 15 before/after SAM
    wide = width > 2.2 * height
    fig, axes = (plt.subplots(3, 1, figsize=(9, 9 * 3 * height / width)) if wide
                 else plt.subplots(1, 3, figsize=(16, 16 * height / width / 2.6)))
    items = [(gt, 'GROUND TRUTH', (0, 1, 0)),
             (before_sam, f'before SAM (closing+fill)  F1={pooled_f1_single(before_sam, gt):.4f}', (1, 0, 0)),
             (final, f'after SAM  F1={pooled_f1_single(final, gt):.4f}', (1, 0, 0))]
    for sub, (mask, title, colour) in zip(np.ravel(axes), items):
        sub.imshow(rgb, alpha=0.6)
        overlay(sub, mask, colour, 0.8)
        sub.set_title(title, fontsize=10)
        sub.axis('off')
    fig.suptitle('Comparison — what SAM contributes', fontsize=12)
    save(fig, out, '15_before_after_SAM.png')

    # 16 zoom
    if gt.any():
        ys, xs = np.where(gt)
        pad = max(60, int(0.9 * max(ys.max() - ys.min(), xs.max() - xs.min())))
        y0, y1 = max(0, ys.min() - pad), min(height, ys.max() + pad)
        x0, x1 = max(0, xs.min() - pad), min(width, xs.max() + pad)

        def crop(a):
            return a[y0:y1, x0:x1]

        fig, axes = plt.subplots(1, 5, figsize=(20, 20 * (y1 - y0) / (x1 - x0) / 5.2))
        axes[0].imshow(crop(rgb))
        axes[0].set_title('input', fontsize=10)
        axes[1].imshow(crop(amap), cmap='inferno')
        axes[1].contour(crop(gt), levels=[0.5], colors='cyan', linewidths=1.0)
        axes[1].set_title('map after guided filter', fontsize=10)
        for sub, (mask, title, colour) in zip(
                axes[2:], [(crop(gt), 'GT', (0, 1, 0)),
                           (crop(before_sam), 'before SAM', (1, 0, 0)),
                           (crop(final), 'after SAM', (1, 0, 0))]):
            sub.imshow(crop(rgb), alpha=0.6)
            overlay(sub, mask, colour, 0.85)
            sub.set_title(title, fontsize=10)
        for sub in axes:
            sub.axis('off')
        fig.suptitle(f'Zoom around GT — {x1 - x0}x{y1 - y0}px region of a '
                     f'{width}x{height} image  (GT = {gt.sum()}px = '
                     f'{100 * gt.sum() / (height * width):.4f}%)', fontsize=11)
        save(fig, out, '16_zoom_around_GT.png')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data_path', required=True)
    ap.add_argument('--cats', nargs='+', default=['vial'])
    ap.add_argument('--cache_dir', default='./fill',
                    help='directory holding grids_<cat>.npz and meta_<cat>.npz')
    ap.add_argument('--out_dir', default='./figures')
    ap.add_argument('--n', type=int, default=2,
                    help='images per category, spread over the defect-size range')
    ap.add_argument('--sam', default=config.DEFAULT_SAM)
    args = ap.parse_args()

    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    blur = gaussian_blur_module(device=device)
    sam, proc = load_sam(args.sam, device)

    for category in args.cats:
        args.category = category
        grids_file = os.path.join(args.cache_dir, f'grids_{category}.npz')
        if not os.path.exists(grids_file):
            print(f'[{category}] no cache at {grids_file} -> skipped')
            continue
        z = np.load(grids_file, allow_pickle=True)
        meta = np.load(os.path.join(args.cache_dir, f'meta_{category}.npz'))
        stats = [(float(meta['st'][i][0]), float(meta['st'][i][1])) for i in range(2)]
        thr = float(meta['thr'])
        paths = [str(x) for x in z['paths']]
        labels = [int(x) for x in z['labels']]

        _, _, gt_for = find_test_split(os.path.join(args.data_path, category))
        # Spread the picks over the defect-size range so the figure shows both
        # the smallest and largest defects, not two mid-sized ones.
        bad = [k for k in range(len(paths)) if labels[k] == 1]
        areas = np.array([
            np.asarray(Image.open(gt_for(paths[k])).convert('L')).astype(bool).sum()
            for k in bad], float)
        order = np.argsort(areas)
        picks = [bad[order[i]] for i in np.linspace(0, len(order) - 1, args.n).astype(int)]

        for k in picks:
            render(paths[k], gt_for(paths[k]),
                   [z['te_fine'][k], z['te_ctx'][k]], stats, thr,
                   args, blur, sam, proc, device)


if __name__ == '__main__':
    main()

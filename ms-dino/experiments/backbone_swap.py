#!/usr/bin/env python3
"""Table VIII — backbone swap with the windowing held fixed.

How large an encoder the method requires is usually inherited without
measurement. Here the backbone is swapped while windowing, coreset, threshold
rule and post-processing stay fixed: **every** variant receives the same 25
windows at 768^2 and produces the same 48x48 grid, with CNN features
average-pooled to that grid in the manner of PatchCore.

That control is the point. An earlier comparison in this project gave the CNN a
whole-image resize and the ViT a windowed input, which confounds representation
with input resolution and cannot be read. Holding the tiling fixed locates the
gap in the backbone.

Runs at diagnostic scale — four categories, single scale, bank of 12,000, no
refinement — so absolute values sit below the full pipeline and only the
ordering is meaningful. Part of the gap also falls inside the 4.2-point seed
noise floor.

    python -m experiments.backbone_swap --data_path /data/mvtec_ad_2 --out_dir ./backbone

Archived run: ``docs/logs/diag55_fixed/log.txt``.
"""
import argparse
import glob
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from experiments._common import make_logger
from msdinosam import aupro05, config, load_backbone, resolve_layers, to_tensor
from msdinosam.bank import coreset
from msdinosam.data import find_test_split, load_mask, resize_mask
from msdinosam.fusion import anomaly_map
from msdinosam.postproc import gaussian_blur_module, morphological_closing
from msdinosam.scoring import nn_distance
from msdinosam.windowing import n_windows_per_side, window_crops

CNN_NAMES = ('r18', 'r50', 'wr50')


class CNNBackbone:
    """ImageNet-supervised CNN producing the same 48x48 grid as the ViT.

    layer2 (stride 8 -> 96x96 at 768) and layer3 (stride 16 -> 48x48) are both
    average-pooled to the grid and concatenated, which is what PatchCore does.
    """

    def __init__(self, name, grid_tile, device):
        import torchvision.models as tvm
        spec = {'r50': (tvm.resnet50, tvm.ResNet50_Weights.IMAGENET1K_V2),
                'wr50': (tvm.wide_resnet50_2, tvm.Wide_ResNet50_2_Weights.IMAGENET1K_V2),
                'r18': (tvm.resnet18, tvm.ResNet18_Weights.IMAGENET1K_V1)}[name]
        model = spec[0](weights=spec[1]).to(device).eval()
        self.stem = torch.nn.Sequential(model.conv1, model.bn1, model.relu,
                                        model.maxpool, model.layer1)
        self.layer2, self.layer3 = model.layer2, model.layer3
        self.grid_tile = grid_tile
        self.device = device
        self.name = name

    @torch.no_grad()
    def feats(self, x):
        h = self.stem(x.to(self.device))
        f2 = self.layer2(h)
        f3 = self.layer3(f2)
        g = self.grid_tile
        f = torch.cat([F.adaptive_avg_pool2d(f2, (g, g)),
                       F.adaptive_avg_pool2d(f3, (g, g))], 1)
        return f.permute(0, 2, 3, 1).reshape(f.shape[0], g * g, -1)


class ViTBackbone:
    """Thin adapter so a DINOv2/v3 encoder matches the CNN interface."""

    def __init__(self, name, grid_tile, device):
        self.backbone = load_backbone(name, device)
        self.layers = resolve_layers(self.backbone)
        self.grid_tile = grid_tile
        self.device = device
        self.name = name

    @torch.no_grad()
    def feats(self, x):
        g = self.grid_tile
        return self.backbone.extract(x, self.layers)[:, :g * g]


def make_backbone(name, grid_tile, device):
    cls = CNNBackbone if name in CNN_NAMES else ViTBackbone
    return cls(name, grid_tile, device)


@torch.no_grad()
def score(net, pil, batch, bank, tiles, grid_tile, res, device):
    """Identical to the production scoring path, for any feature extractor."""
    crops = window_crops(pil, tiles)
    feats = []
    for s in range(0, len(crops), batch):
        feats.append(net.feats(torch.stack([to_tensor(c, res)
                                            for c in crops[s:s + batch]])))
    feats = torch.cat(feats, 0)

    n = n_windows_per_side(tiles)
    step = grid_tile // config.OVERLAP
    side = tiles * grid_tile
    acc = np.zeros((side, side))
    cnt = np.zeros((side, side))
    for k in range(n * n):
        d = nn_distance(feats[k].reshape(grid_tile, grid_tile, -1), bank, device)
        i, j = k // n, k % n
        acc[i * step:i * step + grid_tile, j * step:j * step + grid_tile] += d
        cnt[i * step:i * step + grid_tile, j * step:j * step + grid_tile] += 1
    return (acc / cnt).astype(np.float32)


def run_category(net, category, args, blur, device, log):
    tiles, grid_tile = config.SCALES[0]
    res = grid_tile * 16
    side = tiles * grid_tile
    scales = [(tiles, grid_tile)] * 2

    root = os.path.join(args.data_path, category)
    train = sorted(glob.glob(os.path.join(root, 'train', 'good', '*.png')))
    bank_imgs = train[:args.n_train]
    held = train[args.n_train:args.n_train + args.n_val]

    n = n_windows_per_side(tiles)
    keep = max(32, args.cand * 2 // max(1, len(bank_imgs) * n * n))
    acc = []
    for path in bank_imgs:
        crops = window_crops(Image.open(path), tiles)
        feats = []
        for s in range(0, len(crops), args.enc_batch):
            feats.append(net.feats(torch.stack(
                [to_tensor(c, res) for c in crops[s:s + args.enc_batch]])))
        f = torch.cat(feats, 0).reshape(-1, torch.cat(feats, 0).shape[-1])
        acc.append(f[torch.randperm(f.shape[0])[:n * n * keep]].cpu())
    cand = torch.cat(acc, 0)
    cand = cand[torch.randperm(cand.shape[0])[:args.cand]].to(device)
    bank = coreset(cand, min(args.bank, cand.shape[0]), device)
    del cand, acc
    torch.cuda.empty_cache()

    def to_map(pil, grid, size_hw):
        # Single scale: fuse the grid against itself so the production code
        # path runs with the context scale contributing nothing.
        stats = [(float(grid.mean()), float(grid.std()) + 1e-6)] * 2
        return anomaly_map([grid, grid], stats, pil, blur, device, scales,
                           size_hw=size_hw)

    held_px = []
    for path in held:
        pil = Image.open(path)
        width, height = pil.size
        amap, _ = to_map(pil, score(net, pil, args.enc_batch, bank, tiles,
                                    grid_tile, res, device), (height, width))
        held_px.append(amap.float().cpu().numpy().ravel()[::8])
        del amap
    thr = float(np.percentile(np.concatenate(held_px),
                              config.RULE_PCT)) * config.RULE_GAIN

    bad, good, gt_for = find_test_split(root)
    items = ([(p, gt_for(p), 1) for p in bad[:args.n_eval]]
             + [(p, None, 0) for p in good[:args.n_eval // 2]])

    counts = np.zeros(3, np.float64)
    preds, gts = [], []
    eval_res = args.aupro_res
    started = time.time()
    for path, gt_path, label in items:
        pil = Image.open(path)
        width, height = pil.size
        grid = score(net, pil, args.enc_batch, bank, tiles, grid_tile, res, device)
        gt_native = (load_mask(gt_path, (height, width)) if label == 1
                     else np.zeros((height, width), bool))
        gts.append(resize_mask(gt_native, eval_res, Image.BOX).astype(np.uint8))

        amap, _ = to_map(pil, grid, (height, width))
        radius = max(1, round(min(height, width) / side))
        pred = morphological_closing(amap > thr, 2 * radius + 1).cpu().numpy().astype(bool)
        counts += ((pred & gt_native).sum(), (pred & ~gt_native).sum(),
                   (~pred & gt_native).sum())
        del amap

        small, _ = to_map(pil, grid, (eval_res, eval_res))
        preds.append(small.float().cpu().numpy())

    seconds = (time.time() - started) / len(items)
    tp, fp, fn = counts
    f1 = float(2 * tp / (2 * tp + fp + fn + 1e-9))
    au = float(aupro05(preds, gts))
    log(f'    [{net.name}][{category}] SegF1={f1:.4f} AUPRO={au:.4f}  {seconds:.2f}s/image')
    del bank
    torch.cuda.empty_cache()
    return {'f1': f1, 'aupro': au, 't': seconds}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data_path', required=True)
    ap.add_argument('--out_dir', default='./backbone')
    ap.add_argument('--backbones', nargs='+',
                    default=['r18', 'r50', 'wr50', 'v3_base', 'v3_large'])
    ap.add_argument('--n_train', type=int, default=50)
    ap.add_argument('--n_val', type=int, default=8)
    ap.add_argument('--n_eval', type=int, default=24)
    ap.add_argument('--bank', type=int, default=12_000)
    ap.add_argument('--cand', type=int, default=80_000)
    ap.add_argument('--enc_batch', type=int, default=8)
    ap.add_argument('--aupro_res', type=int, default=config.EVAL_RES_AD2)
    ap.add_argument('--categories', nargs='+',
                    default=['can', 'sheet_metal', 'vial', 'fabric'])
    ap.add_argument('--resume', type=int, default=1)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    log = make_logger(args.out_dir, stamp=False)
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    config.AMP = False                      # fp32 so the comparison is clean
    blur = gaussian_blur_module(device=device)
    _, grid_tile = config.SCALES[0]

    log('TABLE VIII — backbone swap. Every backbone: 25 windows (3:48) -> 768^2 -> 48x48 grid.')
    log('  CNN: layer2 avgpool 48 || layer3 avgpool 48 (PatchCore style). ViT: mean of 8 layers.')

    results = {}
    for name in args.backbones:
        cached = os.path.join(args.out_dir, f'res_{name}.npz')
        if args.resume and os.path.exists(cached):
            results[name] = np.load(cached, allow_pickle=True)['d'].item()
            log(f'  [{name}] reusing cached result')
            continue
        try:
            net = make_backbone(name, grid_tile, device)
        except Exception as e:
            log(f'  [{name}] could not load: {e}')
            continue
        log(f'  [{name}] start')
        results[name] = {c: run_category(net, c, args, blur, device, log)
                         for c in args.categories}
        np.savez(cached, d=np.array(results[name], dtype=object))
        del net
        torch.cuda.empty_cache()

    if not results:
        return
    cats = args.categories
    for key, label in (('f1', 'SegF1'), ('aupro', 'AUPRO0.05'), ('t', 's/image')):
        log('\n' + '=' * 82 + f'\n===== {label} =====')
        log('  ' + f'{"backbone":11s}' + ''.join(f'{c[:11]:>12s}' for c in cats)
            + f'{"mean":>10s}')
        for name in results:
            present = [c for c in cats if c in results[name]]
            log(f'  {name:11s}' + ''.join(f'{results[name][c][key]:12.4f}' for c in present)
                + f'{float(np.mean([results[name][c][key] for c in present])):10.4f}')

    if 'v3_large' in results:
        base = float(np.mean([results['v3_large'][c]['aupro'] for c in cats]))
        base_t = float(np.mean([results['v3_large'][c]['t'] for c in cats]))
        log('')
        for name in results:
            if name == 'v3_large':
                continue
            present = [c for c in cats if c in results[name]]
            au = float(np.mean([results[name][c]['aupro'] for c in present]))
            t = float(np.mean([results[name][c]['t'] for c in present]))
            log(f'  {name:11s} AUPRO = {100 * au / base:5.1f}% of v3_large | '
                f'{base_t / t:5.1f}x faster')


if __name__ == '__main__':
    main()

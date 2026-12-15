"""PyTorch vs TensorRT encoder: features, per-image maps/masks, metrics, speed.

    python triton/trt/compare.py --category vial --n-bad 20 --n-good 10
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from msdinosam.backbone import to_tensor                      # noqa: E402
from msdinosam.metrics import compute_pro_with_limit, pooled_f1, tpfpfn  # noqa: E402
from msdinosam.pipeline import CategoryModel, Pipeline       # noqa: E402
from msdinosam.windowing import window_crops                  # noqa: E402
from trt_backbone import TRTBackbone                          # noqa: E402

ENG = REPO / "triton/trt/engines"


def gt_of(p):
    g = p.parent.parent / "ground_truth" / "bad" / (p.stem + "_mask.png")
    return np.asarray(Image.open(g)) > 0 if g.exists() else None


def run(pipe, model, paths):
    maps, masks, secs = [], [], []
    for p in paths:
        pil = Image.open(p).convert("RGB")
        torch.cuda.synchronize(); t = time.time()
        arr, mask = pipe.predict(pil, model, close=True, refine=True, fill=True)
        torch.cuda.synchronize(); secs.append(time.time() - t)
        maps.append(arr); masks.append(mask)
    return maps, masks, secs


def metrics(paths, maps, masks, size=256):
    counts = np.zeros(3)
    gts_s, maps_s = [], []
    for p, a, m in zip(paths, maps, masks):
        g = gt_of(p)
        g = np.zeros_like(m) if g is None else g
        counts += tpfpfn(g, m)
        if gt_of(p) is not None:
            gts_s.append(np.asarray(Image.fromarray(g.astype(np.uint8)).resize((size, size), Image.NEAREST)))
            maps_s.append(np.asarray(Image.fromarray(a).resize((size, size), Image.BILINEAR)))
    aupro = compute_pro_with_limit(np.stack(gts_s).astype(np.uint8), np.stack(maps_s), 0.05)
    return 100 * aupro, 100 * pooled_f1(counts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="vial")
    ap.add_argument("--data", default="/workspace/data")
    ap.add_argument("--n-bad", type=int, default=20)
    ap.add_argument("--n-good", type=int, default=10)
    a = ap.parse_args()

    root = Path(a.data) / a.category / "test_public"
    paths = sorted((root / "bad").glob("*.png"))[:a.n_bad] + sorted((root / "good").glob("*.png"))[:a.n_good]
    pipe = Pipeline(device="cuda:0", load_sam_model=True)
    model = CategoryModel.load(str(REPO / f"banks/{a.category}.pt"), "cuda:0")
    torch_bb = pipe.backbone
    trt_bb = TRTBackbone({768: ENG / "dinov3_vitl16_768.plan", 576: ENG / "dinov3_vitl16_576.plan"})

    # 1) feature parity on real windows of one image
    pil = Image.open(paths[0]).convert("RGB")
    for tiles, res in [(3, 768), (2, 576)]:
        x = torch.stack([to_tensor(c, res) for c in window_crops(pil, tiles)[:8]])
        f_pt = torch_bb.extract(x, pipe.layers)
        f_rt = trt_bb.extract(x, pipe.layers)
        cos = torch.nn.functional.cosine_similarity(f_pt, f_rt, dim=-1)
        rel = (f_pt - f_rt).norm() / f_pt.norm()
        print(f"features {res}: cosine mean {cos.mean():.5f} min {cos.min():.5f} | rel. L2 err {rel:.4f}")

    # 2) whole pipeline, same images, both encoders
    run(pipe, model, paths[:1])                               # warm-up
    maps_pt, masks_pt, t_pt = run(pipe, model, paths)
    pipe.backbone = trt_bb
    run(pipe, model, paths[:1])
    maps_rt, masks_rt, t_rt = run(pipe, model, paths)
    pipe.backbone = torch_bb

    diff = [np.abs(x - y).max() / (np.abs(x).max() + 1e-9) for x, y in zip(maps_pt, maps_rt)]
    iou = [((x & y).sum() / max((x | y).sum(), 1)) if (x | y).any() else 1.0
           for x, y in zip(masks_pt, masks_rt)]
    same_verdict = sum(bool(x.any()) == bool(y.any()) for x, y in zip(masks_pt, masks_rt))
    print(f"\n{len(paths)} images of {a.category}")
    print(f"anomaly map max rel. diff: median {np.median(diff):.4f}  worst {max(diff):.4f}")
    print(f"mask IoU PyTorch vs TRT:   mean {np.mean(iou):.4f}  worst {min(iou):.4f}")
    print(f"same OK/NG verdict:        {same_verdict}/{len(paths)}")
    au_pt, f1_pt = metrics(paths, maps_pt, masks_pt)
    au_rt, f1_rt = metrics(paths, maps_rt, masks_rt)
    print(f"AUPRO0.05 (256 px, subset): PyTorch {au_pt:.2f}  TRT {au_rt:.2f}")
    print(f"SegF1 (pooled, subset):     PyTorch {f1_pt:.2f}  TRT {f1_rt:.2f}")
    print(f"time per image:             PyTorch {np.mean(t_pt):.2f}s  TRT {np.mean(t_rt):.2f}s"
          f"  ({np.mean(t_pt) / np.mean(t_rt):.2f}x)")


if __name__ == "__main__":
    main()

"""AUPRO0.05 / SegF1 / time on the same images for three serving variants:

  A. PyTorch pipeline (Chapter 4 evaluation code)
  B. ensemble, preprocess on CPU (PIL)      -> TensorRT -> postprocess
  C. ensemble, preprocess on GPU (DLPack)   -> TensorRT -> postprocess

    PYTHONPATH=/workspace/trt_pkgs python triton/tests/e2e_metrics.py --n-bad 20 --n-good 10
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench_preprocess as bp                                   # noqa: E402  (fake pb_utils + loaders)
from msdinosam.metrics import compute_pro_with_limit, pooled_f1, tpfpfn  # noqa: E402


def gt_of(p):
    g = p.parent.parent / "ground_truth" / "bad" / (p.stem + "_mask.png")
    return np.asarray(Image.open(g)) > 0 if g.exists() else None


def score(paths, maps, masks, size=256):
    counts, gts, ms = np.zeros(3), [], []
    for p, a, m in zip(paths, maps, masks):
        g = gt_of(p)
        counts += tpfpfn(np.zeros_like(m) if g is None else g, m)
        if g is not None:
            gts.append(np.asarray(Image.fromarray(g.astype(np.uint8)).resize((size, size), Image.NEAREST)))
            ms.append(np.asarray(Image.fromarray(a).resize((size, size), Image.BILINEAR)))
    return 100 * compute_pro_with_limit(np.stack(gts).astype(np.uint8), np.stack(ms), 0.05), 100 * pooled_f1(counts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="vial")
    ap.add_argument("--n-bad", type=int, default=20)
    ap.add_argument("--n-good", type=int, default=10)
    a = ap.parse_args()
    root = Path("/workspace/data") / a.category / "test_public"
    paths = sorted((root / "bad").glob("*.png"))[:a.n_bad] + sorted((root / "good").glob("*.png"))[:a.n_good]
    imgs = [np.asarray(Image.open(p).convert("RGB")) for p in paths]
    results = {}

    # A. PyTorch
    from msdinosam.pipeline import CategoryModel, Pipeline
    pipe = Pipeline(device="cuda:0", load_sam_model=True)
    model = CategoryModel.load(str(bp.REPO / f"banks/{a.category}.pt"), "cuda:0")
    pipe.predict(Image.fromarray(imgs[0]), model)
    out, ts = [], []
    for img in imgs:
        torch.cuda.synchronize(); t = time.time()
        out.append(pipe.predict(Image.fromarray(img), model))
        torch.cuda.synchronize(); ts.append(time.time() - t)
    results["A. PyTorch"] = (out, ts)
    del pipe, model
    torch.cuda.empty_cache()

    # B / C. ensemble chain with either preprocess
    from trt_backbone import TRTBackbone
    post = bp.load("postprocess", {"banks_dir": "", "max_cached_categories": "2"})
    eng = bp.TRITON / "trt/engines"
    trt_bb = TRTBackbone({768: eng / "dinov3_vitl16_768_b25.plan", 576: eng / "dinov3_vitl16_576_b9.plan"})
    layers = [4, 6, 8, 10, 12, 14, 16, 18]
    for label, params, kind in [("B. ensemble, CPU preprocess", {"device": "cpu"}, "CPU"),
                                ("C. ensemble, GPU preprocess (DLPack)", {"device": "gpu"}, "GPU")]:
        pre = bp.load("preprocess", params, kind=kind)

        def run(img):
            r = pre.execute([bp.Request(IMAGE=img)])[0]
            w = [bp.on_gpu(r.tensors[n], False) for n in ("WIN_FINE", "WIN_CTX")]
            f = [trt_bb.extract(x, layers) for x in w]
            r = post.execute([bp.Request(IMAGE=img, CATEGORY=np.array([a.category.encode()], object),
                                         REFINE=np.array([True]), FEAT_FINE=f[0], FEAT_CTX=f[1])])[0]
            assert r.error is None, r.error
            return r.tensors["ANOMALY_MAP"].as_numpy(), r.tensors["MASK"].as_numpy().astype(bool)

        run(imgs[0])
        out, ts = [], []
        for img in imgs:
            torch.cuda.synchronize(); t = time.time()
            out.append(run(img))
            torch.cuda.synchronize(); ts.append(time.time() - t)
        results[label] = (out, ts)

    ref_masks = [m for _, m in results["A. PyTorch"][0]]
    print(f"\n{len(paths)} images of {a.category} ({a.n_bad} bad + {a.n_good} good), steps run sequentially\n")
    print(f"{'variant':40s} {'AUPRO0.05':>9s} {'SegF1':>7s} {'s/image':>8s} {'speed-up':>8s} {'verdict=A':>9s} {'IoU vs A':>8s}")
    t_ref = np.mean(results["A. PyTorch"][1])
    for label, (out, ts) in results.items():
        maps, masks = [m for m, _ in out], [k for _, k in out]
        au, f1 = score(paths, maps, masks)
        same = sum(x.any() == y.any() for x, y in zip(masks, ref_masks))
        ious = [((x & y).sum() / (x | y).sum()) if (x | y).any() else 1.0 for x, y in zip(masks, ref_masks)]
        print(f"{label:40s} {au:9.2f} {f1:7.2f} {np.mean(ts):8.2f} {t_ref / np.mean(ts):7.2f}x "
              f"{same:5d}/{len(paths)} {np.mean(ious):8.3f}")


if __name__ == "__main__":
    main()

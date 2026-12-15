"""Preprocess on CPU (PIL, host tensors) vs on GPU (torch, DLPack): speed and parity.

For each image: time of the preprocess step including getting the windows
onto the GPU (what TensorRT needs), then window / feature / final-mask
agreement between the two paths.

    PYTHONPATH=/workspace/trt_pkgs python triton/tests/bench_preprocess.py --n 6
"""
import argparse
import importlib.util
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
TRITON = HERE.parent
REPO = TRITON.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(TRITON / "trt"))

pb = types.ModuleType("triton_python_backend_utils")


class Tensor:
    def __init__(self, name, data):
        self.name, self.data = name, data

    @staticmethod
    def from_dlpack(name, capsule):
        return Tensor(name, torch.utils.dlpack.from_dlpack(capsule))

    def as_numpy(self):
        return self.data.cpu().numpy() if torch.is_tensor(self.data) else np.asarray(self.data)

    def is_cpu(self):
        return not (torch.is_tensor(self.data) and self.data.is_cuda)

    def to_dlpack(self):
        return torch.utils.dlpack.to_dlpack(self.data)


class InferenceResponse:
    def __init__(self, output_tensors, error=None):
        self.tensors = {t.name: t for t in output_tensors}
        self.error = error


class Request:
    def __init__(self, **tensors):
        self.tensors = {k: Tensor(k, v) for k, v in tensors.items()}


pb.Tensor, pb.InferenceResponse, pb.TritonError = Tensor, InferenceResponse, Exception
pb.Logger = type("Logger", (), {"log_info": staticmethod(lambda m: None)})
pb.get_input_tensor_by_name = lambda req, name: req.tensors.get(name)
sys.modules["triton_python_backend_utils"] = pb


def load(name, params=None, kind="GPU"):
    spec = importlib.util.spec_from_file_location(
        f"{name}_{id(params)}", TRITON / "model_repository" / name / "1" / "model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    m = mod.TritonPythonModel()
    m.initialize({"model_config": json.dumps({"parameters": {
        k: {"string_value": v} for k, v in (params or {}).items()}}),
        "model_instance_kind": kind, "model_instance_device_id": "0"})
    return m


def on_gpu(t, pinned):
    """What Triton does with a host output before TensorRT can read it."""
    if t.is_cpu():
        x = torch.from_numpy(t.as_numpy())
        if pinned:
            x = x.pin_memory()
        return x.to("cuda:0", non_blocking=False)
    return t.data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="vial")
    ap.add_argument("--n", type=int, default=6)
    a = ap.parse_args()
    from trt_backbone import TRTBackbone

    root = Path("/workspace/data") / a.category / "test_public"
    paths = (sorted((root / "bad").glob("*.png"))[:a.n - a.n // 3]
             + sorted((root / "good").glob("*.png"))[:a.n // 3])
    imgs = [np.asarray(Image.open(p).convert("RGB")) for p in paths]

    pre_cpu = load("preprocess", {"device": "cpu"}, kind="CPU")
    pre_gpu = load("preprocess", {"device": "gpu"}, kind="GPU")
    post = load("postprocess", {"banks_dir": "", "max_cached_categories": "2"})
    eng = TRITON / "trt/engines"
    trt_bb = TRTBackbone({768: eng / "dinov3_vitl16_768_b25.plan", 576: eng / "dinov3_vitl16_576_b9.plan"})
    layers = [4, 6, 8, 10, 12, 14, 16, 18]

    def windows(pre, img, pinned=False):
        torch.cuda.synchronize(); t = time.time()
        r = pre.execute([Request(IMAGE=img)])[0]
        assert r.error is None, r.error
        w = [on_gpu(r.tensors[n], pinned) for n in ("WIN_FINE", "WIN_CTX")]
        torch.cuda.synchronize()
        return w, time.time() - t

    def finish(img, w):
        f = [trt_bb.extract(x, layers) for x in w]
        r = post.execute([Request(IMAGE=img, CATEGORY=np.array([a.category.encode()], object),
                                  REFINE=np.array([True]), FEAT_FINE=f[0], FEAT_CTX=f[1])])[0]
        assert r.error is None, r.error
        return f, r.tensors["ANOMALY_MAP"].as_numpy(), r.tensors["MASK"].as_numpy().astype(bool)

    for pre in (pre_cpu, pre_gpu):                               # warm-up
        windows(pre, imgs[0])
    rows = []
    for p, img in zip(paths, imgs):
        w_c, t_c = windows(pre_cpu, img, pinned=False)
        _, t_cp = windows(pre_cpu, img, pinned=True)
        w_g, t_g = windows(pre_gpu, img)
        win_diff = max(float((x - y).abs().max()) for x, y in zip(w_c, w_g))
        f_c, map_c, m_c = finish(img, w_c)
        f_g, map_g, m_g = finish(img, w_g)
        cos = min(float(torch.nn.functional.cosine_similarity(x, y, dim=-1).mean())
                  for x, y in zip(f_c, f_g))
        u = (m_c | m_g).sum()
        iou = (m_c & m_g).sum() / u if u else 1.0
        mdiff = float(np.abs(map_c - map_g).max() / np.abs(map_c).max())
        rows.append((t_c, t_cp, t_g, win_diff, cos, mdiff, iou, m_c.any() == m_g.any()))
        print(f"{p.parent.name}/{p.name}: cpu {t_c:.3f}s (pinned {t_cp:.3f}s) gpu {t_g:.3f}s | "
              f"window max|diff| {win_diff:.4f} | feature cos {cos:.5f} | map diff {mdiff:.4f} | "
              f"mask IoU {iou:.3f}")
    r = np.array(rows, dtype=float)
    print(f"\nmean preprocess incl. copy to GPU: CPU/PIL {r[:, 0].mean():.3f}s "
          f"(pinned {r[:, 1].mean():.3f}s) | GPU/DLPack {r[:, 2].mean():.3f}s "
          f"-> {r[:, 0].mean() / r[:, 2].mean():.1f}x")
    print(f"window max|diff| (normalised units) mean {r[:, 3].mean():.4f} | feature cosine min {r[:, 4].min():.5f} | "
          f"map rel. diff median {np.median(r[:, 5]):.4f} | mask IoU mean {r[:, 6].mean():.3f} | "
          f"same verdict {int(r[:, 7].sum())}/{len(rows)}")


if __name__ == "__main__":
    main()

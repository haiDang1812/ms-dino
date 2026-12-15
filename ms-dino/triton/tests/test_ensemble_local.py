"""Run the ensemble chain without a Triton server:
preprocess/model.py -> TensorRT engines -> postprocess/model.py,
then compare with the plain PyTorch pipeline on the same images.

    PYTHONPATH=/path/to/tensorrt python triton/tests/test_ensemble_local.py \
        --category vial --n 6
"""
import argparse
import importlib.util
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

# ---- stand-in for triton_python_backend_utils (CPU and GPU tensors) ----------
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
        self.outputs = {t.name: t.data if torch.is_tensor(t.data) else t.as_numpy()
                        for t in output_tensors}
        self.error = error


class Request:
    def __init__(self, **tensors):
        self.tensors = {k: Tensor(k, v) for k, v in tensors.items()}


pb.Tensor, pb.InferenceResponse, pb.TritonError = Tensor, InferenceResponse, Exception
pb.Logger = type("Logger", (), {"log_info": staticmethod(lambda m: print("[triton]", m))})
pb.get_input_tensor_by_name = lambda req, name: req.tensors.get(name)
sys.modules["triton_python_backend_utils"] = pb


def load(name):
    spec = importlib.util.spec_from_file_location(
        name, TRITON / "model_repository" / name / "1" / "model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    m = mod.TritonPythonModel()
    cfg = (TRITON / "model_repository" / name / "config.pbtxt").read_text()
    params = {}
    for line in cfg.splitlines():
        if line.strip().startswith("parameters:"):
            key = line.split('key: "')[1].split('"')[0]
            params[key] = {"string_value": line.split('string_value: "')[1].split('"')[0]}
    import json
    m.initialize({"model_config": json.dumps({"parameters": params}),
                  "model_instance_kind": "GPU", "model_instance_device_id": "0"})
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="vial")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--engines", default=str(TRITON / "trt/engines"))
    a = ap.parse_args()

    from trt_backbone import TRTBackbone
    from msdinosam.pipeline import CategoryModel, Pipeline

    root = Path("/workspace/data") / a.category / "test_public"
    paths = (sorted((root / "bad").glob("*.png"))[:a.n - a.n // 3]
             + sorted((root / "good").glob("*.png"))[:a.n // 3])
    imgs = [np.asarray(Image.open(p).convert("RGB")) for p in paths]

    # PyTorch reference first, then free the GPU for the ensemble.
    pipe = Pipeline(device="cuda:0", load_sam_model=True)
    model = CategoryModel.load(str(REPO / f"banks/{a.category}.pt"), "cuda:0")
    ref = [pipe.predict(Image.fromarray(img), model) for img in imgs]
    del pipe, model
    torch.cuda.empty_cache()

    pre, post = load("preprocess"), load("postprocess")
    eng = Path(a.engines)
    trt_bb = TRTBackbone({768: eng / "dinov3_vitl16_768_b25.plan",
                          576: eng / "dinov3_vitl16_576_b9.plan"})
    for res, (e, *_rest) in trt_bb._eng.items():
        print(f"engine {res}:  {e.device_memory_size / 2**30:.2f} GB "
              f"activation memory")
    layers = [4, 6, 8, 10, 12, 14, 16, 18]

    def ensemble(img):
        t = {}
        s = time.time()
        r = pre.execute([Request(IMAGE=img)])[0]
        assert r.error is None, r.error
        t["pre"] = time.time() - s
        s = time.time()
        f_fine = trt_bb.extract(torch.as_tensor(r.outputs["WIN_FINE"]), layers)
        f_ctx = trt_bb.extract(torch.as_tensor(r.outputs["WIN_CTX"]), layers)
        torch.cuda.synchronize()
        t["trt"] = time.time() - s
        s = time.time()
        r = post.execute([Request(IMAGE=img, CATEGORY=np.array([a.category.encode()], object),
                                  REFINE=np.array([True]), FEAT_FINE=f_fine, FEAT_CTX=f_ctx)])[0]
        assert r.error is None, r.error
        t["post"] = time.time() - s
        return r.outputs, t

    ensemble(imgs[0])                                    # warm-up
    times, ious, same, diffs = [], [], 0, []
    for p, img, (arr_pt, mask_pt) in zip(paths, imgs, ref):
        out, t = ensemble(img)
        times.append(t)
        out = {k: v.cpu().numpy() if torch.is_tensor(v) else v for k, v in out.items()}
        m = out["MASK"].astype(bool)
        assert out["ANOMALY_MAP"].shape == img.shape[:2] and m.shape == img.shape[:2]
        diffs.append(np.abs(out["ANOMALY_MAP"] - arr_pt).max() / np.abs(arr_pt).max())
        u = (m | mask_pt).sum()
        ious.append((m & mask_pt).sum() / u if u else 1.0)
        same += m.any() == mask_pt.any()
        print(f"{p.parent.name}/{p.name}: verdict {'NG' if m.any() else 'OK'} "
              f"(pytorch {'NG' if mask_pt.any() else 'OK'})  IoU {ious[-1]:.3f}  "
              f"pre {t['pre']:.2f}s trt {t['trt']:.2f}s post {t['post']:.2f}s")
    mean = {k: np.mean([t[k] for t in times]) for k in times[0]}
    print(f"\nsame verdict {same}/{len(paths)} | mask IoU mean {np.mean(ious):.3f} | "
          f"map rel. diff median {np.median(diffs):.4f}")
    print("mean per step: " + "  ".join(f"{k} {v:.2f}s" for k, v in mean.items())
          + f"  | total {sum(mean.values()):.2f}s")


if __name__ == "__main__":
    main()

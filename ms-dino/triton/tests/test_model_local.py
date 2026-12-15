"""Run model.py without a Triton server, through a minimal stand-in for
``triton_python_backend_utils``. Checks the input/output contract and the
error path; the numbers come from the same Pipeline the evaluation uses.

    python triton/tests/test_model_local.py <image> <category>
"""

import importlib.util
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE.parent / "model_repository" / "ms_dino_sam"

# ---- stand-in for triton_python_backend_utils --------------------------------
pb = types.ModuleType("triton_python_backend_utils")


class Tensor:
    def __init__(self, name, arr):
        self.name, self._arr = name, np.asarray(arr)

    def as_numpy(self):
        return self._arr


class TritonError(Exception):
    pass


class InferenceResponse:
    def __init__(self, output_tensors, error=None):
        self.outputs = {t.name: t.as_numpy() for t in output_tensors}
        self.error = error


class Request:
    def __init__(self, tensors):
        self.tensors = {t.name: t for t in tensors}


class Logger:
    @staticmethod
    def log_info(msg):
        print("[triton]", msg)


pb.Tensor, pb.TritonError, pb.InferenceResponse, pb.Logger = (
    Tensor, TritonError, InferenceResponse, Logger)
pb.get_input_tensor_by_name = lambda req, name: req.tensors.get(name)
sys.modules["triton_python_backend_utils"] = pb

# ---- load model.py exactly as Triton would -----------------------------------
spec = importlib.util.spec_from_file_location("model", MODEL_DIR / "1" / "model.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def config_as_json():
    """Enough of config.pbtxt for initialize(): the parameters block."""
    params, key = {}, None
    for line in (MODEL_DIR / "config.pbtxt").read_text().splitlines():
        line = line.split("#")[0].strip()
        if line.startswith("key:"):
            key = line.split('"')[1]
        elif line.startswith("value:") and key:
            params[key] = {"string_value": line.split('"')[1]}
            key = None
    return json.dumps({"name": "ms_dino_sam", "parameters": params})


def main(image_path, category):
    m = mod.TritonPythonModel()
    m.initialize({"model_config": config_as_json(), "model_instance_kind": "GPU",
                  "model_instance_device_id": "0", "model_repository": str(MODEL_DIR.parent),
                  "model_version": "1", "model_name": "ms_dino_sam"})

    img = np.asarray(Image.open(image_path).convert("RGB"))
    good = Request([Tensor("IMAGE", img),
                    Tensor("CATEGORY", np.array([category.encode()], dtype=object)),
                    Tensor("REFINE", np.array([True]))])
    no_refine = Request([Tensor("IMAGE", img),
                         Tensor("CATEGORY", np.array([category.encode()], dtype=object))])
    bad = Request([Tensor("IMAGE", img),
                   Tensor("CATEGORY", np.array([b"no_such_category"], dtype=object))])

    t0 = time.time()
    r_good, r_default, r_bad = m.execute([good, no_refine, bad])
    print(f"3 requests in {time.time() - t0:.1f}s")

    assert r_good.error is None, r_good.error
    amap, mask = r_good.outputs["ANOMALY_MAP"], r_good.outputs["MASK"]
    assert amap.shape == img.shape[:2] and amap.dtype == np.float32
    assert mask.shape == img.shape[:2] and mask.dtype == np.uint8
    assert set(np.unique(mask)) <= {0, 1}
    assert r_default.error is None and np.array_equal(r_default.outputs["MASK"], mask), \
        "REFINE omitted should behave as REFINE=True"
    assert r_bad.error is not None and "no memory bank" in str(r_bad.error)

    tau = float(r_good.outputs["THRESHOLD"][0])
    print(f"OK  map {amap.shape} max {amap.max():.3f}  tau {tau:.3f}  "
          f"mask {100 * mask.mean():.3f}%  model {r_good.outputs['INFER_MS'][0] / 1000:.2f}s")
    print(f"bad category -> {r_bad.error}")
    m.finalize()


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

"""MS-DINO-SAM as a Triton Python-backend model.

Follows python_backend/examples/add_sub: a ``TritonPythonModel`` class with
``initialize`` / ``execute`` / ``finalize``. All the real work is the existing
``msdinosam.pipeline.Pipeline``, so the server returns exactly the maps and
masks the evaluation scripts produce.
"""

import json
import os
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import triton_python_backend_utils as pb_utils

# <repo>/triton/model_repository/ms_dino_sam/1/model.py -> <repo>
REPO = Path(__file__).resolve().parents[4]


class TritonPythonModel:

    def initialize(self, args):
        self.model_config = json.loads(args["model_config"])
        params = {k: v["string_value"]
                  for k, v in self.model_config.get("parameters", {}).items()}

        repo = Path(os.environ.get("MSDS_REPO", REPO))
        if str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        self.banks_dir = Path(params.get("banks_dir") or repo / "banks")
        self.max_cached = int(params.get("max_cached_categories") or 2)

        import torch
        from msdinosam.pipeline import CategoryModel, Pipeline
        self.torch = torch
        self.CategoryModel = CategoryModel

        if args["model_instance_kind"] == "GPU":
            self.device = f"cuda:{args['model_instance_device_id']}"
        else:
            self.device = "cpu"

        t0 = time.time()
        self.pipe = Pipeline(device=self.device, load_sam_model=True)
        self.models = OrderedDict()
        pb_utils.Logger.log_info(
            f"ms_dino_sam ready on {self.device} in {time.time() - t0:.1f}s, "
            f"banks from {self.banks_dir}")

    def _category(self, name):
        """Memory bank of one category, kept in a small LRU on the GPU."""
        if name in self.models:
            self.models.move_to_end(name)
            return self.models[name]
        path = self.banks_dir / f"{name}.pt"
        if not path.exists():
            raise FileNotFoundError(f'no memory bank for "{name}" in {self.banks_dir}')
        self.models[name] = self.CategoryModel.load(str(path), self.device)
        while len(self.models) > self.max_cached:
            self.models.popitem(last=False)
            self.torch.cuda.empty_cache()
        return self.models[name]

    def execute(self, requests):
        from PIL import Image

        responses = []
        for request in requests:
            try:
                image = pb_utils.get_input_tensor_by_name(request, "IMAGE").as_numpy()
                category = pb_utils.get_input_tensor_by_name(
                    request, "CATEGORY").as_numpy().reshape(-1)[0]
                if isinstance(category, bytes):
                    category = category.decode()
                refine_t = pb_utils.get_input_tensor_by_name(request, "REFINE")
                refine = True if refine_t is None else bool(refine_t.as_numpy().reshape(-1)[0])

                if image.ndim != 3 or image.shape[2] != 3:
                    raise ValueError(f"IMAGE must be H x W x 3, got {image.shape}")

                t0 = time.time()
                model = self._category(str(category))
                arr, mask = self.pipe.predict(Image.fromarray(image), model,
                                              close=True, refine=refine, fill=True)
                infer_ms = (time.time() - t0) * 1000.0

                outputs = [
                    pb_utils.Tensor("ANOMALY_MAP", arr.astype(np.float32)),
                    pb_utils.Tensor("MASK", mask.astype(np.uint8)),
                    pb_utils.Tensor("THRESHOLD",
                                    np.array([model.threshold], dtype=np.float32)),
                    pb_utils.Tensor("INFER_MS", np.array([infer_ms], dtype=np.float32)),
                ]
                responses.append(pb_utils.InferenceResponse(output_tensors=outputs))
            except Exception as exc:  # one bad request must not kill the others
                responses.append(pb_utils.InferenceResponse(
                    output_tensors=[],
                    error=pb_utils.TritonError(f"{type(exc).__name__}: {exc}")))
        return responses

    def finalize(self):
        self.models.clear()
        self.pipe = None
        pb_utils.Logger.log_info("ms_dino_sam unloaded")

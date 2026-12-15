"""Ensemble step 3: encoder features -> continuous anomaly map -> binary mask.

Everything after the encoder in ``msdinosam.pipeline.Pipeline.predict``,
written against the same library functions so the numbers match Chapter 4.
"""
import json
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import triton_python_backend_utils as pb_utils

REPO = Path(__file__).resolve().parents[4]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


class TritonPythonModel:

    def initialize(self, args):
        import torch
        from scipy.ndimage import binary_fill_holes
        from msdinosam import config
        from msdinosam.fusion import anomaly_map
        from msdinosam.pipeline import CategoryModel
        from msdinosam.postproc import gaussian_blur_module, morphological_closing
        from msdinosam.refine import load_sam, sam_refine
        from msdinosam.scoring import nn_distance
        from msdinosam.windowing import n_windows_per_side

        cfg = json.loads(args["model_config"])
        params = {k: v["string_value"] for k, v in cfg.get("parameters", {}).items()}
        banks_dir = Path(params.get("banks_dir") or "banks")
        self.banks_dir = banks_dir if banks_dir.is_absolute() else REPO / banks_dir
        self.max_cached = int(params.get("max_cached_categories") or 2)

        self.torch, self.config = torch, config
        self.CategoryModel, self.anomaly_map = CategoryModel, anomaly_map
        self.morphological_closing, self.sam_refine = morphological_closing, sam_refine
        self.binary_fill_holes, self.nn_distance = binary_fill_holes, nn_distance
        self.n_windows_per_side = n_windows_per_side

        self.device = (f"cuda:{args['model_instance_device_id']}"
                       if args["model_instance_kind"] == "GPU" else "cpu")
        self.blur = gaussian_blur_module(device=self.device)
        self.sam, self.sam_processor = load_sam(None, self.device)
        self.models = OrderedDict()
        pb_utils.Logger.log_info(f"postprocess ready on {self.device}")

    # ------------------------------------------------------------ helpers
    def _category(self, name):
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

    def _feature(self, request, name):
        t = pb_utils.get_input_tensor_by_name(request, name)
        if t.is_cpu():
            return self.torch.from_numpy(t.as_numpy()).to(self.device)
        return self.torch.from_dlpack(t.to_dlpack())

    def _score_grid(self, feats, tiles, grid, bank):
        """Same accumulation as msdinosam.scoring.score_grid, from given features."""
        n = self.n_windows_per_side(tiles)
        step = grid // self.config.OVERLAP
        side = tiles * grid
        acc = np.zeros((side, side), np.float64)
        cnt = np.zeros((side, side), np.float64)
        for k in range(n * n):
            d = self.nn_distance(feats[k, :grid * grid].reshape(grid, grid, -1), bank, self.device)
            i, j = k // n, k % n
            acc[i * step:i * step + grid, j * step:j * step + grid] += d
            cnt[i * step:i * step + grid, j * step:j * step + grid] += 1
        return (acc / cnt).astype(np.float32)

    # ------------------------------------------------------------ execute
    def execute(self, requests):
        from PIL import Image
        torch = self.torch
        responses = []
        for request in requests:
            try:
                t0 = time.time()
                image = pb_utils.get_input_tensor_by_name(request, "IMAGE").as_numpy()
                category = pb_utils.get_input_tensor_by_name(request, "CATEGORY").as_numpy().reshape(-1)[0]
                category = category.decode() if isinstance(category, bytes) else str(category)
                refine = bool(pb_utils.get_input_tensor_by_name(request, "REFINE").as_numpy().reshape(-1)[0])
                model = self._category(category)
                if [tuple(s) for s in model.scales] != [(3, 48), (2, 36)]:
                    raise ValueError(f"bank scales {model.scales} do not match the ensemble windows")
                pil = Image.fromarray(image)

                with torch.no_grad():
                    feats = [self._feature(request, "FEAT_FINE").float(),
                             self._feature(request, "FEAT_CTX").float()]
                    grids = [self._score_grid(f, t, g, model.banks[i])
                             for i, (f, (t, g)) in enumerate(zip(feats, model.scales))]
                    del feats
                    amap, radius = self.anomaly_map(grids, model.stats, pil, self.blur,
                                                    self.device, model.scales)
                    arr = amap.float().cpu().numpy()
                    del amap
                    mask = arr > model.threshold
                    mask = self.morphological_closing(torch.from_numpy(mask).to(self.device),
                                                      2 * radius + 1).cpu().numpy()
                    mask = np.asarray(mask, bool)
                    if refine:
                        mask = self.sam_refine(self.sam, self.sam_processor, pil, mask, self.device)
                    mask = self.binary_fill_holes(mask)

                outputs = [
                    pb_utils.Tensor("ANOMALY_MAP", arr.astype(np.float32)),
                    pb_utils.Tensor("MASK", np.asarray(mask, np.uint8)),
                    pb_utils.Tensor("THRESHOLD", np.array([model.threshold], np.float32)),
                    pb_utils.Tensor("INFER_MS", np.array([(time.time() - t0) * 1000], np.float32)),
                ]
                responses.append(pb_utils.InferenceResponse(output_tensors=outputs))
            except Exception as exc:
                responses.append(pb_utils.InferenceResponse(
                    output_tensors=[], error=pb_utils.TritonError(f"{type(exc).__name__}: {exc}")))
        return responses

    def finalize(self):
        self.models.clear()

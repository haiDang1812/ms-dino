"""Ensemble step 1: cut the image into the overlapping windows of both scales.

Two implementations, chosen by the ``device`` parameter in config.pbtxt:

``cpu``  PIL crop + resize + normalise, exactly the evaluation code
         (``window_crops`` + ``to_tensor``). The windows (≈ 200 MB FP32) are
         returned in host memory and Triton copies them to the GPU.
``gpu``  only the raw image (≈ 8 MB) goes to the GPU; crop, antialiased
         bilinear resize and normalisation run there, and the windows are
         handed to TensorRT through DLPack without leaving GPU memory.
"""
import json
import sys
from pathlib import Path

import numpy as np
import triton_python_backend_utils as pb_utils

REPO = Path(__file__).resolve().parents[4]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


class TritonPythonModel:

    def initialize(self, args):
        import torch
        from msdinosam import config
        from msdinosam.backbone import to_tensor
        from msdinosam.windowing import n_windows_per_side, window_crops
        cfg = json.loads(args["model_config"])
        params = {k: v["string_value"] for k, v in cfg.get("parameters", {}).items()}
        self.mode = params.get("device", "cpu").lower()
        self.torch, self.config = torch, config
        self.to_tensor, self.window_crops = to_tensor, window_crops
        self.n_windows_per_side = n_windows_per_side
        self.scales = [tuple(s) for s in config.SCALES]      # (tiles, patch grid)
        self.names = ["WIN_FINE", "WIN_CTX"]
        if self.mode == "gpu":
            dev_id = args.get("model_instance_device_id", "0")
            self.device = f"cuda:{dev_id}" if args["model_instance_kind"] == "GPU" else "cuda:0"
            self.mean = torch.tensor(config.IMAGENET_MEAN, device=self.device).view(1, 3, 1, 1)
            self.std = torch.tensor(config.IMAGENET_STD, device=self.device).view(1, 3, 1, 1)
        else:
            torch.set_num_threads(4)

    # ---------------------------------------------------------------- cpu
    def _windows_cpu(self, image):
        from PIL import Image
        pil = Image.fromarray(image)
        outs = []
        for name, (tiles, grid) in zip(self.names, self.scales):
            x = self.torch.stack([self.to_tensor(c, 16 * grid)
                                  for c in self.window_crops(pil, tiles)])
            outs.append(pb_utils.Tensor(name, np.ascontiguousarray(x.numpy())))
        return outs

    # ---------------------------------------------------------------- gpu
    def _windows_gpu(self, image):
        torch, F = self.torch, self.torch.nn.functional
        img = torch.from_numpy(image).to(self.device, non_blocking=True)
        img = img.permute(2, 0, 1).unsqueeze(0).float()             # 1 x 3 x H x W, 0..255
        h, w = image.shape[:2]
        ov = self.config.OVERLAP
        outs = []
        for name, (tiles, grid) in zip(self.names, self.scales):
            res, n = 16 * grid, self.n_windows_per_side(tiles)
            crops = []
            for i in range(n):                                       # same boxes as window_crops
                for j in range(n):
                    x0, y0 = round(j * w / (tiles * ov)), round(i * h / (tiles * ov))
                    x1, y1 = min(w, x0 + round(w / tiles)), min(h, y0 + round(h / tiles))
                    crop = img[:, :, y0:y1, x0:x1]
                    crops.append(F.interpolate(crop, size=(res, res), mode="bilinear",
                                               antialias=True, align_corners=False))
            x = torch.cat(crops, 0).round_().clamp_(0, 255) / 255.0  # PIL returns uint8
            x = ((x - self.mean) / self.std).contiguous()
            outs.append(pb_utils.Tensor.from_dlpack(name, torch.utils.dlpack.to_dlpack(x)))
        return outs

    def execute(self, requests):
        responses = []
        for request in requests:
            try:
                image = pb_utils.get_input_tensor_by_name(request, "IMAGE").as_numpy()
                if image.ndim != 3 or image.shape[2] != 3:
                    raise ValueError(f"IMAGE must be H x W x 3, got {image.shape}")
                outs = self._windows_gpu(image) if self.mode == "gpu" else self._windows_cpu(image)
                responses.append(pb_utils.InferenceResponse(output_tensors=outs))
            except Exception as exc:
                responses.append(pb_utils.InferenceResponse(
                    output_tensors=[], error=pb_utils.TritonError(f"{type(exc).__name__}: {exc}")))
        return responses

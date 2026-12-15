"""Drop-in replacement for ``msdinosam.backbone.Backbone`` running TensorRT engines.

``extract(imgs, layers)`` returns the same [B, N_patches, C] float tensor as
the PyTorch backbone; the layer average is baked into the engine, so
``layers`` is only checked, not used. One engine per window size.
"""
from pathlib import Path

import tensorrt as trt
import torch

BAKED_LAYERS = [4, 6, 8, 10, 12, 14, 16, 18]


class TRTBackbone:
    def __init__(self, engines, device="cuda:0", patch=16, n_reg=4, n_layers=24,
                 name="v3_large_trt", baked_layers=None):
        """``engines``: {resolution: path to .plan}."""
        self.device, self.patch, self.n_reg, self.n_layers, self.name = (
            device, patch, n_reg, n_layers, name)
        self.model = None
        self.baked_layers = list(baked_layers or BAKED_LAYERS)
        self._logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(self._logger)
        self._eng = {}
        for res, path in engines.items():
            engine = runtime.deserialize_cuda_engine(Path(path).read_bytes())
            ctx = engine.create_execution_context()
            inp, out = engine.get_tensor_name(0), engine.get_tensor_name(1)
            max_b = engine.get_tensor_profile_shape(inp, 0)[2][0]
            self._eng[int(res)] = (engine, ctx, inp, out, max_b)

    @torch.no_grad()
    def extract(self, imgs, layers):
        if list(layers) != self.baked_layers:
            raise ValueError(f"engine averages layers {self.baked_layers}, asked for {list(layers)}")
        res = imgs.shape[-1]
        if res not in self._eng:
            raise ValueError(f"no TensorRT engine for {res}x{res}; have {sorted(self._eng)}")
        engine, ctx, inp, out, max_b = self._eng[res]
        x = imgs.to(self.device, torch.float32).contiguous()
        stream = torch.cuda.current_stream(self.device)
        parts = []
        for s in range(0, x.shape[0], max_b):
            xb = x[s:s + max_b].contiguous()
            ctx.set_input_shape(inp, tuple(xb.shape))
            y = torch.empty(tuple(ctx.get_tensor_shape(out)), dtype=torch.float32,
                            device=self.device)
            ctx.set_tensor_address(inp, xb.data_ptr())
            ctx.set_tensor_address(out, y.data_ptr())
            if not ctx.execute_async_v3(stream.cuda_stream):
                raise RuntimeError("TensorRT execution failed")
            parts.append(y)
        return torch.cat(parts, 0)

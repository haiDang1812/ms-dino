"""Build a TensorRT FP16 engine from an exported DINOv3 ONNX file.

    python triton/trt/build_engine.py triton/trt/onnx/dinov3_vitl16_768.onnx
           --out triton/trt/engines/dinov3_vitl16_768.plan --max-batch 8

An engine only runs on the TensorRT version and GPU model it was built with,
so build it on the machine that will serve it (Triton 24.10 = TensorRT 10.5).
"""
import argparse
import time
from pathlib import Path

import tensorrt as trt


# Layers allowed to run in FP16. Everything else (LayerNorm, residual adds,
# LayerScale, softmax, GELU) is pinned to FP32, mirroring torch.autocast: the
# ViT-L residual stream exceeds the FP16 range and a pure FP16 engine
# returns NaN.
FP16_LAYERS = {trt.LayerType.MATRIX_MULTIPLY, trt.LayerType.CONVOLUTION}


def pin_fp32(network):
    n16 = 0
    for i in range(network.num_layers):
        layer = network.get_layer(i)
        if layer.type in FP16_LAYERS:
            n16 += 1
            continue
        out_types = [layer.get_output(k).dtype for k in range(layer.num_outputs)]
        if all(t == trt.float32 for t in out_types):
            layer.precision = trt.float32
            for k in range(layer.num_outputs):
                layer.set_output_type(k, trt.float32)
    return n16


def build(onnx_path, out, min_b, opt_b, max_b, fp16=True, workspace_gb=6):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_path)):
        for i in range(parser.num_errors):
            print(parser.get_error(i))
        raise SystemExit("ONNX parse failed")

    inp = network.get_input(0)
    _, c, h, w = inp.shape
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)
    if fp16:
        cfg.set_flag(trt.BuilderFlag.FP16)
        cfg.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
        print(f"{pin_fp32(network)} matmul/conv layers in FP16, the rest pinned to FP32")
    prof = builder.create_optimization_profile()
    prof.set_shape(inp.name, (min_b, c, h, w), (opt_b, c, h, w), (max_b, c, h, w))
    cfg.add_optimization_profile(prof)

    t0 = time.time()
    plan = builder.build_serialized_network(network, cfg)
    if plan is None:
        raise SystemExit("engine build failed")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_bytes(bytes(plan))
    print(f"{out}: {plan.nbytes / 2**20:.0f} MB, input {inp.name} "
          f"[{min_b}..{max_b}]x{c}x{h}x{w}, built in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-batch", type=int, default=1)
    ap.add_argument("--opt-batch", type=int, default=8)
    ap.add_argument("--max-batch", type=int, default=8)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--workspace-gb", type=int, default=6)
    a = ap.parse_args()
    build(a.onnx, a.out, a.min_batch, a.opt_batch, a.max_batch,
          fp16=not a.fp32, workspace_gb=a.workspace_gb)

"""Export a DINOv3 encoder (ViT-L/16 by default, --model v3_base for ViT-B/16) to ONNX,
one file per window size.

The exported graph already does what ``Backbone.extract`` does after the
forward pass: drop CLS + register tokens and average the 8 intermediate
layers, so its single output is the [B, N_patches, 1024] descriptor tensor the
memory banks were built from.

    python triton/trt/export_onnx.py --res 768 576 --out triton/trt/onnx
    python triton/trt/export_onnx.py --model v3_base --out triton/trt/onnx   # dinov3_vitb16_*.onnx
"""
import argparse
import os
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from msdinosam import config                                  # noqa: E402
from msdinosam.backbone import load_backbone, resolve_layers   # noqa: E402


class PatchFeatures(torch.nn.Module):
    def __init__(self, backbone, layers):
        super().__init__()
        self.model = backbone.model
        self.layers = list(layers)
        self.skip = 1 + backbone.n_reg

    def forward(self, pixel_values):
        hidden = self.model(pixel_values=pixel_values, output_hidden_states=True).hidden_states
        feats = [hidden[l][:, self.skip:, :] for l in self.layers]
        return torch.stack(feats, dim=1).mean(dim=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, nargs="+", default=[768, 576])
    ap.add_argument("--out", default=str(REPO / "triton/trt/onnx"))
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--model", default=config.DEFAULT_MODEL, help="v3_large or v3_base")
    a = ap.parse_args()

    bb = load_backbone(a.model, "cuda:0")
    tag = {"v3_large": "vitl16", "v3_base": "vitb16"}[a.model]
    layers = resolve_layers(bb)
    net = PatchFeatures(bb, layers).eval().float()
    print("layers", layers, "| skip tokens", net.skip)
    os.makedirs(a.out, exist_ok=True)

    for res in a.res:
        x = torch.randn(2, 3, res, res, device="cuda:0")
        path = Path(a.out) / f"dinov3_{tag}_{res}.onnx"
        with torch.no_grad():
            torch.onnx.export(
                net, (x,), str(path),
                input_names=["pixel_values"], output_names=["features"],
                dynamic_axes={"pixel_values": {0: "batch"}, "features": {0: "batch"}},
                opset_version=a.opset, do_constant_folding=True)
        size = sum(f.stat().st_size for f in Path(a.out).glob(f"dinov3_{tag}_{res}.onnx*"))
        print(f"{path}  ({size / 2**30:.2f} GB)")


if __name__ == "__main__":
    main()

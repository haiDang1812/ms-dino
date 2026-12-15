"""Send one image to the ms_dino_sam model on a Triton server.

Same idea as python_backend/examples/add_sub/client.py.

    python triton/client.py --image path/to/img.png --category fabric
    python triton/client.py --image img.png --category fabric --model ms_dino_sam   # PyTorch model
    python triton/client.py --image img.png --category fabric --url host:8001 --no-refine
    python triton/client.py --image img.png --category fabric --protocol http   # HTTP on :8000

Writes <out>/<name>_map.png (heatmap) and <out>/<name>_mask.png next to it.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import tritonclient.grpc as grpcclient
import tritonclient.http as httpclient
from PIL import Image
from tritonclient.utils import np_to_triton_dtype

MODEL = "ms_dino_sam_ensemble"   # preprocess -> TensorRT -> postprocess


def infer(client, image, category, refine=True, model=MODEL, lib=httpclient):
    kw = {"binary_data": True} if lib is httpclient else {}
    cat = np.array([category.encode()], dtype=np.object_)
    ref = np.array([refine], dtype=bool)
    inputs = [
        lib.InferInput("IMAGE", image.shape, np_to_triton_dtype(image.dtype)),
        lib.InferInput("CATEGORY", cat.shape, "BYTES"),
        lib.InferInput("REFINE", ref.shape, "BOOL"),
    ]
    inputs[0].set_data_from_numpy(image, **kw)
    inputs[1].set_data_from_numpy(cat)
    inputs[2].set_data_from_numpy(ref)
    outputs = [lib.InferRequestedOutput(n, **kw)
               for n in ("ANOMALY_MAP", "MASK", "THRESHOLD", "INFER_MS")]
    res = client.infer(model, inputs, outputs=outputs)
    return (res.as_numpy("ANOMALY_MAP"), res.as_numpy("MASK").astype(bool),
            float(res.as_numpy("THRESHOLD")[0]), float(res.as_numpy("INFER_MS")[0]))


def heatmap(arr, tau):
    """Same fixed scale as the web app: transparent below 0.8 tau, hottest at 1.3 tau."""
    t = np.clip((arr - 0.8 * tau) / (0.5 * tau), 0, 1)
    rgb = np.stack([t, t ** 2, 0.2 * (1 - t)], -1)
    return Image.fromarray((rgb * 255).astype(np.uint8))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--category", required=True)
    ap.add_argument("--url", default=None, help="default localhost:8001 (gRPC) / localhost:8000 (HTTP)")
    ap.add_argument("--protocol", choices=["grpc", "http"], default="grpc")
    ap.add_argument("--no-refine", action="store_true")
    ap.add_argument("--out", default="triton_out")
    ap.add_argument("--model", default=MODEL,
                    help="ms_dino_sam_ensemble (TensorRT) or ms_dino_sam (PyTorch)")
    a = ap.parse_args()

    image = np.asarray(Image.open(a.image).convert("RGB"))
    if a.protocol == "grpc":
        lib = grpcclient
        url = a.url or "localhost:8001"
        client = lib.InferenceServerClient(url, channel_args=[
            ("grpc.max_send_message_length", -1), ("grpc.max_receive_message_length", -1)])
    else:
        lib = httpclient
        url = a.url or "localhost:8000"
        client = lib.InferenceServerClient(url, network_timeout=600, connection_timeout=600)
    with client:
        if not client.is_model_ready(a.model):
            raise SystemExit(f"model {a.model} is not ready on {url}")
        t0 = time.time()
        arr, mask, tau, infer_ms = infer(client, image, a.category, not a.no_refine, a.model, lib)
        total = time.time() - t0

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(a.image).stem
    heatmap(arr, tau).save(out / f"{stem}_map.png")
    Image.fromarray(mask.astype(np.uint8) * 255).save(out / f"{stem}_mask.png")

    verdict = "NG" if mask.any() else "OK"
    print(f"{verdict}  max score {arr.max():.3f}  tau {tau:.3f}  "
          f"defect area {100 * mask.mean():.3f}%")
    step = "postprocess step" if a.model.endswith("ensemble") else "model"
    print(f"{a.model}: {step} {infer_ms / 1000:.2f}s  round trip {total:.2f}s  -> {out}/")


if __name__ == "__main__":
    main()

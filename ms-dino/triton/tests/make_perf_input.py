"""Write the --input-data JSON that perf_analyzer needs for ms_dino_sam(_ensemble).

    python3 triton/tests/make_perf_input.py --image <img.png> --category vial --out perf_input.json
"""
import argparse
import base64
import json

import numpy as np
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--image", required=True)
ap.add_argument("--category", required=True)
ap.add_argument("--out", default="perf_input.json")
ap.add_argument("--no-refine", action="store_true")
a = ap.parse_args()

img = np.ascontiguousarray(np.asarray(Image.open(a.image).convert("RGB"), dtype=np.uint8))
data = {"data": [{
    "IMAGE": {"content": {"b64": base64.b64encode(img.tobytes()).decode()}, "shape": list(img.shape)},
    "CATEGORY": [a.category],
    "REFINE": [not a.no_refine],
}]}
json.dump(data, open(a.out, "w"))
print(f"{a.out}: IMAGE {img.shape}, CATEGORY {a.category}, REFINE {not a.no_refine}")

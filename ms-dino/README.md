# MS-DINO-SAM

Code for **MS-DINO-SAM: Multi-Scale DINO Features with SAM Refinement for
Unsupervised Anomaly Detection** (`../2026455058.pdf`).

Training-free: frozen DINOv3 patch features from overlapping windows at two
scales, one coreset memory bank per scale, max-z fusion, guided filtering, and
prompt-based mask refinement — one configuration for all eight categories, no
per-category exception.

**73.94 AUPRO₀.₀₅ / 49.90 SegF1** on the server-scored `test_private` split.
The best baseline published with the dataset reaches 62.8 AUPRO₀.₀₅
(INP-Former) and 25.7 SegF1 (MSFlow) — no single one holds both, and the paper
makes the point that the two metrics rank the baselines differently:
PatchCore is second on AUPRO and last on SegF1.

👉 **Which script produced which table: [`docs/REPRO.md`](docs/REPRO.md).**

---

## Method

```
image (e.g. 2232×1024)
  │
  ├─ fine:     3 tiles/side, grid 48 → 25 windows @ 768²  ┐
  └─ context:  2 tiles/side, grid 36 →  9 windows @ 576²  ┘  stride = half a crop
                    │
            DINOv3 ViT-L/16 frozen, mean of 8 layers [4,6,8,10,12,14,16,18]
            CLS + register tokens dropped → one 1024-d descriptor per 16×16 patch
                    │
            one memory bank per scale
            200 train images → 200k candidates → greedy k-center → 50k entries
                    │
            1-NN distance → average overlapping windows → one score grid per scale
                    │
            standardise with (μ, σ) from 16 held-out normals → element-wise MAX
                    │
            upsample to native → smooth → guided filter (guide = grayscale image)
                    │
                    ├──────────────► AUPRO₀.₀₅   (continuous map)
                    │
            threshold τ = 1.15 · P₉₅(held-out normals)
                    │
            connected components → box prompts → SAM → highest-confidence mask
                    │
                    └──────────────► SegF1       (binary mask)
```

Two departures from PatchCore, both stated in the paper: **one bank per scale**
rather than one over concatenated multi-layer features, and **no 3×3
neighbourhood average pooling** — that would spread a defect smaller than one
grid cell across nine cells, which is the regime this work is about.

### The second contribution

Run the *same* pipeline at 88× less encoder compute (one 448² window, 784 tokens
instead of 69,264) and the windowing is worth **24.9 AUPRO points** on MVTec
AD 2, a few points on VisA, and is **negative** on MVTec AD, where the cheap
configuration wins outright. Compute alone does not explain the gain: windowing
buys *spatial resolution*, and resolution pays only while the defects are small
enough for a whole-image resize to destroy them.

---

## Layout

```
msdinosam/      the pipeline as a library
experiments/    one entry point per paper table
diagnostics/    analysis that backs a claim but is not a table
tools/          figure rendering and submission logistics
scripts/        shell runners — fit.sh / infer.sh / run.sh, plus the tables
data/           dataset download script (not part of the method)
configs/        the frozen configuration, as a readable record
tests/          geometry, metric definitions, frozen constants
docs/           REPRO.md, RESULTS.md, and the original run logs
other_approach/ pointer to the pre-paper research arc (no paper content)
```

### `msdinosam/` — the library

| Module | Contents |
|---|---|
| `config.py` | every frozen constant, with the paper section each backs |
| `backbone.py` | DINOv3 loading, layer-band averaging, normalisation |
| `windowing.py` | crop geometry, `(overlap·(t−1)+1)²`, token budget |
| `bank.py` | subsampling, greedy k-center coreset, bank construction |
| `scoring.py` | 1-NN distance, overlap averaging |
| `fusion.py` | max-z fusion, upsampling to native resolution |
| `postproc.py` | Gaussian, guided filter, closing, threshold calibration |
| `refine.py` | component → box prompt, SAM refinement |
| `metrics.py` | AUPRO (both normalisations), pooled SegF1, threshold sweep |
| `data.py` | the two dataset layouts, train/held-out split |
| `pipeline.py` | `Pipeline` and `CategoryModel` — what the scripts drive |

```python
from PIL import Image
from msdinosam import Pipeline

pipe = Pipeline(device='cuda:0')
model = pipe.fit_category('/data/mvtec_ad_2/can')     # normals only
amap, mask = pipe.predict(Image.open(test_path), model)
```

### Running it — three stages

```bash
# 1. build the memory banks and calibrate the threshold (train/good only)
python -m msdinosam fit   --data /data/mvtec_ad_2 --banks ./banks

# 2. score test images using those banks
python -m msdinosam infer --data /data/mvtec_ad_2 --banks ./banks --out ./out     --splits test_private test_private_mixed

# 3. both, with the encoder loaded once
python -m msdinosam run   --data /data/mvtec_ad_2 --banks ./banks --out ./out
```

`scripts/fit.sh`, `scripts/infer.sh` and `scripts/run.sh` wrap these.

`fit` writes `banks/<category>.pt` (banks, fusion statistics, threshold) and a
readable `banks/<category>.json` of the same provenance. It never loads SAM.
`infer` never reads `train/good`.

**A bank carries the settings that produced it, and `infer` refuses one that
does not match.** Fitting at the production scales and then inferring with
`--scales 1:28` would score 69k-token memory against 784-token queries and
still print a plausible number; the check turns that into an error naming the
field that differs. Everything affecting the bank *or* the threshold is covered
— backbone, layers, scales, overlap, bank and candidate size, `max_train`,
`n_val`, seed, fp16, and the post-processing constants that calibration runs
through. `--force` overrides it and says loudly that the run is not comparable
to the paper.

`run` reuses a matching bank if one exists, so an interrupted run resumes
instead of rebuilding. `--refit 1` forces a rebuild.

This entry point runs **one** configuration. Reproducing a paper table is a
different job — the scripts in `experiments/` sweep arms and print tables.

### `experiments/` — one per table

| Script | Produces |
|---|---|
| `submit_private.py` | Table III — files for the server |
| `main_eval.py` | Tables IV, V, and the SegF1 block of VII |
| `condition_aupro.py` | Table VII — AUPRO by capture condition |
| `sensitivity.py` | Table VI — bank size / n_train / tiling |
| `backbone_swap.py` | Table VIII — backbone, windowing held fixed |
| `transfer.py` | Tables IX and X, plus seed variance |

---

## Setup

```bash
uv venv --python 3.10
uv pip install "torch==2.5.1" "torchvision==0.20.1" \
    --index-url https://download.pytorch.org/whl/cu121
uv pip install -e .
```

Weights download automatically: `facebook/dinov3-vitl16-pretrain-lvd1689m`
(gated — needs `hf auth login` and approval) and `facebook/sam-vit-base`.

```bash
DATA_AD2=/data/mvtec_ad_2 bash scripts/run.sh        # fit + infer, one config
DATA_AD2=/data/mvtec_ad_2 bash scripts/run_all.sh    # every table but III
bash scripts/table03_submission.sh                   # Table III
pytest                                               # no GPU or dataset needed
```

---

## Three things to know before quoting a number

1. **The original repository has three versions of AUPRO.** The old formula
   divided by max observed FPR instead of the integration limit, inflating by
   +0.024 to +0.058. Everything printed before 2026-09-05 carries that error.
   The fix wrote to a separate file and never overwrote `log.txt`.
2. **Resolution differs by table** — 512 px for AD 2, 256 px for VisA, MVTec AD
   and Table VII. Local AUPRO uses downsampled ground truth and is biased
   relative to the server; the two are never compared.
3. **Differences under ~4 AUPRO points are noise** — three coreset seeds span
   up to 4.2 points.

Details in [`docs/REPRO.md`](docs/REPRO.md).

---

## Status

Refactored from the original flat scripts. The refactor is **behaviour-preserving
by inspection, not by execution** — no table has been re-run and no number here
has been reproduced by this code. What was and was not verified, and the
deliberate behavioural changes, are listed at the end of `docs/REPRO.md`.

The 109 unit tests pass, plus a 12-check CLI smoke test
(`python tests/smoke_cli.py`) that drives `fit`, `infer` and `run` against a
stub encoder. Together they cover geometry, metric definitions, the frozen
constants, the bank provenance guard, argument wiring and output paths —
everything that runs without a GPU, weights or the dataset. None of them
reproduces a table.

Two caveats worth surfacing from `docs/RESULTS.md`, which the paper does not
state:

- The guided filter **costs 2.1 AUPRO** to buy +1.0 SegF1, and removing it wins
  on 6 of 8 categories. The paper reports only the SegF1 side.
- Morphological closing is slightly negative on average (46.53 without against
  46.40 with) and is retained only because the difference sits below the seed
  noise floor. The paper does say this, in the limitations.

HF_TOKEN with approved gate for dinov3 in env is required

# Build bank
python -m msdinosam fit   --data $DATA --banks ./banks

# Inference
python -m msdinosam infer --data $DATA --banks ./banks --out ./out

# Build bank + inference
python -m msdinosam run   --data $DATA --banks ./banks --out ./out
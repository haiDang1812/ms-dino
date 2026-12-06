# REPRO — which script produced which table

Paper: **MS-DINO-SAM: Multi-Scale DINO Features with SAM Refinement for
Unsupervised Anomaly Detection** (`../../2026455058.pdf`, 6 pages).

Every row below was traced by matching a number printed in the PDF against an
archived log under `logs/`. No row was inferred from a filename.

---

## Tables

| Paper | Script | Archived log |
|---|---|---|
| **Table I** — defect area per category (0.0075%–2.83%) | `diagnostics/defect_area_stats.py` | — (CPU, rerunnable from the dataset alone) |
| **Table II** — the two windowing configurations | *no script* — `msdinosam/config.py:SCALES` | — |
| **Table III** — private + private_mixed, server-scored | `experiments/submit_private.py` | `logs/submission/log.txt` |
| **Table IV** — full metric suite, 8 categories | `experiments/main_eval.py` | `logs/paper_eval_v2/log.txt` |
| **Table V** — component ablation, 7 arms | `experiments/main_eval.py` | `logs/paper_eval_v2/log.txt` |
| **Table VI** — bank size / n_train / tiling | `experiments/sensitivity.py` | `logs/abl2/log.txt` |
| **Table VII** — AUPRO0.05 by capture condition | `experiments/condition_aupro.py` | `logs/paper_eval_v2/aupro_by_cond.txt` |
| **Table VII** — SegF1 block, same partition | `experiments/main_eval.py` | `logs/paper_eval_v2/log.txt` |
| **Table VIII** — backbone swap | `experiments/backbone_swap.py` | `logs/diag55_fixed/log.txt` |
| **Table IX** — 69k vs 784 tokens on AD 2 | `experiments/transfer.py --scales 1:28 --overlap 1` | `logs/ad2_budget/log.txt` |
| **Table X** — transfer to VisA + MVTec AD | `experiments/transfer.py` | `logs/transfer_visa*/`, `logs/transfer_mvtec*/` |
| **Fig. 1** — pipeline overview | `tools/figure_pipeline.py` | — |
| **§IV-A** — AUPRO normalisation error | `diagnostics/aupro_normalisation.py` | prints to stdout |
| **§VI** — seed variance (range 4.2 points) | `experiments/transfer.py --seed {0,1,2}` | `logs/seedvar_s{0,1,2}/log.txt` |

### Table III is not computed here

`test_private` and `test_private_mixed` have no public ground truth.
`submit_private.py` only writes the TIFF maps and PNG masks; the numbers come
back from benchmark.mvtec.com after upload.

### Correction to an earlier version of this file

Table III was previously attributed to `infer_submit_mvtec_ad2.py`. **That is
wrong.** That file reproduces `train_softpro.py` — the few-shot SoftPRO
direction (`shots=10`, `head_w=0.6`, `tiles 2`, `grid_tile 28`) — and is not
part of this paper. The paper's submission script is `infer_lsb.py` in the
original repository, now `experiments/submit_private.py`. The evidence is the
log header, which matches line for line:

```
device=cuda:0 backbone=v3_large patch=16 layers=[4, 6, 8, 10, 12, 14, 16, 18]
sam=facebook/sam-vit-base scales=[(3, 48), (2, 36)] overlap=2 bank=50000
rule=p95x1.15 min_area=400 max_prompts=8 max_area_frac=0.35
splits=['test_private', 'test_private_mixed'] out=./submission
```

---

## Running the pipeline itself

Separate from reproducing a table. Three stages, one configuration:

```bash
python -m msdinosam fit   --data <AD2> --banks ./banks
python -m msdinosam infer --data <AD2> --banks ./banks --out ./out     --splits test_private test_private_mixed
python -m msdinosam run   --data <AD2> --banks ./banks --out ./out
```

`fit` reads `train/good` only and does not load SAM; `infer` does not read
`train/good`. Each `banks/<category>.pt` is stamped with every setting that
affects it, and `infer` refuses a bank that does not match the configuration it
was asked to run — see `COMPAT_KEYS` in `msdinosam/pipeline.py`. The stamp
includes the post-processing constants, because the threshold is calibrated
through the full map pipeline: changing `RULE_GAIN` and reusing a cached bank
would otherwise keep a stale tau and shift every mask while leaving AUPRO
untouched.

`experiments/submit_private.py` admits a cached bank through the same
`Pipeline.fit_or_load`, so the two paths cannot diverge on what counts as
usable.

`python tests/smoke_cli.py` drives all three commands with a stub encoder and a
generated dataset — no GPU, no weights, no dataset. Run it before a session on
a machine where encoder time is expensive.

### Dataset location

`data/download_mvtecad2.sh` defaults to `/workspace/data`, but every archived
run used `--data /workspace/mvtec_ad2`. Pass the destination explicitly so the
two agree:

```bash
bash data/download_mvtecad2.sh /workspace/mvtec_ad2
```

`--data` must name the directory that holds the eight category folders. The
script also writes per-category logs to `$DEST/_dl_logs/`, and because its
download block redirects both streams there, a failure prints nothing useful to
the terminal — read those logs. It needs `bash`, not `sh`: it uses arrays, which
dash does not have.

---

## Commands

```bash
# Table I
python -m diagnostics.defect_area_stats <AD2>

# Tables IV, V, VII(SegF1). Also writes maps256_<cat>.npz for Table VII.
python -m experiments.main_eval --data <AD2> --out ./paper_eval

# Table VII (AUPRO) — CPU, reads the cache above
python -m experiments.condition_aupro --maps ./paper_eval

# Table VI (fp16)
python -m experiments.sensitivity --data_path <AD2> --out_dir ./abl2

# Table VIII
python -m experiments.backbone_swap --data_path <AD2> --out_dir ./backbone

# Table IX — one 448^2 window, 784 tokens
python -m experiments.transfer --data <AD2> --scales 1:28 --overlap 1

# Table X — no hyper-parameter changed for the new datasets
python -m experiments.transfer --data <VISA>
python -m experiments.transfer --data <VISA> --scales 1:28
python -m experiments.transfer --data <VISA> --scales 1:28 --bank 2000
python -m experiments.transfer --data <MVTEC_AD>
python -m experiments.transfer --data <MVTEC_AD> --scales 1:28

# Seed variance
python -m experiments.transfer --data <AD2> --seed {0,1,2} \
    --cats can fabric vial walnuts

# Table III — writes files for the server, computes nothing
python -m experiments.submit_private --data_path <AD2> --out_dir ./submission

# Fig. 1
python -m tools.figure_pipeline --data_path <AD2> --cats vial
```

`scripts/run_all.sh` chains all of these except the submission.

---

## Frozen configuration

From `logs/submission/log.txt`, the header the submission run actually printed:

```
backbone   = v3_large  (facebook/dinov3-vitl16-pretrain-lvd1689m), patch 16
layers     = [4, 6, 8, 10, 12, 14, 16, 18]   (mean of 8, CLS + registers dropped)
sam        = facebook/sam-vit-base
scales     = [(3, 48), (2, 36)]              (25 fine + 9 context windows)
overlap    = 2                               (stride = half a crop)
bank       = 50000   cand = 200000   max_train = 200   n_val = 16
rule       = p95 x 1.15
min_area   = 400     max_prompts = 8   max_area_frac = 0.35
```

Where each constant lives, and the paper section it backs:

| Constant | Location | Value | Paper |
|---|---|---|---|
| `RULE_PCT`, `RULE_GAIN` | `msdinosam/config.py` | `95.0, 1.15` | §III-D |
| `SCALES`, `OVERLAP` | `msdinosam/config.py` | `[(3,48),(2,36)]`, `2` | Table II |
| `GUIDED_EPS` | `msdinosam/config.py` | `1e-3` | §III-D |
| `MIN_AREA`, `MAX_PROMPTS`, `MAX_AREA_FRAC` | `msdinosam/config.py` | `400, 8, 0.35` | §III-D |
| `CAND_SIZE`, `BANK_SIZE`, `CORESET_DPROJ` | `msdinosam/config.py` | `200k, 50k, 128` | §III-C |
| `CANVAS`, `SMOOTH_K`, `SMOOTH_SIGMA` | `msdinosam/config.py` | `256, 5, 4.0` | §III-D |

`configs/production.yaml` restates the same values in one readable block. It is
a record, not a loader: no script reads it. `msdinosam/config.py` is the source
of truth, and `tests/test_config.py` asserts each value against the paper.

---

## Three warnings before quoting any number

### 1. The original repository has three versions of AUPRO

The old `compute_pro_with_limit` divided by `max(fpr)` **observed** below the
limit instead of by `fpr_limit`. Two measurements of the size, from different
sources — do not mix them:

| Source | Figure |
|---|---|
| Paper §IV-A | 5.6 points at the 0.05 limit, 5.8 at 0.30, reaching 19.7 for one category |
| `RESULTS.md` (per-run notes) | range +0.024 to +0.058 across runs |

Every AUPRO printed before 2026-09-05 carries the error, including the numbers
inside `logs/transfer_visa/log.txt`.

The fix script wrote to a separate `.out` and never overwrote `log.txt`, so it
is easy to quote a stale number by accident. **Check the date before trusting a
log.**

`msdinosam.compute_pro_with_limit` normalises correctly.
`msdinosam.compute_pro_inflated` reproduces the bug so the gap can be measured;
never report it. `diagnostics/aupro_normalisation.py` prints both side by side.

### 2. Evaluation resolution differs by table

| Table | Limit | Resolution |
|---|---|---|
| III, IV, V, IX | AUPRO0.05 | 512 px |
| VII | AUPRO0.05 | 256 px |
| X | AUPRO0.30 (classical) | 256 px |

Locally computed AUPRO uses downsampled ground truth and is biased relative to
the server. Local and server figures are never compared.

### 3. Differences under ~4 AUPRO points are noise

Three coreset seeds on four categories give a range of up to 4.2 points
(`logs/seedvar_s{0,1,2}/`). That includes part of the backbone gap in Table VIII.

---

## What this folder does not contain

| Needed for | Where it is | Size |
|---|---|---|
| Table VII without re-running the pipeline | `../../iad-backup/paper_eval_v2/maps256_*.npz` | ~84 MB |
| Fig. 1 without re-encoding | `../../iad-backup/fill/grids_*.npz`, `meta_*.npz` | — |
| Everything | MVTec AD 2 / VisA / MVTec AD datasets | — |
| Everything | DINOv3 + SAM weights (auto-downloaded) | — |

---

## Reproduction status — read this

The code was refactored from the original flat scripts into `msdinosam/` plus
per-table entry points. The refactor is **behaviour-preserving by inspection,
not by execution**:

**Verified by reading and AST comparison**

- Every frozen constant matches the paper (asserted in `tests/test_config.py`).
- Token arithmetic: 69,264 vs 784 = the 88x factor of §V.
- `infer_dinov3_sam.py` was an AST-identical subset of `infer_lsb.py`.
- The legacy helpers (`eval_fullscale.guided1`, `eval_native.make_map`,
  `eval_fairthr.closing`, `eval_bankmap.coreset`, `eval_fullscale.up_grid`,
  `fuse2['maxz']`) were byte-identical duplicates of functions already in
  `infer_lsb.py`, so unifying them changes nothing.
- `aupro05` routed through `ader_evaluator` only to return
  `compute_pro_with_limit(..., 0.05)`; calling it directly drops the `adeval`
  and CUDA dependency without changing the value.

**Verified by execution**

The 100 unit tests pass (`tests/`, 8 files). They cover window geometry, the two
AUPRO normalisations, pooled SegF1, max-z fusion, the coreset, the dataset
layouts, SAM prompt selection, the frozen constants, and the bank provenance
check including the case it exists to catch — a bank fitted at one set of scales
being offered to an inference run configured for another.

`python tests/smoke_cli.py` additionally drives `fit`, `infer` and `run`
end-to-end against a stub encoder, covering argument wiring, category
discovery, output paths, resume and the guard — everything but the GPU math.

Five defects were found and fixed by running these, all in code written during
the refactor rather than ported from the original. Three were on the default
happy path and would have failed within seconds of a real invocation:

- `infer` without `--splits` passed the `(bad, good, gt_for)` tuple of
  `find_test_split` where a split *name* was needed. Fixed by adding
  `data.default_test_split`, which also refuses to default to `test_private`
  (no ground truth, so nothing to check locally).
- `build_pipeline` read `args.sam`, a flag only the infer/run subparsers
  define, so `fit` raised AttributeError before doing any work.
- Output paths used the basename alone, so `test_public/good/000_regular` and
  `test_public/bad/000_regular` overwrote each other and half the predictions
  were silently lost. Paths are now mirrored relative to the split; the private
  splits are flat, so the submission layout is unchanged.
- `compute_pro_inflated` divided by zero under perfect separation.
- A fabricated test asserted the wrong MVTec AD 2 filename pattern
  (`can_regular_001.png`). The real pattern is `<index>_<condition>.png`, which
  is what `capture_condition` — faithful to `eval_paper.py:170` — parses, and
  what the archived `aupro_by_cond.txt` shows. The code was right; the test
  encoded an invented assumption about the dataset.

**Not verified**

No table has been re-run. No number in this repository has been reproduced by
this code. The tests touch no GPU, no weights and no dataset, and none of them
reproduces a table.

**Deliberate behavioural changes made during the refactor**

1. `coreset(seed=...)` is a parameter instead of monkey-patching `L.coreset`.
2. `aupro05` calls `compute_pro_with_limit` directly.
3. The n-scale `anomaly_map` is used everywhere (identical to the 2-scale form
   when given two scales).
4. The Table V arms share one `binarise()` driven by an `ARM_STAGES` dict.
5. `backbone_swap.py` uses the package instead of `infer_dinov3_sam`.
6. Fitting is split into `build_banks` + `calibrate`, with `fit_category`
   calling both. Same arithmetic, same order; the split exists so the bank can
   be persisted and reused on its own.
7. Every persisted bank carries a provenance stamp, and both the CLI and
   `submit_private.py` refuse a bank whose stamp does not match the run. The
   original scripts had no cache to validate, so this adds a check rather than
   changing a computation.
8. `compute_pro_inflated` returns `nan` when no threshold yields a false
   positive, instead of dividing by zero. The correct metric is untouched, and
   the buggy quantity is genuinely undefined there — `limit / 0`.
9. `config.CONDITIONS` is now the single definition of the Table VII columns;
   `condition_aupro.py` previously held its own copy of the same list.

To claim reproduction, run `experiments/main_eval.py` and diff the result
against `logs/paper_eval_v2/log.txt`.

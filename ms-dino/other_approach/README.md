# other_approach — the research arc before MS-DINO-SAM

**Nothing in this folder appears in the paper.** It is kept so the path to the
published method is auditable, not because any of it backs a number.

The project ran a different direction first: improving INP-Former (CVPR 2025,
reconstruction-based, frozen DINOv2) on MVTec AD 2, which led to a few-shot
weakly-supervised head (SoftPRO loss, ~10 labelled images) reaching
AUPRO0.05 0.7181 on `test_public`.

That arc was abandoned. Two reasons, both recorded in the original repository:

1. **The headline gap was a measurement artefact.** `test_public` holds 15
   physical objects per category shot under 6-7 capture conditions, and the
   ground truth of two variants of the same object has IoU = 1.000. The
   few-shot splits shuffled at image level, so the mask leaked between folds.
   Three workstreams built on that gap — synthetic anomalies, self-training,
   SoftPRO — were invalidated at once.
2. **It needs labels.** MS-DINO-SAM is training-free and uses no labelled
   anomaly at any stage.

## Where the code is

Not copied here. It lives in `../../iad-backup`, where it still runs against
its own dependency web (`models/`, `optimizers/`, `dinov2/`):

| File | Role |
|---|---|
| `INP_Former_MVTecAD2_Baseline.py` | INP-Former baseline on MVTec AD 2 |
| `INP_Former_Residual_Calibration.py` | residual calibration attempt |
| `ablation_dcpl.py` | INP-Former ablation |
| `train_softpro.py`, `train_saspro.py` | the few-shot heads |
| `train_lowfpr_head.py`, `train_zs.py` | earlier head variants |
| `infer_submit_mvtec_ad2.py` | few-shot submission script |
| `paper_material/progres.md` | progress log to 2026-06-20 |
| `paper_material/reasoning_flow.md` | full narrative, failures included |
| `FINDINGS_2026-09-02.md` | the diagnosis that found the leakage |

## One thing worth carrying over

`infer_submit_mvtec_ad2.py` is easy to mistake for the paper's submission
script — the name says MVTec AD 2 and it writes server-format output. It is
not. It reproduces `train_softpro.py` (`shots=10`, `head_w=0.6`, `tiles 2`,
`grid_tile 28`).

The paper's submission script is `infer_lsb.py`, now
`experiments/submit_private.py`. The log header in `docs/logs/submission/log.txt`
matches it line for line.

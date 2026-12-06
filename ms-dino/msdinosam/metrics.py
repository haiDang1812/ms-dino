"""Evaluation metrics — paper §IV-A.

Read the AUPRO note below before quoting any number from this repository.

**AUPRO normalisation.** A widely reused implementation of the PRO metric
normalises the false-positive-rate axis by the largest FPR *observed* below the
integration limit rather than by the limit itself, stretching a partial curve
over the full width whenever the curve does not reach the limit. On this data
the inflation is 5.8 points at the 0.30 limit and 5.6 at 0.05, reaching 19.7 for
one category. ``compute_pro_with_limit`` here normalises by the limit, which is
the standard definition (Bergmann et al.). ``compute_pro_inflated`` reproduces
the buggy variant so old logs can be identified — never quote it.

**Resolution.** AUPRO depends on the resolution map and ground truth are
compared at. MVTec AD 2 uses 512 px, VisA and MVTec AD 256 px. Locally computed
AUPRO uses downsampled ground truth and is biased relative to the server, so
local and server figures are never compared.

**SegF1 is pooled**, not averaged per image: tp/fp/fn are accumulated over every
image of a category including the defect-free ones, so false positives on normal
images count. Averaging per-image F1 gives a different, non-comparable number.
"""
from statistics import mean

import numpy as np
from numpy import ndarray
from sklearn.metrics import (auc, average_precision_score,
                             precision_recall_curve, roc_auc_score)
from skimage import measure

from . import config


# --------------------------------------------------------------------------
# Threshold-free
# --------------------------------------------------------------------------
def f1_max(y_true, y_score):
    """Best achievable F1 over all thresholds."""
    p, r, _ = precision_recall_curve(y_true, y_score)
    f = np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)
    return float(f.max())


def _pro_fpr_curve(masks, amaps, num_th=200):
    """Shared sweep: returns (fpr, pro) arrays over ``num_th`` thresholds."""
    binary = np.zeros_like(amaps, dtype=bool)
    min_th, max_th = amaps.min(), amaps.max()
    delta = (max_th - min_th) / num_th
    regions = [measure.regionprops(measure.label(m)) for m in masks]
    inverse = 1 - masks
    inverse_sum = inverse.sum()

    fprs, pros = [], []
    for th in np.arange(min_th, max_th, delta):
        binary[amaps <= th] = 0
        binary[amaps > th] = 1
        per_region = []
        for b, regs in zip(binary, regions):
            for region in regs:
                tp = b[region.coords[:, 0], region.coords[:, 1]].sum()
                per_region.append(tp / region.area)
        pros.append(mean(per_region) if per_region else 0)
        fprs.append(np.logical_and(inverse, binary).sum() / inverse_sum)
    return np.array(fprs), np.array(pros)


def compute_pro_with_limit(masks: ndarray, amaps: ndarray,
                           fpr_limit: float = 0.30, num_th: int = 200) -> float:
    """AUPRO up to ``fpr_limit``, normalised by the limit — the correct form.

    Args:
        masks: binary ground truth [N, H, W], values in {0, 1}
        amaps: anomaly maps [N, H, W]
        fpr_limit: 0.05 for the MVTec AD 2 benchmark, 0.30 for the classical one
    """
    assert isinstance(amaps, ndarray), 'type(amaps) must be ndarray'
    assert isinstance(masks, ndarray), 'type(masks) must be ndarray'
    assert amaps.ndim == 3, 'amaps.ndim must be 3 (n, h, w)'
    assert masks.ndim == 3, 'masks.ndim must be 3 (n, h, w)'
    assert amaps.shape == masks.shape, 'amaps.shape and masks.shape must match'
    assert set(masks.flatten()) <= {0, 1}, 'masks must be binary'

    fpr, pro = _pro_fpr_curve(masks, amaps, num_th)
    keep = fpr <= fpr_limit
    if keep.sum() < 2:
        return 0.0
    return float(auc(fpr[keep] / fpr_limit, pro[keep]))


def compute_pro_inflated(masks: ndarray, amaps: ndarray,
                         fpr_limit: float = 0.30, num_th: int = 200) -> float:
    """The buggy variant: normalises by max observed FPR instead of the limit.

    Present only so that figures printed before 2026-09-05 can be reproduced and
    recognised as inflated. Never report this.
    """
    fpr, pro = _pro_fpr_curve(masks, amaps, num_th)
    keep = fpr <= fpr_limit
    if keep.sum() < 2:
        return float('nan')
    f = fpr[keep]
    if f.max() <= 0:
        # Separation so clean that no threshold produces a single false
        # positive. The inflation factor is limit/max(fpr) = limit/0, so the
        # buggy quantity is undefined rather than large. Returning nan keeps
        # the degenerate case out of any mean instead of poisoning it.
        return float('nan')
    return float(auc(f / f.max(), pro[keep]))


def aupro05(preds, gts, rng=None, fpr_limit=None):
    """AUPRO at the benchmark limit from lists of maps and masks.

    Image scores are the per-map maxima; a tiny jitter is added when every map
    is identical so the image-level metrics do not divide by zero.
    """
    fpr_limit = config.FPR_LIMIT_AD2 if fpr_limit is None else fpr_limit
    rng = np.random.default_rng(0) if rng is None else rng
    sp = np.array([float(p.max()) for p in preds])
    if float(sp.max() - sp.min()) < 1e-9:
        sp = sp + rng.normal(0, 1e-6, sp.shape)
    masks = np.stack(gts).astype(np.uint8)
    return compute_pro_with_limit(masks, np.stack(preds), fpr_limit)


#: Column order of the Table IV metric block.
SUITE_KEYS = ['I_AUROC', 'I_AP', 'I_F1max',
              'P_AUROC', 'P_AP', 'P_F1max', 'AUPRO', 'AUPRO005']


def standard_suite(gt_px, px, gt_sp, sp):
    """The metric block reported in Table IV, for one category.

    ``gt_px``/``px`` must already be restricted to the anomalous images — the
    pixel metrics are defined over those only. ``gt_sp``/``sp`` cover every
    image, defect-free ones included.

    ``AUPRO`` is at the classical 0.30 limit, ``AUPRO005`` at the benchmark 0.05
    limit. Both normalise by the limit; see the module docstring.
    """
    single_class = len(set(np.asarray(gt_sp).tolist())) < 2
    return {
        'I_AUROC': float('nan') if single_class else roc_auc_score(gt_sp, sp),
        'I_AP': float('nan') if single_class else average_precision_score(gt_sp, sp),
        'I_F1max': float('nan') if single_class else f1_max(gt_sp, sp),
        'P_AUROC': roc_auc_score(gt_px.ravel(), px.ravel()),
        'P_AP': average_precision_score(gt_px.ravel(), px.ravel()),
        'P_F1max': f1_max(gt_px.ravel(), px.ravel()),
        'AUPRO': compute_pro_with_limit(gt_px, px, config.FPR_LIMIT_CLASSIC),
        'AUPRO005': compute_pro_with_limit(gt_px, px, config.FPR_LIMIT_AD2),
    }


# --------------------------------------------------------------------------
# Threshold-dependent
# --------------------------------------------------------------------------
def tpfpfn(gt, pred):
    """Counts for one image, to be summed across the category before F1."""
    return np.array([float((gt & pred).sum()),
                     float((~gt & pred).sum()),
                     float((gt & ~pred).sum())])


def pooled_f1(counts):
    """F1 from accumulated [tp, fp, fn] — the MVTec AD 2 SegF1 definition."""
    tp, fp, fn = counts
    return float(2 * tp / (2 * tp + fp + fn + 1e-9))


def best_f1_from_histogram(h_pos, h_neg, edges, thr=None):
    """Pooled F1 curve over all thresholds, from score histograms.

    Lets the frozen-threshold cost be separated from the refinement effect at
    the same resolution, image set and pooling:

        best - at_frozen  = the cost of mis-calibrating the threshold
        pipeline - at_frozen = what SAM and morphology contribute (can be negative)

    Do not read ``best - pipeline`` as "the cost of the threshold" — it conflates
    both causes. Returns ``(best_f1, best_threshold, f1_at_frozen)``.
    """
    cum_pos = np.concatenate([[0.0], np.cumsum(h_pos)])
    cum_neg = np.concatenate([[0.0], np.cumsum(h_neg)])
    tp = cum_pos[-1] - cum_pos[:-1]
    fp = cum_neg[-1] - cum_neg[:-1]
    fn = cum_pos[:-1]
    curve = 2 * tp / np.maximum(2 * tp + fp + fn, 1e-9)
    best = float(curve.max())
    best_thr = float(edges[int(np.argmax(curve))])
    at_frozen = float('nan')
    if thr is not None:
        n_bins = len(curve)
        idx = int(np.clip(np.searchsorted(edges, thr) - 1, 0, n_bins - 1))
        at_frozen = float(curve[idx])
    return best, best_thr, at_frozen

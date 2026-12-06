"""Metric definitions, especially the AUPRO normalisation.

The inflated variant is kept in the package so the bug can be demonstrated
rather than described. These tests assert that the two really do differ in the
direction and situation the paper claims, and that the correct one is what
``compute_pro_with_limit`` returns.
"""
import numpy as np
import pytest

from msdinosam import (compute_pro_inflated, compute_pro_with_limit, f1_max,
                       pooled_f1, tpfpfn, best_f1_from_histogram)


def _toy_case(n=6, size=32, seed=0):
    """Maps that score the defect region higher than background, with noise."""
    rng = np.random.default_rng(seed)
    masks = np.zeros((n, size, size), np.uint8)
    maps = rng.random((n, size, size)).astype(np.float32) * 0.3
    for i in range(n):
        masks[i, 8:16, 8:16] = 1
        maps[i, 8:16, 8:16] += 0.6
    return masks, maps


def test_aupro_is_a_fraction():
    masks, maps = _toy_case()
    value = compute_pro_with_limit(masks, maps, 0.30)
    assert 0.0 <= value <= 1.0


def test_inflated_variant_is_never_smaller():
    """Dividing by max observed FPR <= the limit can only stretch the curve."""
    masks, maps = _toy_case()
    for limit in (0.05, 0.30):
        correct = compute_pro_with_limit(masks, maps, limit)
        inflated = compute_pro_inflated(masks, maps, limit)
        assert inflated >= correct - 1e-9, (
            f'at limit {limit}: inflated {inflated} < correct {correct}')


def _curve_stops_short():
    """A case whose FPR rises but never reaches the 0.05 limit.

    4x4 defect in 32x32, plus 40 background pixels with descending scores. Any
    positive threshold excludes the 968 zero-valued pixels, so FPR tops out at
    40/1008 = 0.0397 — short of 0.05 by a factor of 1.26.
    """
    masks = np.zeros((4, 32, 32), np.uint8)
    maps = np.zeros((4, 32, 32), np.float32)
    ramp = np.linspace(0.95, 0.15, 40, dtype=np.float32)
    for i in range(4):
        masks[i, 10:14, 10:14] = 1
        maps[i, 10:14, 10:14] = 1.0
        maps[i, 0, :20] = ramp[:20]       # rows clear of the defect
        maps[i, 1, :20] = ramp[20:]
    return masks, maps


def test_inflation_appears_when_the_curve_stops_short():
    """Where the bug bites: normalising a short curve over the full width."""
    masks, maps = _curve_stops_short()
    correct = compute_pro_with_limit(masks, maps, 0.05)
    inflated = compute_pro_inflated(masks, maps, 0.05)
    assert correct > 0.0
    assert inflated > correct
    # max(fpr) = 40/1008, so the stretch is 0.05 / 0.0397 = 1.26x.
    assert inflated / correct == pytest.approx(0.05 / (40 / 1008), rel=0.05)


def test_inflation_is_undefined_under_perfect_separation():
    """FPR identically zero means the inflation factor is limit/0.

    Returning nan keeps the degenerate case out of a mean rather than
    contributing a fabricated value; the correct metric is unaffected.
    """
    masks = np.zeros((4, 32, 32), np.uint8)
    maps = np.zeros((4, 32, 32), np.float32)
    for i in range(4):
        masks[i, 10:14, 10:14] = 1
        maps[i, 10:14, 10:14] = 1.0

    assert np.isnan(compute_pro_inflated(masks, maps, 0.05))
    assert not np.isnan(compute_pro_with_limit(masks, maps, 0.05))


def test_aupro_rejects_wrong_shape():
    with pytest.raises(AssertionError):
        compute_pro_with_limit(np.zeros((4, 4), np.uint8),
                               np.zeros((4, 4), np.float32))


def test_aupro_rejects_non_binary_masks():
    masks = np.full((2, 8, 8), 2, np.uint8)
    with pytest.raises(AssertionError):
        compute_pro_with_limit(masks, np.zeros((2, 8, 8), np.float32))


# --------------------------------------------------------------------------
# SegF1 is pooled, not averaged
# --------------------------------------------------------------------------
def test_pooled_f1_counts_false_positives_on_good_images():
    """A defect-free image with a false positive must drag the score down.

    This is what makes the metric comparable to the server's. Averaging
    per-image F1 would score the good image as 0 or skip it, which is a
    different number entirely.
    """
    gt_bad = np.zeros((16, 16), bool)
    gt_bad[4:8, 4:8] = True
    pred_bad = gt_bad.copy()

    gt_good = np.zeros((16, 16), bool)
    pred_good = np.zeros((16, 16), bool)
    pred_good[0:4, 0:4] = True            # false positive on a normal image

    perfect = pooled_f1(tpfpfn(gt_bad, pred_bad))
    with_fp = pooled_f1(tpfpfn(gt_bad, pred_bad) + tpfpfn(gt_good, pred_good))
    assert perfect == pytest.approx(1.0, abs=1e-6)
    assert with_fp < perfect


def test_pooled_f1_is_not_the_mean_of_per_image_f1():
    """Guards against the two being silently swapped."""
    gt_a = np.zeros((10, 10), bool); gt_a[0:5, 0:5] = True
    pred_a = np.zeros((10, 10), bool); pred_a[0:5, 0:5] = True
    gt_b = np.zeros((10, 10), bool); gt_b[0:1, 0:1] = True
    pred_b = np.zeros((10, 10), bool); pred_b[5:10, 5:10] = True

    pooled = pooled_f1(tpfpfn(gt_a, pred_a) + tpfpfn(gt_b, pred_b))
    per_image = np.mean([pooled_f1(tpfpfn(gt_a, pred_a)),
                         pooled_f1(tpfpfn(gt_b, pred_b))])
    assert pooled != pytest.approx(per_image, abs=1e-6)


def test_tpfpfn_components():
    gt = np.array([[True, True], [False, False]])
    pred = np.array([[True, False], [True, False]])
    tp, fp, fn = tpfpfn(gt, pred)
    assert (tp, fp, fn) == (1.0, 1.0, 1.0)


# --------------------------------------------------------------------------
# Threshold sweep
# --------------------------------------------------------------------------
def test_best_f1_beats_or_matches_the_frozen_threshold():
    """By construction the optimum cannot be worse than any fixed threshold."""
    edges = np.linspace(0, 1, 101)
    h_pos = np.zeros(100)
    h_neg = np.zeros(100)
    h_pos[70:] = 100            # positives score high
    h_neg[:30] = 100            # negatives score low
    best, best_thr, at_frozen = best_f1_from_histogram(h_pos, h_neg, edges,
                                                       thr=0.95)
    assert best >= at_frozen
    assert 0.0 <= best_thr <= 1.0


def test_f1_max_on_separable_scores():
    y = np.array([0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.8, 0.9])
    assert f1_max(y, s) == pytest.approx(1.0)

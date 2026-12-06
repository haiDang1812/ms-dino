"""Max-z fusion and post-processing behave as paper §III-D describes."""
import numpy as np
import pytest
import torch

from msdinosam import config
from msdinosam.fusion import fine_grid_side, fuse_max_z, upsample_grid
from msdinosam.postproc import (calibrate_threshold, gaussian_blur_module,
                                guided_filter, morphological_closing)


def test_fuse_returns_fine_scale_units():
    """With a context scale that contributes nothing, the fine grid survives.

    This is what makes `-ctx` expressible as fusing the fine grid against
    itself, which is how the ablation arm is built.
    """
    fine = np.array([[1.0, 2.0], [3.0, 4.0]], np.float32)
    stats = [(2.5, 1.0), (2.5, 1.0)]
    out = fuse_max_z(fine, fine, stats)
    assert np.allclose(out, fine)


def test_fuse_takes_the_maximum_not_the_average():
    """A strong fine response must not be diluted by a weak context one."""
    fine = np.full((2, 2), 10.0, np.float32)
    ctx = np.full((2, 2), 0.0, np.float32)
    stats = [(0.0, 1.0), (0.0, 1.0)]
    out = fuse_max_z(fine, ctx, stats)
    assert np.allclose(out, fine)
    assert not np.allclose(out, (fine + ctx) / 2)


def test_context_scale_can_only_add_evidence():
    """max() is monotone: the fused map never drops below the fine z-score."""
    rng = np.random.default_rng(0)
    fine = rng.random((8, 8)).astype(np.float32)
    ctx = rng.random((8, 8)).astype(np.float32)
    stats = [(0.5, 0.2), (0.5, 0.2)]
    fused = fuse_max_z(fine, ctx, stats)
    assert np.all(fused >= fine - 1e-6)


def test_standardisation_makes_scales_comparable():
    """Grids with wildly different ranges must still fuse sensibly."""
    fine = np.full((4, 4), 100.0, np.float32)     # large-valued scale
    ctx = np.full((4, 4), 1.0, np.float32)        # small-valued scale
    stats = [(100.0, 10.0), (1.0, 0.1)]
    out = fuse_max_z(fine, ctx, stats)
    # Both are exactly at their own mean, so both z-scores are 0.
    assert np.allclose(out, 100.0)


def test_fine_grid_side():
    """144 for the production configuration — Table II."""
    assert fine_grid_side([(3, 48), (2, 36)]) == 144
    assert fine_grid_side() == config.SCALES[0][0] * config.SCALES[0][1]


def test_upsample_grid_shape():
    grid = np.arange(72 * 72, dtype=np.float32).reshape(72, 72)
    out = upsample_grid(grid, 144, 'cpu')
    assert out.shape == (144, 144)


def test_closing_fills_a_gap_and_keeps_shape():
    mask = torch.zeros(16, 16, dtype=torch.bool)
    mask[4:12, 4:12] = True
    mask[7:9, 7:9] = False                 # a hole closing should bridge
    out = morphological_closing(mask, 5)
    assert out.shape == mask.shape
    assert out[7, 7]


def test_closing_does_not_invent_distant_regions():
    mask = torch.zeros(32, 32, dtype=torch.bool)
    mask[2:4, 2:4] = True
    out = morphological_closing(mask, 3)
    assert not out[20:, 20:].any()


def test_guided_filter_preserves_shape_and_is_finite():
    rng = np.random.default_rng(0)
    score = torch.from_numpy(rng.random((32, 32)).astype(np.float32))
    guide = torch.from_numpy(rng.random((32, 32)).astype(np.float32))
    out = guided_filter(score, guide, r=2)
    assert out.shape == score.shape
    assert torch.isfinite(out).all()


def test_guided_filter_on_a_flat_guide_returns_the_local_mean():
    """With no structure to follow, the filter degenerates to smoothing."""
    score = torch.full((16, 16), 3.0)
    guide = torch.full((16, 16), 0.5)
    out = guided_filter(score, guide, r=2)
    assert torch.allclose(out, score, atol=1e-4)


def test_blur_kernel_sums_to_one():
    blur = gaussian_blur_module(device='cpu')
    assert blur.weight.data.sum().item() == pytest.approx(1.0, abs=1e-6)
    assert blur.weight.requires_grad is False


def test_threshold_rule_matches_the_formula():
    """tau = 1.15 * P95, computed over the concatenated held-out pixels."""
    pixels = [np.linspace(0.0, 1.0, 1001)]
    expected = float(np.percentile(pixels[0], 95.0)) * 1.15
    assert calibrate_threshold(pixels) == pytest.approx(expected)

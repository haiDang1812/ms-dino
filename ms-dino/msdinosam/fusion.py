"""Multi-scale score fusion and upsampling — paper §III-D.

The two grids have incomparable ranges, so each is standardised with (mu, sigma)
measured on 16 held-out normal images before an element-wise maximum:

    m = max( (d_f - mu_f) / sigma_f , (d_c - mu_c) / sigma_c )

A maximum is appropriate because detection at either scale suffices; unlike an
average it does not dilute a strong response at one scale with a weak one at the
other. The result is returned in fine-scale units as ``mu_f + sigma_f * m``.
"""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import config
from .postproc import to_native, guided_filter


def upsample_grid(grid, side, device):
    """Bilinear resize of a score grid to ``side`` x ``side``."""
    t = torch.from_numpy(np.ascontiguousarray(grid))[None, None].to(device)
    return F.interpolate(t, size=(side, side), mode='bilinear',
                         align_corners=False)[0, 0].cpu().numpy()


def fuse_max_z(fine, ctx_up, stats):
    """Element-wise max of the two z-scores, returned in fine-scale units."""
    (mu_f, sd_f), (mu_c, sd_c) = stats
    z_ctx = (ctx_up - mu_c) / sd_c
    return mu_f + sd_f * np.maximum((fine - mu_f) / sd_f, z_ctx)


def fine_grid_side(scales=None):
    """Side length of the fine score grid, 144 in the production config."""
    scales = config.SCALES if scales is None else scales
    return scales[0][0] * scales[0][1]


def anomaly_map(grids, stats, pil, blur, device, scales=None, size_hw=None):
    """Score grids -> anomaly map at ``size_hw`` (native resolution by default).

    Handles any number of scales. One grid is used directly; two or more are
    folded left with ``fuse_max_z`` onto the fine grid, which reproduces the
    production two-scale path exactly.

    ``size_hw`` renders the map at a different size — used when a metric is
    computed at a fixed evaluation resolution. The grayscale guide is resized to
    match, otherwise the guided filter receives mismatched shapes. ``radius``
    always follows the *native* geometry so the smoothing scale does not change
    with the output size.

    Returns ``(map, radius)``; ``radius`` is the guided-filter radius and is
    reused downstream as the morphological closing size.
    """
    scales = config.SCALES if scales is None else scales
    width, height = pil.size
    side = fine_grid_side(scales)

    fused = grids[0]
    for i in range(1, len(grids)):
        fused = fuse_max_z(fused, upsample_grid(grids[i], side, device),
                           (stats[0], stats[i]))

    radius = max(1, round(min(height, width) / side))
    out_hw = (height, width) if size_hw is None else tuple(size_hw)
    guide = pil.convert('L')
    if out_hw != (height, width):
        guide = guide.resize((out_hw[1], out_hw[0]), Image.BILINEAR)
    gray = torch.from_numpy(
        np.asarray(guide, np.float32) / 255.0).to(device)
    dense = to_native(fused, blur, out_hw, device)
    return guided_filter(dense, gray, radius), radius

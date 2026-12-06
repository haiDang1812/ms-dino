"""1-NN scoring and overlap averaging — paper §III-C.

Each window is scored by ``d(x) = min_b ||x - b||`` against its scale's bank.
Overlapping windows are then averaged per grid cell, so with overlap 2 every
interior cell is the mean of four observations.
"""
import numpy as np
import torch

from . import config
from .windowing import window_feats, n_windows_per_side


@torch.no_grad()
def nn_distance(grid, bank, device, chunk=4096):
    """[g,g,C] patch grid -> [g,g] 1-NN distance, chunked to bound memory."""
    side, dim = grid.shape[0], grid.shape[-1]
    q = grid.reshape(-1, dim)
    out = torch.empty(q.shape[0], device=device)
    for s in range(0, q.shape[0], chunk):
        out[s:s + chunk] = torch.cdist(q[s:s + chunk], bank).min(1)[0]
    return out.reshape(side, side).cpu().numpy()


@torch.no_grad()
def score_grid(backbone, pil, tiles, res, grid_tile, layers, batch, bank, device):
    """One image, one scale -> [tiles*grid_tile]^2 score grid.

    Windows are laid onto the full grid at stride ``grid_tile // OVERLAP`` and
    accumulated; dividing by the visit count gives the per-cell mean.
    """
    feats = window_feats(backbone, pil, tiles, res, grid_tile, layers, batch)
    n = n_windows_per_side(tiles)
    step = grid_tile // config.OVERLAP
    side = tiles * grid_tile
    acc = np.zeros((side, side), np.float64)
    cnt = np.zeros((side, side), np.float64)
    for k in range(n * n):
        d = nn_distance(feats[k].reshape(grid_tile, grid_tile, -1), bank, device)
        i, j = k // n, k % n
        acc[i * step:i * step + grid_tile, j * step:j * step + grid_tile] += d
        cnt[i * step:i * step + grid_tile, j * step:j * step + grid_tile] += 1
    del feats
    return (acc / cnt).astype(np.float32)


def score_all_scales(backbone, pil, layers, batch, banks, device, scales=None):
    """Convenience wrapper: one score grid per entry of ``config.SCALES``."""
    scales = config.SCALES if scales is None else scales
    return [score_grid(backbone, pil, t, g * backbone.patch, g, layers, batch,
                       banks[i], device)
            for i, (t, g) in enumerate(scales)]

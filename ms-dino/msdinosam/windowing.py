"""Overlapping multi-scale windowing — paper §III-B.

A whole-image resize destroys defects that span 0.0075% of the image, so the
image is tiled instead. For ``t`` tiles per side and patch grid ``g`` per tile
we extract ``(overlap*(t-1)+1)^2`` crops of size ``(W/t, H/t)``, each resized to
``16g`` square. ``g`` is not free: it is the encoder input size divided by the
patch size.

With the production ``overlap=2`` the stride is half a crop, so every interior
grid cell is observed from four offsets.
"""
import torch

from . import config
from .backbone import to_tensor


def n_windows_per_side(tiles, overlap=None):
    overlap = config.OVERLAP if overlap is None else overlap
    return overlap * (tiles - 1) + 1


def window_crops(pil, tiles, overlap=None):
    """Return the ``(overlap*(tiles-1)+1)^2`` crops of ``pil``, row-major."""
    overlap = config.OVERLAP if overlap is None else overlap
    w, h = pil.size
    n = n_windows_per_side(tiles, overlap)
    crops = []
    for i in range(n):
        for j in range(n):
            x0 = round(j * w / (tiles * overlap))
            y0 = round(i * h / (tiles * overlap))
            crops.append(pil.crop((x0, y0,
                                   min(w, x0 + round(w / tiles)),
                                   min(h, y0 + round(h / tiles)))))
    return crops


@torch.no_grad()
def window_feats(backbone, pil, tiles, res, grid_tile, layers, batch):
    """All windows of one image -> [n_windows, grid_tile^2, C]."""
    crops = window_crops(pil, tiles)
    parts = []
    for s in range(0, len(crops), batch):
        chunk = torch.stack([to_tensor(c, res) for c in crops[s:s + batch]])
        parts.append(backbone.extract(chunk, layers))
    return torch.cat(parts, 0)[:, :grid_tile * grid_tile]


def patch_tokens_per_image(scales=None, overlap=None):
    """Encoder tokens consumed per image — the budget figure of paper §V.

    Production (3,48)+(2,36) at overlap 2 gives 69,264 against 784 for a single
    448^2 pass, the 88x factor the budget experiment is built on.
    """
    scales = config.SCALES if scales is None else scales
    overlap = config.OVERLAP if overlap is None else overlap
    return sum(n_windows_per_side(t, overlap) ** 2 * g * g for t, g in scales)

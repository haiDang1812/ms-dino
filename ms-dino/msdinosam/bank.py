"""Per-scale coreset memory bank — paper §III-C.

Follows PatchCore unchanged: descriptors from the training normals are
subsampled to 200k candidates and reduced to 50k entries by greedy k-center
selection on a 128-d random projection.

Two departures from PatchCore, both stated in the paper: one bank per scale
rather than one bank over concatenated multi-layer features, and no 3x3
neighbourhood average pooling — that would spread a defect smaller than one
grid cell across nine cells, which is the regime this work is about.
"""
import torch
from PIL import Image

from . import config
from .backbone import to_tensor
from .windowing import window_crops, n_windows_per_side


def subsample(flat, n, seed=0):
    """Random subset of rows, deterministic in ``seed``."""
    if flat.shape[0] <= n:
        return flat
    g = torch.Generator().manual_seed(seed)
    return flat[torch.randperm(flat.shape[0], generator=g)[:n]]


@torch.no_grad()
def coreset(cand, m, device, dproj=None, seed=0):
    """Greedy k-center on a random projection to ``dproj`` dims.

    Projecting first is what makes the O(n*m) distance updates affordable at
    n=200k. Table VI shows the bank size this feeds is largely inert: 10k and
    50k differ by less than the seed noise floor.
    """
    dproj = config.CORESET_DPROJ if dproj is None else dproj
    n = cand.shape[0]
    if n <= m:
        return cand
    g = torch.Generator().manual_seed(seed)
    proj = (torch.randn(cand.shape[1], dproj, generator=g) / dproj ** 0.5).to(device)
    x = cand @ proj
    sel = torch.empty(m, dtype=torch.long, device=device)
    sel[0] = int(torch.randint(n, (1,), generator=g))
    mind = torch.cdist(x, x[sel[0]][None]).squeeze(1)
    for i in range(1, m):
        sel[i] = torch.argmax(mind)
        mind = torch.minimum(mind, torch.cdist(x, x[sel[i]][None]).squeeze(1))
    return cand[sel]


@torch.no_grad()
def build_bank(backbone, train_paths, tiles, res, grid_tile, layers, batch,
               cand_size, bank_size, device, seed=0):
    """Encode the training normals and reduce them to one bank for this scale.

    ``keep`` caps how many descriptors survive per encoder batch so the
    candidate pool stays near ``cand_size`` without holding every window in
    memory. It depends on ``batch``, so changing ``batch`` changes the bank —
    keep it fixed when comparing runs.
    """
    n = n_windows_per_side(tiles)
    keep = max(64, cand_size * 4 // max(1, len(train_paths) * n * n))
    acc, buf = [], []
    for path in train_paths:
        buf.extend(window_crops(Image.open(path), tiles))
        while len(buf) >= batch:
            chunk = torch.stack([to_tensor(c, res) for c in buf[:batch]])
            buf = buf[batch:]
            f = backbone.extract(chunk, layers)
            acc.append(subsample(f.reshape(-1, f.shape[-1]), batch * keep, seed).cpu())
    if buf:
        f = backbone.extract(torch.stack([to_tensor(c, res) for c in buf]), layers)
        acc.append(subsample(f.reshape(-1, f.shape[-1]), len(buf) * keep, seed).cpu())
    cand = subsample(torch.cat(acc, 0), cand_size, seed).to(device)
    bank = coreset(cand, min(bank_size, cand.shape[0]), device, seed=seed)
    del cand
    if device.startswith('cuda'):
        torch.cuda.empty_cache()
    return bank

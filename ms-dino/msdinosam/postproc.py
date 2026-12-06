"""Smoothing, guided filtering and binarisation — paper §III-D.

The fused grid is resized to a 256^2 canvas, smoothed, resized to native
resolution and refined by a guided filter with the grayscale image as guide,
which restores the object boundaries that interpolation from a 144^2 grid
removes.

Everything from ``threshold`` onwards acts on the binary mask only and leaves
AUPRO bit-identical — which is why Table V reports SegF1 for those columns.
"""
import numpy as np
import torch
import torch.nn.functional as F

from . import config


def gaussian_blur_module(kernel_size=None, sigma=None, device='cpu'):
    """Fixed 2-D Gaussian as a frozen conv.

    Parameterised sigma=4 but truncated at +/-2 px, so it behaves as a 5x5 box
    filter. Kept as-is: it is what produced the reported numbers.
    """
    kernel_size = config.SMOOTH_K if kernel_size is None else kernel_size
    sigma = config.SMOOTH_SIGMA if sigma is None else sigma
    coords = torch.arange(kernel_size).float()
    gx = coords.repeat(kernel_size).view(kernel_size, kernel_size)
    grid = torch.stack([gx, gx.t()], dim=-1)
    mean = (kernel_size - 1) / 2.0
    var = sigma ** 2
    k = torch.exp(-torch.sum((grid - mean) ** 2, dim=-1) / (2 * var))
    k = (k / k.sum()).view(1, 1, kernel_size, kernel_size)
    conv = torch.nn.Conv2d(1, 1, kernel_size, bias=False, padding=kernel_size // 2)
    conv.weight.data = k
    conv.weight.requires_grad = False
    return conv.to(device)


def box_filter(x, r):
    return F.avg_pool2d(x, 2 * r + 1, stride=1, padding=r, count_include_pad=False)


@torch.no_grad()
def guided_filter(score, guide, r, eps=None):
    """He et al. guided filter, guide = grayscale image, score = anomaly map."""
    eps = config.GUIDED_EPS if eps is None else eps
    guide_b, score_b = guide[None, None], score[None, None]
    mean_i = box_filter(guide_b, r)
    mean_p = box_filter(score_b, r)
    var_i = box_filter(guide_b * guide_b, r) - mean_i * mean_i
    cov = box_filter(guide_b * score_b, r) - mean_i * mean_p
    a = cov / (var_i + eps)
    b = mean_p - a * mean_i
    return (box_filter(a, r) * guide_b + box_filter(b, r)).squeeze(0).squeeze(0)


def to_native(grid, blur, size_hw, device, canvas=None):
    """grid -> canvas^2 -> gaussian -> (H, W) native resolution."""
    canvas = config.CANVAS if canvas is None else canvas
    t = torch.from_numpy(np.ascontiguousarray(grid))[None, None].to(device).float()
    t = F.interpolate(t, size=canvas, mode='bilinear', align_corners=False)
    t = blur(t)
    return F.interpolate(t, size=size_hw, mode='bilinear', align_corners=False)[0, 0]


def morphological_closing(mask, k):
    """GPU closing: dilate (max-pool) then erode (-max-pool of the negative).

    Measured slightly negative on average (Table V: 46.53 without against 46.40
    with) and reported as such in the paper's limitations. Retained in the
    submitted configuration only because the difference sits below the seed
    noise floor.
    """
    x = mask[None, None].float()
    x = F.max_pool2d(x, k, stride=1, padding=k // 2)
    x = -F.max_pool2d(-x, k, stride=1, padding=k // 2)
    return x[0, 0] > 0.5


def load_gray(pil, device, size=None):
    """Grayscale guide tensor in [0, 1]; ``size`` is (W, H) if resizing."""
    from PIL import Image
    g = pil.convert('L')
    if size is not None:
        g = g.resize(size, Image.BILINEAR)
    return torch.from_numpy(np.asarray(g, np.float32) / 255.0).to(device)


def calibrate_threshold(held_maps, pct=None, gain=None):
    """tau = gain * P_pct(pixels of the held-out normal maps).

    ``held_maps`` is an iterable of 1-D pixel samples. The paper's rule is
    P95 scaled by 1.15; both constants are frozen in ``config``.
    """
    pct = config.RULE_PCT if pct is None else pct
    gain = config.RULE_GAIN if gain is None else gain
    return float(np.percentile(np.concatenate(list(held_maps)), pct)) * gain

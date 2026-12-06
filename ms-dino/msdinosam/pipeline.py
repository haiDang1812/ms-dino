"""End-to-end pipeline — the object every experiment script drives.

One ``CategoryModel`` holds everything fitted on a category's defect-free
training images: one memory bank per scale, the per-scale (mu, sigma) used for
fusion, and the frozen threshold. Nothing in it ever sees a test image or a
label, which is what makes the calibration anchored rather than adaptive.

Two outputs, deliberately separated because the paper scores them differently:

    ``anomaly_map``   continuous, scored by AUPRO0.05
    ``predict_mask``  binary, scored by SegF1

Everything from the threshold onwards touches the mask only and leaves AUPRO
bit-identical — Table V relies on this.
"""
import os
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import binary_fill_holes

from . import config
from .backbone import load_backbone, resolve_layers
from .bank import build_bank
from .data import split_train
from .fusion import anomaly_map
from .postproc import (calibrate_threshold, gaussian_blur_module,
                       morphological_closing)
from .refine import sam_refine
from .scoring import score_grid


#: Everything that changes what ``fit_category`` produces. A bank on disk is
#: only valid for inference under an identical set, so ``infer`` refuses a
#: mismatch instead of silently scoring with the wrong memory.
#:
#: The post-processing constants are in here because the threshold is calibrated
#: through the full map pipeline: changing ``RULE_GAIN`` or ``GUIDED_EPS`` and
#: reusing a cached bank would keep a stale tau and quietly shift every mask.
COMPAT_KEYS = (
    'backbone', 'hf_id', 'layers', 'patch',
    'scales', 'overlap',
    'bank_size', 'cand_size', 'max_train', 'n_val', 'seed', 'amp',
    'canvas', 'smooth_k', 'smooth_sigma', 'guided_eps', 'rule_pct', 'rule_gain',
)

META_VERSION = 1


def _norm(value):
    """Canonical form, so a tuple from a fit compares equal to a list from JSON."""
    if isinstance(value, (list, tuple)):
        return [_norm(v) for v in value]
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, float):
        return round(float(value), 10)
    return value


def fit_meta(backbone, layers, scales=None, bank_size=None, cand_size=None,
             max_train=None, n_val=None, seed=0):
    """The identity of a bank built with these settings.

    Called twice with the same arguments: once by ``fit_category`` to stamp the
    file, once by the ``infer`` command to decide whether the file it found may
    be used.
    """
    scales = list(config.SCALES) if scales is None else list(scales)
    return {
        'meta_version': META_VERSION,
        'backbone': backbone.name,
        'hf_id': config.HF_ALIASES.get(backbone.name, backbone.name),
        'layers': list(layers),
        'patch': int(backbone.patch),
        'scales': [list(s) for s in scales],
        'overlap': int(config.OVERLAP),
        'bank_size': int(config.BANK_SIZE if bank_size is None else bank_size),
        'cand_size': int(config.CAND_SIZE if cand_size is None else cand_size),
        'max_train': int(config.MAX_TRAIN if max_train is None else max_train),
        'n_val': int(config.N_VAL if n_val is None else n_val),
        'seed': int(seed),
        'amp': bool(config.AMP),
        'canvas': int(config.CANVAS),
        'smooth_k': int(config.SMOOTH_K),
        'smooth_sigma': float(config.SMOOTH_SIGMA),
        'guided_eps': float(config.GUIDED_EPS),
        'rule_pct': float(config.RULE_PCT),
        'rule_gain': float(config.RULE_GAIN),
    }


def compare_meta(found, expected):
    """``[(key, expected, found)]`` for every incompatible field; empty if usable.

    A bank written before fingerprinting existed has no meta at all; that is
    reported as a single ``meta_version`` mismatch rather than silently passing.
    """
    if not found:
        return [('meta_version', META_VERSION, None)]
    return [(k, _norm(expected.get(k)), _norm(found.get(k)))
            for k in COMPAT_KEYS
            if _norm(found.get(k)) != _norm(expected.get(k))]


@dataclass
class CategoryModel:
    """Everything fitted on one category's normal training images."""

    banks: list
    stats: list                 # [(mu, sigma)] per scale, from held-out normals
    threshold: float
    scales: list = field(default_factory=lambda: list(config.SCALES))
    overlap: int = config.OVERLAP
    meta: dict = field(default_factory=dict)

    def save(self, path):
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        torch.save({'banks': [b.cpu() for b in self.banks],
                    'stats': self.stats,
                    'threshold': self.threshold,
                    'scales': self.scales,
                    'overlap': self.overlap,
                    'meta': self.meta}, path)

    @classmethod
    def load(cls, path, device):
        blob = torch.load(path, map_location='cpu')
        return cls(banks=[b.to(device) for b in blob['banks']],
                   stats=[(float(m), float(s)) for m, s in blob['stats']],
                   threshold=float(blob['threshold']),
                   scales=[tuple(s) for s in blob.get('scales', config.SCALES)],
                   overlap=int(blob.get('overlap', config.OVERLAP)),
                   meta=dict(blob.get('meta') or {}))

    def describe(self):
        """One-line provenance, for a log that has to be diffed later."""
        m = self.meta
        if not m:
            return 'bank without provenance (built before fingerprinting)'
        return (f"backbone={m.get('backbone')} layers={m.get('layers')} "
                f"scales={m.get('scales')} overlap={m.get('overlap')} "
                f"bank={m.get('bank_size')} seed={m.get('seed')} "
                f"amp={m.get('amp')} tau={self.threshold:.4f}")


class Pipeline:
    """Frozen encoder + SAM, shared across every category of a run."""

    def __init__(self, device='cuda:0', model=None, layers=None, sam=None,
                 enc_batch=None, load_sam_model=True):
        self.device = device
        self.backbone = load_backbone(model or config.DEFAULT_MODEL, device)
        self.layers = resolve_layers(self.backbone, layers)
        self.enc_batch = config.ENC_BATCH if enc_batch is None else enc_batch
        self.blur = gaussian_blur_module(device=device)
        self.sam = self.sam_processor = None
        if load_sam_model:
            from .refine import load_sam
            self.sam, self.sam_processor = load_sam(sam, device)

    # ---------------------------------------------------------------- fit
    def score_grids(self, pil, banks, scales=None):
        """One score grid per scale for one image."""
        scales = scales or list(config.SCALES)
        return [score_grid(self.backbone, pil, t, g * self.backbone.patch, g,
                           self.layers, self.enc_batch, banks[i], self.device)
                for i, (t, g) in enumerate(scales)]

    def fit_meta(self, scales=None, bank_size=None, cand_size=None,
                 max_train=None, n_val=None, seed=0):
        """The bank identity these settings would produce — without fitting.

        ``infer`` calls this to validate a bank it found on disk.
        """
        return fit_meta(self.backbone, self.layers, scales, bank_size,
                        cand_size, max_train, n_val, seed)

    def build_banks(self, root, scales=None, bank_size=None, cand_size=None,
                    max_train=None, n_val=None, seed=0, log=print):
        """Stage 1 of the fit: the memory banks, plus the held-out file list.

        Separate from ``fit_category`` only so a caller that already owns banks
        (the Table VI and VIII sweeps) can calibrate without rebuilding them.
        """
        scales = scales or list(config.SCALES)
        bank_size = config.BANK_SIZE if bank_size is None else bank_size
        cand_size = config.CAND_SIZE if cand_size is None else cand_size

        bank_imgs, held = split_train(root, max_train, n_val)
        if not bank_imgs:
            raise FileNotFoundError(f'no train/good images under {root}')
        if not held:
            raise RuntimeError(
                f'{root}: no held-out normals, so the threshold cannot be '
                f'calibrated. Lower --n_val or check the train/good folder.')

        log(f'  building banks from {len(bank_imgs)} train images '
            f'({len(held)} held out) ...')
        banks = [build_bank(self.backbone, bank_imgs, t, g * self.backbone.patch,
                            g, self.layers, self.enc_batch, cand_size,
                            bank_size, self.device, seed=seed)
                 for t, g in scales]
        return banks, bank_imgs, held

    def calibrate(self, banks, held, scales=None):
        """Stage 2 of the fit: ``(mu, sigma)`` per scale and the threshold.

        Reads held-out *normal* images only — never a test image, never a label.
        That is what makes tau a property of the category rather than of the
        image being scored.
        """
        scales = scales or list(config.SCALES)
        held_grids = [self.score_grids(Image.open(p), banks, scales) for p in held]

        stats = []
        for i in range(len(scales)):
            px = np.concatenate([g[i].ravel() for g in held_grids])
            stats.append((float(px.mean()), float(px.std()) + 1e-6))

        # tau = RULE_GAIN * P_RULE_PCT over the held-out maps, every 4th pixel.
        held_px = []
        for grids, path in zip(held_grids, held):
            amap, _ = anomaly_map(grids, stats, Image.open(path), self.blur,
                                  self.device, scales)
            held_px.append(amap.float().cpu().numpy().ravel()[::4])
            del amap
        return stats, calibrate_threshold(held_px)

    def fit_or_load(self, root, path, scales=None, bank_size=None,
                    cand_size=None, max_train=None, n_val=None, seed=0,
                    refit=False, log=print, tag=''):
        """Reuse the bank at ``path`` if it matches these settings, else fit.

        The single place a cached bank is admitted. Any field of ``COMPAT_KEYS``
        that differs forces a refit and is logged, so a stale cache can never
        quietly supply the memory for a run it was not built for.

        Returns ``(model, reused)``.
        """
        expected = self.fit_meta(scales, bank_size, cand_size, max_train,
                                 n_val, seed)
        if path and os.path.exists(path) and not refit:
            model = CategoryModel.load(path, self.device)
            drift = compare_meta(model.meta, expected)
            if not drift:
                log(f'{tag} reusing {path} — {model.describe()}')
                return model, True
            log(f'{tag} {path} does not match this configuration, refitting:')
            for key, want, got in drift:
                log(f'{tag}     {key}: on disk {got!r}, requested {want!r}')

        model = self.fit_category(root, scales, bank_size, cand_size,
                                  max_train, n_val, seed, log)
        if path:
            model.save(path)
            log(f'{tag} saved {path} — {model.describe()}')
        return model, False

    def fit_category(self, root, scales=None, bank_size=None, cand_size=None,
                     max_train=None, n_val=None, seed=0, log=print):
        """Build banks, fusion statistics and the threshold from normals only."""
        scales = scales or list(config.SCALES)
        started = time.time()

        banks, bank_imgs, held = self.build_banks(
            root, scales, bank_size, cand_size, max_train, n_val, seed, log)
        stats, threshold = self.calibrate(banks, held, scales)

        meta = self.fit_meta(scales, bank_size, cand_size, max_train, n_val, seed)
        meta.update({'n_bank_images': len(bank_imgs), 'n_held': len(held),
                     'fitted_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
                     'fit_seconds': round(time.time() - started, 1)})

        log(f'  banks {[b.shape[0] for b in banks]} threshold {threshold:.4f} '
            f'({time.time() - started:.0f}s)')
        return CategoryModel(banks=banks, stats=stats, threshold=threshold,
                             scales=list(scales), overlap=config.OVERLAP,
                             meta=meta)

    # ------------------------------------------------------------ predict
    def anomaly_map(self, pil, model):
        """Continuous map at native resolution. This is what AUPRO scores."""
        grids = self.score_grids(pil, model.banks, model.scales)
        return anomaly_map(grids, model.stats, pil, self.blur, self.device,
                           model.scales)

    def binarise(self, arr, radius, threshold, pil=None,
                 close=True, refine=True, fill=True):
        """Map -> binary mask. The stages are the columns of Table V.

        ``close``  morphological closing (measured slightly negative on average)
        ``refine`` SAM box-prompt refinement (+8.9 SegF1, not uniform)
        ``fill``   hole filling (+2.1 SegF1)
        """
        mask = arr > threshold
        if close:
            mask = morphological_closing(
                torch.from_numpy(mask).to(self.device),
                2 * radius + 1).cpu().numpy()
        mask = np.asarray(mask, bool)
        if refine:
            if self.sam is None:
                raise RuntimeError('SAM not loaded; construct with load_sam_model=True')
            mask = sam_refine(self.sam, self.sam_processor, pil, mask, self.device)
        if fill:
            mask = binary_fill_holes(mask)
        return np.asarray(mask, bool)

    def predict(self, pil, model, **binarise_kwargs):
        """Full forward pass -> ``(continuous_map, binary_mask)``."""
        amap, radius = self.anomaly_map(pil, model)
        arr = amap.float().cpu().numpy()
        del amap
        mask = self.binarise(arr, radius, model.threshold, pil, **binarise_kwargs)
        return arr, mask

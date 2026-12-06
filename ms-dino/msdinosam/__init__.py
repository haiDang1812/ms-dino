"""MS-DINO-SAM — training-free multi-scale anomaly segmentation.

Frozen DINOv3 patch features from overlapping windows at two scales, one coreset
memory bank per scale, max-z fusion, guided filtering, and prompt-based mask
refinement, applied with one configuration to every category.

    from msdinosam import Pipeline

    pipe = Pipeline(device='cuda:0')
    model = pipe.fit_category('/data/mvtec_ad_2/can')      # normals only
    amap, mask = pipe.predict(Image.open(test_path), model)

``amap`` is the continuous map scored by AUPRO0.05; ``mask`` is the binary mask
scored by SegF1. Frozen constants live in ``msdinosam.config`` — read its
docstring before changing any of them.
"""
from . import config
from .backbone import Backbone, load_backbone, resolve_layers, to_tensor
from .bank import build_bank, coreset, subsample
from .data import (capture_condition, default_test_split,
                   discover_categories, find_test_split, list_images,
                   load_mask, resize_mask, split_train)
from .fusion import anomaly_map, fine_grid_side, fuse_max_z, upsample_grid
from .metrics import (aupro05, best_f1_from_histogram, compute_pro_inflated,
                      compute_pro_with_limit, f1_max, pooled_f1, standard_suite,
                      tpfpfn, SUITE_KEYS)
from .pipeline import (COMPAT_KEYS, CategoryModel, Pipeline,
                       compare_meta, fit_meta)
from .postproc import (calibrate_threshold, gaussian_blur_module, guided_filter,
                       load_gray, morphological_closing, to_native)
from .refine import component_boxes, contrast, load_sam, sam_refine
from .scoring import nn_distance, score_all_scales, score_grid
from .windowing import (n_windows_per_side, patch_tokens_per_image,
                        window_crops, window_feats)

__version__ = '1.0.0'

__all__ = [
    'config', 'Pipeline', 'CategoryModel',
    # bank provenance — the guard that makes fit/infer separable
    'fit_meta', 'compare_meta', 'COMPAT_KEYS',
    # backbone
    'Backbone', 'load_backbone', 'resolve_layers', 'to_tensor',
    # windowing
    'window_crops', 'window_feats', 'n_windows_per_side',
    'patch_tokens_per_image',
    # bank + scoring
    'subsample', 'coreset', 'build_bank', 'nn_distance', 'score_grid',
    'score_all_scales',
    # fusion + post-processing
    'upsample_grid', 'fuse_max_z', 'anomaly_map', 'fine_grid_side',
    'gaussian_blur_module', 'guided_filter', 'to_native',
    'morphological_closing', 'load_gray', 'calibrate_threshold',
    # refinement
    'sam_refine', 'component_boxes', 'load_sam', 'contrast',
    # metrics
    'compute_pro_with_limit', 'compute_pro_inflated', 'aupro05', 'f1_max',
    'tpfpfn', 'pooled_f1', 'best_f1_from_histogram', 'standard_suite',
    'SUITE_KEYS',
    # data
    'list_images', 'find_test_split', 'default_test_split', 'split_train',
    'capture_condition',
    'load_mask', 'resize_mask', 'discover_categories',
]

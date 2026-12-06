"""Prompt-based mask refinement — paper §III-D.

Connected components of the thresholded map supply bounding-box prompts to SAM;
the highest-confidence mask per prompt is kept. This stage touches the binary
mask only and leaves AUPRO unchanged.

It is not a uniform gain (Table V): worth +51.7 SegF1 on ``fabric``, whose map
only lights up the perimeter of a patch, but -7.5 on ``rice``, where a box
around a cluster of grains swallows a large normal region.
"""
import numpy as np
import torch
from scipy.ndimage import label as cc_label, find_objects

from . import config


def component_boxes(seed, min_area=None, max_prompts=None):
    """Thresholded mask -> box prompts [x0, y0, x1, y1], largest first.

    Returns at most ``max_prompts`` boxes; components below ``min_area`` are
    dropped rather than prompted, since a box around a few pixels makes SAM
    segment whatever object contains them.
    """
    min_area = config.MIN_AREA if min_area is None else min_area
    max_prompts = config.MAX_PROMPTS if max_prompts is None else max_prompts

    labels, n_comp = cc_label(seed)
    if n_comp == 0:
        return []
    areas = np.bincount(labels.ravel(), minlength=n_comp + 1)
    areas[0] = 0
    order = [int(i) for i in np.argsort(-areas) if areas[i] >= min_area][:max_prompts]
    if not order:
        return []

    slices = find_objects(labels)
    boxes = []
    for i in order:
        sl = slices[i - 1]
        if sl is not None:
            boxes.append([float(sl[1].start), float(sl[0].start),
                          float(sl[1].stop), float(sl[0].stop)])
    return boxes


def sam_refine(sam, processor, pil, seed, device,
               min_area=None, max_prompts=None, max_area_frac=None):
    """Box-prompt SAM from ``seed`` components; union of accepted masks.

    A returned mask covering more than ``max_area_frac`` of the image is
    discarded — that is SAM having segmented the whole object rather than the
    defect on it.
    """
    max_area_frac = config.MAX_AREA_FRAC if max_area_frac is None else max_area_frac
    height, width = seed.shape

    boxes = component_boxes(seed, min_area, max_prompts)
    if not boxes:
        return np.zeros_like(seed)

    cap = max_area_frac * height * width
    refined = np.zeros_like(seed)
    with torch.no_grad():
        inputs = processor(pil.convert('RGB'), input_boxes=[boxes],
                           return_tensors='pt').to(device)
        outputs = sam(**inputs, multimask_output=True)
        masks = processor.image_processor.post_process_masks(
            outputs.pred_masks.cpu(), inputs['original_sizes'].cpu(),
            inputs['reshaped_input_sizes'].cpu())[0]
        iou = outputs.iou_scores.cpu()[0]
        for j in range(masks.shape[0]):
            best = masks[j, int(torch.argmax(iou[j]))].numpy()
            if best.sum() <= cap:
                refined |= best
    if device.startswith('cuda'):
        torch.cuda.empty_cache()
    return refined


def load_sam(name=None, device='cuda:0'):
    """Returns ``(model, processor)``; ``sam-vit-base`` for every category."""
    from transformers import SamModel, SamProcessor
    name = config.DEFAULT_SAM if name is None else name
    return (SamModel.from_pretrained(name).to(device).eval(),
            SamProcessor.from_pretrained(name))


def contrast(m, mask, r):
    """Mean score inside ``mask`` minus mean on a dilated ring around it.

    Used by the figure script to rank candidate regions; not part of the scored
    pipeline.
    """
    if mask.sum() < 16:
        return -1e9
    d = mask.copy()
    for _ in range(max(1, r)):
        d[1:, :] |= d[:-1, :]
        d[:-1, :] |= d[1:, :]
        d[:, 1:] |= d[:, :-1]
        d[:, :-1] |= d[:, 1:]
    ring = d & ~mask
    if ring.sum() < 16:
        return -1e9
    return float(m[mask].mean() - m[ring].mean())

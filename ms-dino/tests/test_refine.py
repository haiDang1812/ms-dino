"""Prompt construction for SAM — the stage paper §III-D caps and filters.

SAM itself is not exercised here (it needs weights and a GPU); what is tested is
the prompt selection around it, which is where the paper's constants live.
"""
import numpy as np

from msdinosam import config
from msdinosam.refine import component_boxes, contrast


def _mask_with_squares(sizes, canvas=200):
    """Place disjoint squares of the given side lengths."""
    mask = np.zeros((canvas, canvas), bool)
    x = 2
    for side in sizes:
        mask[2:2 + side, x:x + side] = True
        x += side + 5
    return mask


def test_small_components_are_dropped():
    """Below MIN_AREA = 400 px a box makes SAM segment the whole object."""
    mask = _mask_with_squares([10])          # 100 px, under the floor
    assert component_boxes(mask) == []


def test_component_above_the_floor_becomes_a_prompt():
    mask = _mask_with_squares([25])          # 625 px, over the floor
    boxes = component_boxes(mask)
    assert len(boxes) == 1
    x0, y0, x1, y1 = boxes[0]
    assert (x1 - x0, y1 - y0) == (25, 25)


def test_prompts_are_capped_at_max_prompts():
    """An image with many components must not flood SAM."""
    mask = _mask_with_squares([21] * 12, canvas=400)
    boxes = component_boxes(mask)
    assert len(boxes) == config.MAX_PROMPTS == 8


def test_prompts_are_ordered_largest_first():
    """The cap keeps the largest components, not the first ones found."""
    mask = _mask_with_squares([21, 40, 30], canvas=300)
    boxes = component_boxes(mask)
    areas = [(x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in boxes]
    assert areas == sorted(areas, reverse=True)


def test_empty_mask_yields_no_prompts():
    assert component_boxes(np.zeros((64, 64), bool)) == []


def test_box_is_in_xyxy_order():
    """The processor expects [x0, y0, x1, y1], not row/column order."""
    mask = np.zeros((200, 300), bool)
    mask[10:40, 100:160] = True              # rows 10-40, cols 100-160
    x0, y0, x1, y1 = component_boxes(mask)[0]
    assert (x0, x1) == (100.0, 160.0)
    assert (y0, y1) == (10.0, 40.0)


def test_custom_min_area_overrides_the_default():
    mask = _mask_with_squares([10])
    assert component_boxes(mask, min_area=50) != []


def test_contrast_is_positive_for_a_real_response():
    """Score high inside the mask, low on the surrounding ring."""
    amap = np.zeros((64, 64), np.float32)
    amap[20:40, 20:40] = 1.0
    mask = np.zeros((64, 64), bool)
    mask[20:40, 20:40] = True
    assert contrast(amap, mask, r=3) > 0


def test_contrast_rejects_a_tiny_mask():
    """Too few pixels to estimate either mean — refuse rather than guess."""
    mask = np.zeros((64, 64), bool)
    mask[0:2, 0:2] = True
    assert contrast(np.zeros((64, 64), np.float32), mask, r=2) == -1e9

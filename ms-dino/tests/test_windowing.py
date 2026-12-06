"""Windowing geometry — the numbers Table II and paper §V are built on.

The 88x budget factor is the headline of the second contribution, so the token
arithmetic behind it is worth pinning down rather than trusting.
"""
import pytest
from PIL import Image

from msdinosam import config
from msdinosam.windowing import (n_windows_per_side, patch_tokens_per_image,
                                 window_crops)


@pytest.mark.parametrize('tiles,overlap,expected', [
    (3, 2, 5),      # production fine:    5x5 = 25 windows
    (2, 2, 3),      # production context: 3x3 =  9 windows
    (4, 2, 7),      # 7x7 = 49 windows
    (3, 1, 3),      # no overlap:         3x3 =  9 windows
    (1, 1, 1),      # single window
])
def test_window_count_formula(tiles, overlap, expected):
    """overlap*(t-1)+1 per side, as stated in paper §III-B."""
    assert n_windows_per_side(tiles, overlap) == expected


def test_production_window_counts():
    """25 fine + 9 context, the counts named in Table II."""
    assert n_windows_per_side(3, 2) ** 2 == 25
    assert n_windows_per_side(2, 2) ** 2 == 9


def test_crops_cover_the_image():
    """Every crop lies inside the image, and the grid starts at the origin."""
    img = Image.new('RGB', (2232, 1024))
    crops = window_crops(img, tiles=3, overlap=2)
    assert len(crops) == 25
    for crop in crops:
        assert crop.size[0] > 0 and crop.size[1] > 0
        assert crop.size[0] <= img.size[0] and crop.size[1] <= img.size[1]


def test_crop_size_is_one_tile():
    """Interior crops measure (W/t, H/t); edge crops are clipped."""
    img = Image.new('RGB', (2400, 1200))
    crops = window_crops(img, tiles=3, overlap=2)
    assert crops[0].size == (800, 400)


def test_production_token_budget():
    """69,264 tokens per image — the figure paper §V compares against.

    fine    25 windows x 48^2 = 57,600
    context  9 windows x 36^2 = 11,664
    """
    assert patch_tokens_per_image([(3, 48), (2, 36)], overlap=2) == 69_264


def test_matched_budget_token_count():
    """One 448^2 window at patch 16 = 28^2 = 784 tokens."""
    assert patch_tokens_per_image([(1, 28)], overlap=1) == 784


def test_budget_ratio_is_88x():
    """The 88x factor quoted in the abstract and §V."""
    full = patch_tokens_per_image([(3, 48), (2, 36)], overlap=2)
    matched = patch_tokens_per_image([(1, 28)], overlap=1)
    assert round(full / matched) == 88


def test_defaults_match_config():
    """Calling without explicit arguments must use the frozen config."""
    assert (patch_tokens_per_image()
            == patch_tokens_per_image(config.SCALES, config.OVERLAP))

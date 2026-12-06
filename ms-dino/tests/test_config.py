"""The frozen constants must match the paper.

These are not style checks. Every value here appears as a number in the paper or
in the archived submission log, so a silent edit would make the code and the
published result disagree. If one of these fails, either the paper is wrong or
the configuration drifted — find out which before changing the test.
"""
import pytest

from msdinosam import config


def test_threshold_rule():
    """Paper §III-D: tau = 1.15 * P95 of held-out normal pixel scores."""
    assert config.RULE_PCT == 95.0
    assert config.RULE_GAIN == 1.15


def test_scales_and_overlap():
    """Table II: fine (3,48) and context (2,36), stride half a crop."""
    assert config.SCALES == [(3, 48), (2, 36)]
    assert config.OVERLAP == 2


def test_bank_sizes():
    """Paper §III-C: 200k candidates reduced to a 50k bank from 200 images."""
    assert config.CAND_SIZE == 200_000
    assert config.BANK_SIZE == 50_000
    assert config.MAX_TRAIN == 200
    assert config.N_VAL == 16
    assert config.CORESET_DPROJ == 128


def test_refinement_limits():
    """Paper §III-D: area >= 400 px, 8 largest prompts, discard above 35%."""
    assert config.MIN_AREA == 400
    assert config.MAX_PROMPTS == 8
    assert config.MAX_AREA_FRAC == 0.35


def test_layer_band():
    """Paper §III-A: eight layers averaged, not one selected."""
    assert len(config.DEFAULT_LAYERS) == 8


def test_smoothing_is_effectively_a_box_filter():
    """The Gaussian is sigma=4 truncated at +/-2 px, i.e. a 5x5 box filter.

    Stated in the paper as a footnote because the parameterisation is
    misleading: the operative quantity is kernel width relative to the 256^2
    canvas, not sigma.
    """
    assert config.SMOOTH_K == 5
    assert config.SMOOTH_SIGMA == 4.0
    assert config.CANVAS == 256


def test_eight_categories():
    assert len(config.CATEGORIES) == 8
    assert config.CATEGORIES == sorted(config.CATEGORIES)


@pytest.mark.parametrize('limit,expected', [
    (config.FPR_LIMIT_AD2, 0.05),
    (config.FPR_LIMIT_CLASSIC, 0.30),
])
def test_integration_limits(limit, expected):
    """AD 2 uses the benchmark 0.05 limit; the classical literature uses 0.30."""
    assert limit == expected


def test_evaluation_resolutions():
    """Each table names its own resolution; these are the two used."""
    assert config.EVAL_RES_AD2 == 512
    assert config.EVAL_RES_CLASSIC == 256

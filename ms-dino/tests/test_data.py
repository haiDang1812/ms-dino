"""Dataset layout handling.

One code path serves both layouts because the transfer experiment of paper §V
runs the identical pipeline on MVTec AD 2, VisA and MVTec AD without changing a
hyper-parameter — the split discovery has to absorb the difference instead.
"""
import os

import numpy as np
import pytest

from msdinosam import config
from msdinosam.data import (capture_condition, default_test_split, load_mask,
                            resize_mask, split_train)


# MVTec AD 2 names its test images ``<index>_<condition>.png``, so everything
# after the first underscore is the condition. That pattern is not guessed: the
# original scripts parsed it with the identical ``split('_', 1)[1]``
# (``eval_paper.py:150`` for SegF1 and ``:170`` for AUPRO) and the archived
# ``docs/logs/paper_eval_v2/aupro_by_cond.txt`` came out with exactly the six
# clean condition names below. The dataset is not on this machine, so the
# pattern is inferred from those two facts rather than observed directly.
@pytest.mark.parametrize('name,expected', [
    ('000_regular.png', 'regular'),
    ('013_overexposed.png', 'overexposed'),
    ('007_underexposed.png', 'underexposed'),
    ('021_shift_1.png', 'shift_1'),
    ('004_shift_3.png', 'shift_3'),
    ('/data/can/test_public/bad/042_shift_2.png', 'shift_2'),
    ('noUnderscore.png', 'unknown'),
])
def test_capture_condition_parsing(name, expected):
    """Table VII partitions test_public on exactly this."""
    assert capture_condition(name) == expected


def test_capture_condition_covers_every_column_of_table_vii():
    names = [f'{i:03d}_{c}.png' for i, c in enumerate(config.CONDITIONS)]
    assert [capture_condition(n) for n in names] == list(config.CONDITIONS)


def test_capture_condition_keeps_the_raw_suffix_when_it_is_unexpected():
    """Faithful to the original parse, which does not validate.

    An unknown value is harmless because every consumer filters against
    ``config.CONDITIONS`` — an unexpected key is dropped from the table rather
    than silently becoming its own column.
    """
    assert capture_condition('can_regular_001.png') == 'regular_001'
    assert 'regular_001' not in config.CONDITIONS


def test_split_train_holds_out_the_tail(tmp_path):
    """Bank images and held-out normals must not overlap.

    That separation is what makes the threshold anchored to data the bank has
    not memorised, rather than adaptive to the image being scored.
    """
    good = tmp_path / 'train' / 'good'
    good.mkdir(parents=True)
    for i in range(50):
        (good / f'{i:03d}.png').write_bytes(b'')

    bank, held = split_train(str(tmp_path), max_train=200, n_val=16)
    assert len(held) == 16
    assert len(bank) == 34
    assert not set(bank) & set(held)


def test_split_train_caps_at_max_train(tmp_path):
    good = tmp_path / 'train' / 'good'
    good.mkdir(parents=True)
    for i in range(300):
        (good / f'{i:03d}.png').write_bytes(b'')

    bank, held = split_train(str(tmp_path), max_train=200, n_val=16)
    assert len(bank) == 200
    assert len(held) == 16
    assert not set(bank) & set(held)


def test_split_train_on_a_small_category(tmp_path):
    """sheet_metal has 137 train images — fewer than max_train.

    A fixed slice like tr[200:212] returns an empty held-out set here, which
    makes the percentile that sets tau operate on an empty array and crash.
    """
    good = tmp_path / 'train' / 'good'
    good.mkdir(parents=True)
    for i in range(137):
        (good / f'{i:03d}.png').write_bytes(b'')

    bank, held = split_train(str(tmp_path), max_train=200, n_val=16)
    assert len(held) == 16
    assert len(bank) == 121


def test_load_mask_returns_zeros_when_absent():
    """Defect-free images have no ground-truth file, but still need a mask."""
    out = load_mask(None, (8, 8))
    assert out.shape == (8, 8)
    assert out.dtype == bool
    assert not out.any()


def test_resize_mask_keeps_a_region():
    mask = np.zeros((256, 256), bool)
    mask[64:192, 64:192] = True
    small = resize_mask(mask, 64)
    assert small.shape == (64, 64)
    assert small.any()


def test_default_test_split_prefers_the_ad2_layout(tmp_path):
    """MVTec AD 2 keeps the labelled split in test_public."""
    (tmp_path / 'test_public' / 'bad').mkdir(parents=True)
    (tmp_path / 'test').mkdir()
    assert default_test_split(str(tmp_path)) == 'test_public'


def test_default_test_split_handles_the_classic_layout(tmp_path):
    (tmp_path / 'test' / 'bad').mkdir(parents=True)
    assert default_test_split(str(tmp_path)) == 'test'


def test_default_test_split_returns_a_name_not_paths(tmp_path):
    """The regression this exists for.

    ``infer`` joins the result onto the category root, so returning the
    ``(bad, good, gt_for)`` tuple of ``find_test_split`` raised TypeError on
    every default invocation.
    """
    (tmp_path / 'test_public').mkdir()
    out = default_test_split(str(tmp_path))
    assert isinstance(out, str)
    assert os.path.join(str(tmp_path), out).endswith('test_public')


def test_default_test_split_refuses_to_guess_a_private_split(tmp_path):
    """test_private has no ground truth, so it is never a silent default."""
    (tmp_path / 'test_private').mkdir()
    with pytest.raises(FileNotFoundError) as caught:
        default_test_split(str(tmp_path))
    assert '--splits' in str(caught.value)

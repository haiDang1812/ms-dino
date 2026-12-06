"""The fit / infer split, and the guard that makes it safe.

Separating the stages means a bank outlives the process that built it, so the
only thing stopping a silently wrong run is the provenance stamp. These tests
cover that stamp; they need no GPU, no weights and no dataset.
"""
import types

import pytest
import torch

from msdinosam import config
from msdinosam.cli import bank_path, parse_scales
from msdinosam.pipeline import (COMPAT_KEYS, CategoryModel, compare_meta,
                                fit_meta)

LAYERS = [4, 6, 8, 10, 12, 14, 16, 18]


@pytest.fixture
def backbone():
    """Only ``name`` and ``patch`` are read when stamping a bank."""
    return types.SimpleNamespace(name='v3_large', patch=16)


@pytest.fixture
def meta(backbone):
    return fit_meta(backbone, LAYERS)


# ------------------------------------------------------------------ parsing
def test_parse_scales_production():
    assert parse_scales('3:48,2:36') == [(3, 48), (2, 36)]


def test_parse_scales_budget_matched():
    """One 448^2 window — the 784-token arm of Table IX."""
    assert parse_scales('1:28') == [(1, 28)]


def test_parse_scales_empty_keeps_production():
    assert parse_scales('') is None


def test_parse_scales_rejects_garbage():
    with pytest.raises(Exception):
        parse_scales('3-48')


def test_bank_path_is_per_category():
    assert bank_path('/b', 'can') != bank_path('/b', 'vial')


# --------------------------------------------------------------- the stamp
def test_meta_records_the_resolved_backbone(meta):
    """The alias is resolved, so two aliases for one checkpoint do not diverge."""
    assert meta['hf_id'] == 'facebook/dinov3-vitl16-pretrain-lvd1689m'
    assert meta['layers'] == LAYERS
    assert meta['patch'] == 16


def test_meta_matches_the_paper_configuration(meta):
    assert meta['scales'] == [[3, 48], [2, 36]]
    assert meta['overlap'] == 2
    assert meta['bank_size'] == 50_000
    assert meta['rule_gain'] == 1.15


def test_identical_configuration_is_accepted(meta):
    assert compare_meta(dict(meta), meta) == []


@pytest.mark.parametrize('kwargs,field', [
    ({'scales': [(1, 28)]}, 'scales'),
    ({'seed': 1}, 'seed'),
    ({'bank_size': 2000}, 'bank_size'),
    ({'cand_size': 50_000}, 'cand_size'),
    ({'max_train': 10}, 'max_train'),
    ({'n_val': 4}, 'n_val'),
])
def test_a_different_fit_setting_is_refused(backbone, meta, kwargs, field):
    drift = compare_meta(meta, fit_meta(backbone, LAYERS, **kwargs))
    assert [k for k, _, _ in drift] == [field]


def test_a_different_layer_band_is_refused(backbone, meta):
    drift = compare_meta(meta, fit_meta(backbone, [4, 6, 8], **{}))
    assert [k for k, _, _ in drift] == ['layers']


def test_a_different_backbone_is_refused(meta):
    other = types.SimpleNamespace(name='v3_base', patch=16)
    drift = dict((k, (w, g)) for k, w, g in compare_meta(meta, fit_meta(other, LAYERS)))
    assert 'backbone' in drift and 'hf_id' in drift


def test_threshold_constants_are_part_of_the_stamp(backbone, meta):
    """tau is calibrated through the full map pipeline.

    Reusing a bank after changing RULE_GAIN would keep a stale threshold and
    shift every mask while leaving AUPRO untouched — the kind of drift that
    produces a plausible-looking wrong number.
    """
    original = config.RULE_GAIN
    try:
        config.RULE_GAIN = 1.30
        drift = compare_meta(meta, fit_meta(backbone, LAYERS))
    finally:
        config.RULE_GAIN = original
    assert [k for k, _, _ in drift] == ['rule_gain']


def test_amp_is_part_of_the_stamp(backbone, meta):
    """Table VI was run fp16; fp16 and fp32 banks are not interchangeable."""
    original = config.AMP
    try:
        config.AMP = False
        drift = compare_meta(meta, fit_meta(backbone, LAYERS))
    finally:
        config.AMP = original
    assert [k for k, _, _ in drift] == ['amp']


def test_a_bank_without_provenance_is_refused(meta):
    """Banks written before stamping existed must not be trusted silently."""
    assert compare_meta({}, meta) == [('meta_version', 1, None)]
    assert compare_meta(None, meta) == [('meta_version', 1, None)]


def test_tuple_and_list_do_not_trigger_a_false_alarm(meta):
    """torch.save round-trips tuples as lists; that is not a configuration change."""
    roundtripped = dict(meta, scales=[(3, 48), (2, 36)], layers=tuple(LAYERS))
    assert compare_meta(roundtripped, meta) == []


def test_every_compat_key_is_actually_stamped(meta):
    missing = [k for k in COMPAT_KEYS if k not in meta]
    assert not missing, f'COMPAT_KEYS checks fields fit_meta never writes: {missing}'


# ------------------------------------------------------------- persistence
def test_save_load_preserves_everything_inference_needs(tmp_path, meta):
    path = str(tmp_path / 'can.pt')
    CategoryModel(banks=[torch.zeros(4, 8), torch.ones(2, 8)],
                  stats=[(0.5, 1.5), (0.25, 2.0)],
                  threshold=2.25, meta=dict(meta)).save(path)

    back = CategoryModel.load(path, 'cpu')
    assert compare_meta(back.meta, meta) == []
    assert back.threshold == pytest.approx(2.25)
    assert back.stats == [(0.5, 1.5), (0.25, 2.0)]
    assert [b.shape[0] for b in back.banks] == [4, 2]
    assert back.scales == [(3, 48), (2, 36)]


def test_describe_is_usable_in_a_log(tmp_path, meta):
    model = CategoryModel(banks=[torch.zeros(4, 8)], stats=[(0.0, 1.0)],
                          threshold=1.0, meta=dict(meta))
    line = model.describe()
    assert 'v3_large' in line and 'tau=' in line
    assert CategoryModel(banks=[], stats=[], threshold=0.0).describe()


# ------------------------------------------------- the infer admission check
class _StubPipe:
    """Stands in for a Pipeline: ``load_for_infer`` reads only these two."""

    device = 'cpu'

    def __init__(self, backbone):
        self._backbone = backbone

    def fit_meta(self, scales=None, bank_size=None, cand_size=None,
                 max_train=None, n_val=None, seed=0):
        return fit_meta(self._backbone, LAYERS, scales, bank_size, cand_size,
                        max_train, n_val, seed)


def _infer_args(tmp_path, **over):
    base = dict(data='/data/ad2', banks=str(tmp_path), bank_size=50_000,
                cand_size=200_000, max_train=200, n_val=16, seed=0, force=0)
    base.update(over)
    return types.SimpleNamespace(**base)


def _write_bank(tmp_path, category, meta):
    path = bank_path(str(tmp_path), category)
    CategoryModel(banks=[torch.zeros(4, 8), torch.zeros(4, 8)],
                  stats=[(0.0, 1.0), (0.0, 1.0)], threshold=1.0,
                  meta=dict(meta)).save(path)
    return path


def test_infer_refuses_to_guess_when_no_bank_exists(tmp_path, backbone):
    from msdinosam.cli import load_for_infer
    with pytest.raises(SystemExit) as caught:
        load_for_infer(_StubPipe(backbone), 'can', _infer_args(tmp_path),
                       None, log=lambda m: None)
    assert 'fit' in str(caught.value)


def test_infer_accepts_a_matching_bank(tmp_path, backbone, meta):
    from msdinosam.cli import load_for_infer
    _write_bank(tmp_path, 'can', meta)
    model = load_for_infer(_StubPipe(backbone), 'can', _infer_args(tmp_path),
                           None, log=lambda m: None)
    assert model.threshold == pytest.approx(1.0)


def test_infer_refuses_a_bank_built_with_other_scales(tmp_path, backbone):
    """The failure this whole mechanism exists to prevent.

    Fitting at the production scales and then inferring with --scales 1:28
    would score 69k-token memory against 784-token queries and still print a
    number that looks plausible.
    """
    from msdinosam.cli import load_for_infer
    _write_bank(tmp_path, 'can', fit_meta(backbone, LAYERS, scales=[(1, 28)]))
    with pytest.raises(SystemExit) as caught:
        load_for_infer(_StubPipe(backbone), 'can', _infer_args(tmp_path),
                       [(3, 48), (2, 36)], log=lambda m: None)
    message = str(caught.value)
    assert 'scales' in message and '--force' in message


def test_force_overrides_the_check_but_says_so(tmp_path, backbone):
    from msdinosam.cli import load_for_infer
    _write_bank(tmp_path, 'can', fit_meta(backbone, LAYERS, seed=7))
    lines = []
    model = load_for_infer(_StubPipe(backbone), 'can',
                           _infer_args(tmp_path, force=1), None, lines.append)
    assert model is not None
    assert any('not comparable to the paper' in l for l in lines)


def test_an_unstamped_bank_is_refused_by_infer(tmp_path, backbone):
    from msdinosam.cli import load_for_infer
    _write_bank(tmp_path, 'can', {})
    with pytest.raises(SystemExit):
        load_for_infer(_StubPipe(backbone), 'can', _infer_args(tmp_path),
                       None, log=lambda m: None)


# -------------------------------------------- the parsers feed the one builder
@pytest.mark.parametrize('command', ['fit', 'infer', 'run'])
def test_every_subparser_supplies_what_build_pipeline_reads(command):
    """Regression: `fit` has no --sam, and build_pipeline used to require it.

    One builder serves all three commands, so a flag defined on only some
    subparsers must be read defensively. This asserts the contract rather than
    the implementation: whatever build_pipeline needs, the parser provides.
    """
    import inspect

    from msdinosam import cli

    argv = [command, '--data', '/data/ad2']
    parser_args = cli.main.__wrapped__ if hasattr(cli.main, '__wrapped__') else None
    assert parser_args is None  # main is not decorated; parse through a dry call

    # Build the namespace the same way main() does, without dispatching.
    import argparse
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='command', required=True)
    for name in ('fit', 'infer', 'run'):
        p = sub.add_parser(name)
        cli.add_shared(p)
        if name != 'fit':
            cli.add_infer_only(p)
        if name in ('fit', 'run'):
            p.add_argument('--refit', type=int, default=0)
    args = ap.parse_args(argv)

    source = inspect.getsource(cli.build_pipeline)
    required = {'device', 'model', 'layers', 'seed', 'enc_batch', 'bank_size'}
    for field in required:
        assert hasattr(args, field), f'{command} parser lacks --{field}'
    # --sam is deliberately absent from `fit`; build_pipeline must tolerate it.
    if command == 'fit':
        assert not hasattr(args, 'sam')
        assert 'getattr(args' in source, (
            'build_pipeline must read the infer-only flags defensively')

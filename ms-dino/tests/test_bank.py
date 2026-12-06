"""Coreset selection and the determinism the seed-variance experiment needs."""
import numpy as np
import pytest
import torch

from msdinosam import config
from msdinosam.bank import coreset, subsample


def _cloud(n=400, dim=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, dim, generator=g)


def test_coreset_returns_the_requested_size():
    out = coreset(_cloud(), 50, 'cpu')
    assert out.shape == (50, 64)


def test_coreset_returns_rows_of_the_input():
    cand = _cloud(200, 16)
    out = coreset(cand, 20, 'cpu')
    for row in out:
        assert (cand == row).all(dim=1).any()


def test_coreset_is_a_noop_when_the_pool_is_small_enough():
    """Categories with few training images must not be silently truncated."""
    cand = _cloud(30, 8)
    out = coreset(cand, 50, 'cpu')
    assert out.shape == cand.shape
    assert torch.equal(out, cand)


def test_coreset_is_deterministic_for_a_given_seed():
    """Table VI and the seed-variance runs both depend on this."""
    cand = _cloud(300, 32)
    a = coreset(cand, 40, 'cpu', seed=7)
    b = coreset(cand, 40, 'cpu', seed=7)
    assert torch.equal(a, b)


def test_different_seeds_select_different_points():
    """If they did not, the measured seed variance would be meaningless."""
    cand = _cloud(300, 32)
    a = coreset(cand, 40, 'cpu', seed=0)
    b = coreset(cand, 40, 'cpu', seed=1)
    assert not torch.equal(a, b)


def test_coreset_spreads_out_more_than_random_choice():
    """Greedy k-center maximises the minimum pairwise distance.

    The property Table VI leans on: a 10k coreset covers the manifold about as
    well as a 50k one, which is why bank size is inert.
    """
    g = torch.Generator().manual_seed(0)
    cand = torch.randn(500, 8, generator=g)
    picked = coreset(cand, 30, 'cpu', seed=0)
    random_pick = cand[torch.randperm(500, generator=g)[:30]]

    def min_pairwise(x):
        d = torch.cdist(x, x)
        d.fill_diagonal_(float('inf'))
        return d.min().item()

    assert min_pairwise(picked) > min_pairwise(random_pick)


def test_default_projection_dim_is_the_frozen_one():
    assert config.CORESET_DPROJ == 128


def test_subsample_is_deterministic_and_bounded():
    flat = _cloud(500, 4)
    a = subsample(flat, 100, seed=3)
    b = subsample(flat, 100, seed=3)
    assert a.shape[0] == 100
    assert torch.equal(a, b)


def test_subsample_returns_everything_when_asked_for_more():
    flat = _cloud(20, 4)
    assert torch.equal(subsample(flat, 100), flat)

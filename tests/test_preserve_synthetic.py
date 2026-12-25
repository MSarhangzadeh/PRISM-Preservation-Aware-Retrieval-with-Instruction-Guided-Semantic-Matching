"""Synthetic controlled cases for preservation verification and reranking invariants."""
import torch
import torch.nn.functional as F

from prism.localization.masks import coverage, random_blob_mask
from prism.verification.preserve import grid_distance, match_scores, patch_sim, preservation

P, D = 256, 32
DIST = grid_distance("cpu")


def _img(seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return F.normalize(torch.randn(P, D, generator=g), dim=-1)


def _score(R, C, mask_r=None, mask_c=None, strategy="local", symmetric=True, keep_min=0.3, fg=None):
    fg = torch.ones(P) if fg is None else fg
    S = patch_sim(R[None], C[None, None])
    a, b = match_scores(S, fg[None], fg[None, None], strategy, DIST)
    mr = None if mask_r is None else mask_r[None]
    mc = None if mask_c is None else mask_c[None, None]
    s, deg = preservation(a, b, fg[None], fg[None, None], mr, mc, symmetric=symmetric, keep_min=keep_min)
    return float(s[0, 0]), bool(deg[0, 0])


def _region(rows: slice, cols: slice) -> torch.Tensor:
    m = torch.zeros(16, 16)
    m[rows, cols] = 1
    return m.flatten()


def test_identical_images_score_one():
    R = _img(0)
    for strat in ["aligned", "nn", "local", "mnn"]:
        s, _ = _score(R, R.clone(), strategy=strat)
        assert s > 0.99, strat


def test_change_inside_mask_does_not_reduce_score():
    R = _img(0)
    region = _region(slice(0, 4), slice(0, 16))  # top 4 rows = the edited region
    C = R.clone()
    C[region.bool()] = _img(1)[region.bool()]  # edit happens INSIDE the mask
    s_masked, _ = _score(R, C, mask_r=region, mask_c=region)
    s_unmasked, _ = _score(R, C)
    assert s_masked > 0.99
    assert s_unmasked < s_masked - 0.05


def test_change_outside_mask_reduces_score():
    R = _img(0)
    mask = _region(slice(0, 4), slice(0, 16))
    other = _region(slice(8, 12), slice(0, 16))
    C = R.clone()
    C[other.bool()] = _img(2)[other.bool()]  # edit OUTSIDE the mask -> preservation violated
    s, _ = _score(R, C, mask_r=mask, mask_c=mask)
    assert s < 0.9


def test_small_shift_tolerated_by_local_not_aligned():
    R = _img(0).view(16, 16, D)
    C = torch.roll(R, shifts=1, dims=1).reshape(P, D)  # 1-patch horizontal shift (wrap-around)
    R = R.reshape(P, D)
    s_al, _ = _score(R, C, strategy="aligned")
    s_lo, _ = _score(R, C, strategy="local")
    assert s_lo > 0.95 and s_al < 0.3


def test_degenerate_mask_triggers_guard():
    R, C = _img(0), _img(3)
    full = torch.ones(P)
    full[:5] = 0  # mask excludes ~98% of the foreground
    s, deg = _score(R, C, mask_r=full, mask_c=full, keep_min=0.3)
    s_un, _ = _score(R, C)
    assert deg
    assert abs(s - s_un) < 1e-6  # guarded score == unmasked score, not inflated


def test_background_patches_excluded():
    R = _img(0)
    fg = torch.zeros(P)
    fg[:128] = 1  # top half foreground
    C = R.clone()
    C[128:] = _img(5)[128:]  # background differs entirely
    s, _ = _score(R, C, fg=fg)
    assert s > 0.99


def test_mnn_blocks_many_to_one_inflation():
    R = _img(0)
    C = R[:1].repeat(P, 1)  # candidate = one reference patch copied everywhere
    s_nn, _ = _score(R, C, strategy="nn", symmetric=False)
    s_mnn, _ = _score(R, C, strategy="mnn", symmetric=False)
    assert s_mnn < 0.05 < s_nn


def test_random_blob_mask_matches_coverage():
    fg = torch.ones(4, P)
    cov = torch.tensor([0.1, 0.25, 0.5, 0.0])
    m = random_blob_mask(fg, cov, torch.Generator().manual_seed(0))
    got = coverage(m, fg)
    assert torch.allclose(got, cov, atol=1 / P + 1e-6)

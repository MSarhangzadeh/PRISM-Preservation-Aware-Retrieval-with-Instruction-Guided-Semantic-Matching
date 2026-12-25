import numpy as np
import torch

from prism.evaluation.metrics import macro, paired_bootstrap, rank_change_stats, ranks_from_lists, recall_at, summarize, target_ranks
from prism.retrieval.first_stage import ranks_from_scores, rrf


def test_target_ranks_basic():
    s = np.array([[0.9, 0.1, 0.5], [0.2, 0.3, 0.1]])
    r = target_ranks(s, np.array([2, 0]))
    assert r.tolist() == [2.0, 2.0]


def test_target_ranks_ties_pessimistic():
    s = np.ones((1, 5))
    assert target_ranks(s, np.array([0]))[0] == 5  # constant scorer earns no recall


def test_recall_and_mrr_exact():
    ranks = np.array([1, 3, 11, 60, np.inf])
    assert recall_at(ranks, 10) == 0.4
    assert recall_at(ranks, 50) == 0.6
    d = summarize(ranks)
    assert abs(d["MRR"] - 100 * np.mean([1, 1 / 3, 1 / 11, 1 / 60, 0])) < 1e-9
    assert d["n"] == 5


def test_macro_avg():
    per = {c: {"R@1": 0, "R@5": 0, "R@10": v, "R@50": 2 * v, "MRR": 0, "n": 10} for c, v in zip("abc", [10, 20, 30])}
    m = macro(per)
    assert m["R@10"] == 20 and m["R@50"] == 40 and m["Avg"] == 30 and m["n"] == 30


def test_ranks_from_lists():
    r = ranks_from_lists([np.array([5, 3, 1]), np.array([2, 4])], np.array([1, 9]))
    assert r[0] == 3 and np.isinf(r[1])


def test_paired_bootstrap_identical_is_zero():
    rng = np.random.default_rng(0)
    ra = {c: rng.integers(1, 100, 200).astype(float) for c in "abc"}
    out = paired_bootstrap(ra, ra, n_boot=200)
    assert out["diff"] == 0 and out["ci95"] == [0.0, 0.0]


def test_paired_bootstrap_detects_improvement():
    rng = np.random.default_rng(0)
    ra = {c: rng.integers(1, 200, 500).astype(float) for c in "abc"}
    rb = {c: np.maximum(1, ra[c] - 40) for c in "abc"}
    out = paired_bootstrap(ra, rb, n_boot=300)
    assert out["diff"] > 0 and out["ci95"][0] > 0


def test_rank_change_stats():
    st = rank_change_stats(np.array([5, 2, 7, np.inf]), np.array([1, 2, 9, np.inf]))
    assert st["n_improved"] == 1 and st["n_degraded"] == 1 and st["n_unchanged"] == 1 and st["n_outside_pool"] == 1


def test_ranks_from_scores_and_rrf():
    s = torch.tensor([[0.1, 0.9, 0.5]])
    assert ranks_from_scores(s).tolist() == [[2, 0, 1]]
    a = torch.tensor([[3.0, 2.0, 1.0]])
    b = torch.tensor([[1.0, 2.0, 3.0]])
    f = rrf([a, b], k=60)
    # item 1 is ranked 2nd by both; items 0/2 are 1st+3rd -> 1/61+1/63 > 2/62 ; symmetric tie between 0 and 2
    assert torch.isclose(f[0, 0], f[0, 2])
    assert abs(float(f[0, 1]) - 2 / 62) < 1e-7

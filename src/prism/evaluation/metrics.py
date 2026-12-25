"""Retrieval metrics and paired bootstrap.

Conventions (FashionIQ): one annotated target per query; Recall@K = fraction of queries whose
target is ranked within the top K of the category gallery. Per-category recall is computed first,
then averaged arithmetically over the three categories ("macro"). "Avg" = mean(R@10, R@50) of the
macro values. Ranks are 1-based; a target outside a truncated candidate list gets rank = inf.
"""
from __future__ import annotations

import numpy as np

KS = (1, 5, 10, 50)


def target_ranks(scores: np.ndarray, target_idx: np.ndarray) -> np.ndarray:
    """1-based rank of each query's target given dense scores [Q, G] (higher = better).

    Ties are broken pessimistically (the target is ranked after all equal-scoring items), so a
    degenerate constant scorer cannot obtain spurious recall.
    """
    t = scores[np.arange(len(scores)), target_idx]
    return (scores >= t[:, None]).sum(1).astype(np.float64)


def ranks_from_lists(ranked_ids: list[np.ndarray] | np.ndarray, target_idx: np.ndarray) -> np.ndarray:
    """1-based rank of target within each ranked list; inf if absent."""
    out = np.full(len(target_idx), np.inf)
    for i, (lst, t) in enumerate(zip(ranked_ids, target_idx)):
        hit = np.flatnonzero(np.asarray(lst) == t)
        if len(hit):
            out[i] = hit[0] + 1
    return out


def recall_at(ranks: np.ndarray, k: int) -> float:
    return float(np.mean(ranks <= k)) if len(ranks) else float("nan")


def mrr(ranks: np.ndarray) -> float:
    return float(np.mean(1.0 / ranks)) if len(ranks) else float("nan")


def summarize(ranks: np.ndarray, ks=KS) -> dict:
    d = {f"R@{k}": 100 * recall_at(ranks, k) for k in ks}
    d["MRR"] = 100 * mrr(ranks)
    d["n"] = int(len(ranks))
    return d


def macro(per_cat: dict[str, dict], ks=KS) -> dict:
    keys = [f"R@{k}" for k in ks] + ["MRR"]
    m = {k: float(np.mean([per_cat[c][k] for c in per_cat])) for k in keys}
    m["Avg"] = (m["R@10"] + m["R@50"]) / 2
    m["n"] = int(sum(per_cat[c]["n"] for c in per_cat))
    return m


def paired_bootstrap(
    ranks_a: dict[str, np.ndarray],
    ranks_b: dict[str, np.ndarray],
    metric: str = "Avg",
    n_boot: int = 2000,
    seed: int = 0,
) -> dict:
    """Paired bootstrap over queries (resampled within each category, then macro-averaged).

    Returns the observed difference (b - a) and its 95% percentile CI, plus the fraction of
    bootstrap replicates where b > a. `metric` in {"R@k", "Avg", "MRR"}.
    """
    rng = np.random.default_rng(seed)
    cats = sorted(ranks_a)

    def stat(ra: np.ndarray, rb: np.ndarray) -> float:
        if metric == "Avg":
            fa = (np.mean(ra <= 10) + np.mean(ra <= 50)) / 2
            fb = (np.mean(rb <= 10) + np.mean(rb <= 50)) / 2
        elif metric == "MRR":
            fa, fb = np.mean(1 / ra), np.mean(1 / rb)
        else:
            k = int(metric.split("@")[1])
            fa, fb = np.mean(ra <= k), np.mean(rb <= k)
        return 100 * (fb - fa)

    obs = float(np.mean([stat(ranks_a[c], ranks_b[c]) for c in cats]))
    boots = np.empty(n_boot)
    idx = {c: rng.integers(0, len(ranks_a[c]), size=(n_boot, len(ranks_a[c]))) for c in cats}
    for b in range(n_boot):
        boots[b] = np.mean([stat(ranks_a[c][idx[c][b]], ranks_b[c][idx[c][b]]) for c in cats])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"metric": metric, "diff": obs, "ci95": [float(lo), float(hi)], "p_b_gt_a": float(np.mean(boots > 0)), "n_boot": n_boot}


def rank_change_stats(r_before: np.ndarray, r_after: np.ndarray, in_pool: np.ndarray | None = None) -> dict:
    """Counts of queries improved/degraded by reranking. Queries whose target is outside the
    candidate pool (cannot be affected by reranking) are counted separately when `in_pool` is given."""
    fin = np.isfinite(r_before) & np.isfinite(r_after)
    if in_pool is not None:
        fin = fin & in_pool
    imp = fin & (r_after < r_before)
    deg = fin & (r_after > r_before)
    return {
        "n_improved": int(imp.sum()),
        "n_degraded": int(deg.sum()),
        "n_unchanged": int((fin & (r_after == r_before)).sum()),
        "n_outside_pool": int((~fin).sum()),  # target not in pool (or infinite rank)
        "mean_improvement": float((r_before[imp] - r_after[imp]).mean()) if imp.any() else 0.0,
        "mean_degradation": float((r_after[deg] - r_before[deg]).mean()) if deg.any() else 0.0,
        "median_rank_before": float(np.median(r_before[fin])) if fin.any() else float("nan"),
        "median_rank_after": float(np.median(r_after[fin])) if fin.any() else float("nan"),
    }

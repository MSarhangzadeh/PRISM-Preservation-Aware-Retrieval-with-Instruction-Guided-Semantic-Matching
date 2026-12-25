"""Shared logic for development studies and final evaluation of rerankers on ComponentCaches.

A "method" is a function cache -> fused scores [Q,K] (or None = Stage I order). Every method in a
comparison is evaluated on the same caches, i.e. identical candidate pools.
"""
from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from prism.evaluation.metrics import macro, summarize
from prism.reranking.components import ComponentCache
from prism.reranking.fusion import (
    FallbackConfig,
    MaskConfig,
    fuse,
    normalize,
    preserve_component,
    prism_preserve,
    reranked_target_ranks,
)
from prism.retrieval.first_stage import ranks_from_scores


def ranks_of(cache: ComponentCache, fused: torch.Tensor | None) -> np.ndarray:
    return reranked_target_ranks(cache, fused).cpu().numpy()


def evaluate(caches: dict[str, ComponentCache], method) -> tuple[dict, dict[str, np.ndarray]]:
    ranks = {c: ranks_of(cc, method(cc)) for c, cc in caches.items()}
    per = {c: summarize(r) for c, r in ranks.items()}
    return {"per_category": per, "macro": macro(per)}, ranks


def edit_score(cc: ComponentCache, kind: str) -> torch.Tensor:
    if kind == "global":
        return cc.s_txt
    if kind == "directional":
        return cc.e_dir
    if kind == "local":
        return cc.e_loc_abs
    if kind == "global+local":
        return normalize(cc.s_txt) + normalize(cc.e_loc_abs)
    if kind == "global+directional":
        return normalize(cc.s_txt) + normalize(cc.e_dir)
    raise ValueError(kind)


@dataclass
class PrismConfig:
    edit: str = "global"
    strategy: str = "local"
    symmetric: bool = True
    keep_min: float = 0.3
    mask: MaskConfig = field(default_factory=MaskConfig)
    fallback: FallbackConfig = field(default_factory=FallbackConfig)
    lam_e: float = 0.3
    lam_p: float = 0.3
    norm: str = "zscore"

    def to_dict(self) -> dict:
        return asdict(self)


class PreserveMemo:
    """Memoise preservation tensors per (category, preservation config)."""

    def __init__(self):
        self.mem: dict = {}

    def unmasked(self, cat: str, cc: ComponentCache, strategy: str, symmetric: bool, keep_min: float) -> torch.Tensor:
        k = (cat, "unmasked", strategy, symmetric)
        if k not in self.mem:
            self.mem[k] = preserve_component(cc, strategy, None, None, symmetric, keep_min)[0]
        return self.mem[k]

    def masked(self, cat: str, cc: ComponentCache, pc: PrismConfig) -> tuple[torch.Tensor, dict]:
        k = (cat, "masked", pc.strategy, pc.symmetric, pc.keep_min, tuple(asdict(pc.mask).items()), tuple(asdict(pc.fallback).items()))
        if k not in self.mem:
            un = self.unmasked(cat, cc, pc.strategy, pc.symmetric, pc.keep_min)
            self.mem[k] = prism_preserve(cc, pc.strategy, pc.mask, pc.fallback, pc.symmetric, pc.keep_min, pres_unmasked=un)
        return self.mem[k]


def prism_scores(cc: ComponentCache, cat: str, pc: PrismConfig, memo: PreserveMemo) -> torch.Tensor:
    pres, _ = memo.masked(cat, cc, pc)
    comps = {"s1": cc.s1, "edit": edit_score(cc, pc.edit), "pres": pres}
    return fuse(comps, {"s1": 1.0, "edit": pc.lam_e, "pres": pc.lam_p}, pc.norm)


def in_pool_rrf(cc: ComponentCache, others: list[torch.Tensor], k: float) -> torch.Tensor:
    out = 1.0 / (k + ranks_from_scores(cc.s1).float() + 1)
    for o in others:
        out = out + 1.0 / (k + ranks_from_scores(o).float() + 1)
    return out


def grid_best(caches: dict[str, ComponentCache], make, grid: dict[str, list]) -> tuple[dict, dict, list]:
    """Exhaustive grid; `make(**params)` returns a method. Returns (best_params, best_report, all)."""
    keys = list(grid)
    rows = []
    best = (None, None, -1.0)
    for vals in itertools.product(*[grid[k] for k in keys]):
        params = dict(zip(keys, vals))
        rep, _ = evaluate(caches, make(**params))
        rows.append({**params, "Avg": rep["macro"]["Avg"], "R@10": rep["macro"]["R@10"], "R@50": rep["macro"]["R@50"]})
        if rep["macro"]["Avg"] > best[2]:
            best = (params, rep, rep["macro"]["Avg"])
    return best[0], best[1], rows


def spearman_rowwise(a: torch.Tensor, b: torch.Tensor) -> float:
    ra = a.argsort(1).argsort(1).float()
    rb = b.argsort(1).argsort(1).float()
    ra = (ra - ra.mean(1, keepdim=True)) / ra.std(1, keepdim=True)
    rb = (rb - rb.mean(1, keepdim=True)) / rb.std(1, keepdim=True)
    return float((ra * rb).mean(1).mean())


def target_zscore(cc: ComponentCache, comp: torch.Tensor) -> float:
    """Mean per-query z-score of the target's component value (queries with target in pool).

    > 0 means the component ranks the true target above the average candidate: a direct measure
    of the component's discriminative signal inside the pool.
    """
    hit = cc.pool == cc.tgt_idx[:, None]
    ok = hit.any(1)
    z = normalize(comp.float())
    return float(z[hit].mean()) if ok.any() else float("nan")

#!/usr/bin/env python
"""Controlled baselines, ablations A1–A8 and controls on identical candidate pools.

--mode tune  (devA only): tune each system's free weights on devA, freeze to configs/ablations_frozen.json
--mode eval  (devB / val): evaluate frozen systems; save per-query ranks; paired bootstrap CIs.

Every system reranks the SAME Stage I top-K pool. Systems' free parameters (fusion weights, RRF k)
are tuned on devA with the same grid resolution, so baselines get the same tuning opportunity.
"""
from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import asdict, replace

import numpy as np

from prism.datasets.fashioniq import CATEGORIES
from prism.evaluation.metrics import paired_bootstrap, rank_change_stats
from prism.reranking.components import ComponentCache
from prism.reranking.fusion import FallbackConfig, MaskConfig, fuse, prism_preserve, random_matched_masks
from prism.reranking.study import PreserveMemo, PrismConfig, edit_score, evaluate, in_pool_rrf
from prism.utils import PROJECT_ROOT, get_logger, save_json

from dev_rerank_study import load  # noqa: E402  (scripts/ on sys.path when run as a script)

log = get_logger("ablations")
LAM = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
FROZEN = PROJECT_ROOT / "configs" / "prism_frozen.json"
OUT_FROZEN = PROJECT_ROOT / "configs" / "ablations_frozen.json"


class Systems:
    """Registry: name -> (param grid, factory(params) -> method(cache) -> fused scores)."""

    def __init__(self, C: dict[str, ComponentCache], base: PrismConfig):
        self.C = C
        self.base = base
        self.memo = PreserveMemo()
        self.rand_cache: dict = {}
        self.cat_of = {id(v): k for k, v in C.items()}

    def cat(self, cc) -> str:
        return self.cat_of[id(cc)]

    # -------------------------------------------------------------- pieces
    def unmasked(self, cc, strategy=None, sym=None):
        b = self.base
        return self.memo.unmasked(self.cat(cc), cc, strategy or b.strategy, b.symmetric if sym is None else sym, b.keep_min)

    def masked(self, cc, pc: PrismConfig):
        return self.memo.masked(self.cat(cc), cc, pc)[0]

    def random_masked(self, cc, pc: PrismConfig, seed: int):
        key = (self.cat(cc), seed, json.dumps(asdict(pc.mask)), json.dumps(asdict(pc.fallback)), pc.strategy)
        if key not in self.rand_cache:
            ov = random_matched_masks(cc, pc.mask, seed)
            un = self.unmasked(cc, pc.strategy, pc.symmetric)
            self.rand_cache[key] = prism_preserve(cc, pc.strategy, pc.mask, pc.fallback, pc.symmetric, pc.keep_min, pres_unmasked=un, override_masks=ov)[0]
        return self.rand_cache[key]

    def three(self, edit_fn, pres_fn):
        def make(le, lp):
            return lambda cc: fuse({"s1": cc.s1, "e": edit_fn(cc), "p": pres_fn(cc)}, {"s1": 1.0, "e": le, "p": lp})

        return {"le": LAM, "lp": LAM}, make

    def two(self, fn, name="lam"):
        def make(lam):
            return lambda cc: fuse({"s1": cc.s1, "x": fn(cc)}, {"s1": 1.0, "x": lam})

        return {"lam": LAM}, make

    # -------------------------------------------------------------- registry
    def registry(self) -> dict:
        b = self.base
        E = lambda cc: edit_score(cc, b.edit)  # noqa: E731
        Eg = lambda cc: edit_score(cc, "global")  # noqa: E731
        no_fb = replace(b, fallback=FallbackConfig(enabled=False))
        hard = replace(b, mask=replace(b.mask, hard=True))
        prior = replace(b, mask=MaskConfig(kind="prior", phrases="lexicon"))
        lex = replace(b, mask=replace(b.mask, phrases="lexicon"))
        R = {
            "A1 Stage I only": ({}, lambda: (lambda cc: None)),
            "C-B4 DINO-global only (rerank)": ({}, lambda: (lambda cc: cc.s_dino)),
            "C-B5 s1+DINO-global": self.two(lambda cc: cc.s_dino),
            "C-B5b s1+text+DINO-global": self.three(Eg, lambda cc: cc.s_dino),
            "C-B6 RRF(s1,DINO)": ({"k": [1, 5, 10, 30, 60, 100]}, lambda k: (lambda cc: in_pool_rrf(cc, [cc.s_dino], k))),
            "C-B6b RRF(s1,text,DINO)": ({"k": [1, 5, 10, 30, 60, 100]}, lambda k: (lambda cc: in_pool_rrf(cc, [cc.s_txt, cc.s_dino], k))),
            "A2 s1+edit(local)": self.two(E),
            "A3 s1+global-DINO preservation": self.two(lambda cc: cc.s_dino),
            "A4 s1+unmasked dense preservation": self.two(lambda cc: self.unmasked(cc)),
            "A5 s1+masked dense preservation (no edit)": self.two(lambda cc: self.masked(cc, b)),
            "A6 full w/o localisation (=C-B7 dense unmasked)": self.three(E, lambda cc: self.unmasked(cc)),
            "A7 full w/o fallback": self.three(E, lambda cc: self.masked(cc, no_fb)),
            "A8 PRISM (full)": self.three(E, lambda cc: self.masked(cc, b)),
            "A8-global-edit": self.three(Eg, lambda cc: self.masked(cc, b)),
            "A8-global-edit+global-DINO (=C-B5b)": self.three(Eg, lambda cc: cc.s_dino),
            "A8-local-edit+global-DINO": self.three(E, lambda cc: cc.s_dino),
            "A8-hard-mask": self.three(E, lambda cc: self.masked(cc, hard)),
            "A8-prior-mask": self.three(E, lambda cc: self.masked(cc, prior)),
            "A8-lexicon-phrases-only": self.three(E, lambda cc: self.masked(cc, lex)),
        }
        for seed in (0, 1, 2):
            R[f"A8-random-mask (matched cov, seed {seed})"] = self.three(E, lambda cc, seed=seed: self.random_masked(cc, b, seed))
        for s in ("aligned", "nn", "local", "mnn"):
            pc = replace(b, strategy=s)
            R[f"A8-corr-{s}"] = self.three(E, lambda cc, pc=pc: self.masked(cc, pc))
        return R


def tune(C, sysreg) -> dict:
    frozen = {}
    for name, (grid, make) in sysreg.items():
        keys = list(grid)
        best, bp = -1, {}
        for vals in itertools.product(*[grid[k] for k in keys]) if keys else [()]:
            p = dict(zip(keys, vals))
            rep, _ = evaluate(C, make(**p))
            if rep["macro"]["Avg"] > best:
                best, bp = rep["macro"]["Avg"], p
        frozen[name] = {"params": bp, "devA_Avg": best}
        log.info(f"tuned {name:48s} devA Avg={best:.2f} {bp}")
    return frozen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["tune", "eval"], required=True)
    ap.add_argument("--split", default="devA")
    ap.add_argument("--K", type=int, default=100)
    ap.add_argument("--n_boot", type=int, default=2000)
    args = ap.parse_args()
    fz = json.loads(FROZEN.read_text())
    p = fz["prism"]
    base = PrismConfig(**{**p, "mask": MaskConfig(**p["mask"]), "fallback": FallbackConfig(**p["fallback"])})
    if args.mode == "tune":
        assert args.split == "devA"
    else:
        assert args.split != "devA", "evaluate on devB (confirmation) or val (final)"
    C = load(args.split, args.K, None)
    S = Systems(C, base)
    reg = S.registry()
    if args.mode == "tune":
        frozen = tune(C, reg)
        save_json({"base_prism": base.to_dict(), "systems": frozen, "K": args.K}, OUT_FROZEN)
        return
    frozen = json.loads(OUT_FROZEN.read_text())["systems"]
    results, ranks = {}, {}
    for name, (grid, make) in reg.items():
        rep, rk = evaluate(C, make(**frozen[name]["params"]))
        results[name] = {"params": frozen[name]["params"], **rep}
        ranks[name] = rk
        log.info(f"{name:48s} {args.split} R@10={rep['macro']['R@10']:.2f} R@50={rep['macro']['R@50']:.2f} Avg={rep['macro']['Avg']:.2f}")
    # paired bootstrap of key comparisons
    comps = [
        ("A1 Stage I only", "A8 PRISM (full)"),
        ("C-B5 s1+DINO-global", "A8 PRISM (full)"),
        ("C-B5b s1+text+DINO-global", "A8 PRISM (full)"),
        ("C-B6 RRF(s1,DINO)", "A8 PRISM (full)"),
        ("A6 full w/o localisation (=C-B7 dense unmasked)", "A8 PRISM (full)"),
        ("A8-random-mask (matched cov, seed 0)", "A8 PRISM (full)"),
        ("A8-local-edit+global-DINO", "A6 full w/o localisation (=C-B7 dense unmasked)"),
        ("C-B5b s1+text+DINO-global", "A8-local-edit+global-DINO"),
        ("A7 full w/o fallback", "A8 PRISM (full)"),
        ("A1 Stage I only", "C-B5 s1+DINO-global"),
    ]
    boot = {}
    for a, b in comps:
        boot[f"{b}  vs  {a}"] = {m: paired_bootstrap(ranks[a], ranks[b], m, n_boot=args.n_boot) for m in ("Avg", "R@10", "R@50")}
        d = boot[f"{b}  vs  {a}"]["Avg"]
        log.info(f"Δ[{b} − {a}] Avg {d['diff']:+.2f} CI95 [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}] P(>0)={d['p_b_gt_a']:.3f}")
    changes = {
        c: rank_change_stats(ranks["A1 Stage I only"][c], ranks["A8 PRISM (full)"][c], C[c].target_in_pool.cpu().numpy()) for c in CATEGORIES
    }
    save_json({"split": args.split, "K": args.K, "results": results, "bootstrap": boot, "rank_changes_A1_to_A8": changes}, PROJECT_ROOT / "outputs" / "results" / f"{args.split}_ablations.json")
    np.savez_compressed(
        PROJECT_ROOT / "outputs" / "results" / f"{args.split}_ranks.npz", **{f"{n}||{c}": r for n, rk in ranks.items() for c, r in rk.items()}
    )


if __name__ == "__main__":
    main()

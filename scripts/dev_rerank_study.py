#!/usr/bin/env python
"""Development study of Stage II on devA (tuning split ONLY).

Part 1  component diagnostics: target z-score inside the pool, rank correlation with Stage I
        (redundancy), best single-component addition.
Part 2  controlled baselines on identical pools (tuned on devA): C-B4 DINO-only rerank,
        C-B5 s1+DINO, C-B5b s1+text+DINO (same #weights as PRISM), C-B6 RRF, C-B7 dense unmasked.
Part 3  staged PRISM search: (a) edit variant, (b) correspondence strategy, (c) change mask,
        (d) fallback, (e) final lambda grid. Random-mask control with matched coverage.
Writes outputs/results/devA_rerank_study.json and the frozen choice to configs/prism_frozen.json.
"""
from __future__ import annotations

import argparse
import glob
import json
from dataclasses import asdict, replace

import numpy as np
import torch

from prism.reranking.components import load_component_cache
from prism.reranking.fusion import FallbackConfig, MaskConfig, fuse, normalize
from prism.reranking.study import (
    PreserveMemo,
    PrismConfig,
    edit_score,
    evaluate,
    grid_best,
    in_pool_rrf,
    prism_scores,
    spearman_rowwise,
    target_zscore,
)
from prism.utils import PROJECT_ROOT, get_logger, save_json

log = get_logger("dev_study")
LAM_E = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
LAM_P = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]


def load(split: str, K: int, tag: str | None) -> dict:
    caches = {}
    for cat in ("dress", "shirt", "toptee"):
        pat = f"{split}_{cat}_K{K}_{tag or '*'}.pt"
        fs = sorted(f for f in glob.glob(str(PROJECT_ROOT / "outputs" / "components" / pat)) if "_r2_" not in f)  # v1 caches only
        assert len(fs) == 1, (pat, fs)
        import os

        caches[cat] = load_component_cache(fs[0], device=os.environ.get("PRISM_DEVICE", "cuda"))
    return caches


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="devA")
    ap.add_argument("--K", type=int, default=100)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()
    assert args.split.startswith("devA"), "tuning is only allowed on devA"
    C = load(args.split, args.K, args.tag)
    memo = PreserveMemo()
    R: dict = {"split": args.split, "K": args.K}

    # ---------------------------------------------------------------- part 1
    rep_a1, _ = evaluate(C, lambda cc: None)
    R["A1_stage1"] = rep_a1["macro"] | {"per_category": rep_a1["per_category"]}
    R["target_in_pool"] = {c: float(cc.target_in_pool.float().mean()) for c, cc in C.items()}
    comps = {
        "s1": lambda cat, cc: cc.s1,
        "s_img": lambda cat, cc: cc.s_img,
        "s_txt": lambda cat, cc: cc.s_txt,
        "s_dino": lambda cat, cc: cc.s_dino,
        "e_dir": lambda cat, cc: cc.e_dir,
        "e_loc": lambda cat, cc: cc.e_loc_abs,
    }
    for s in ("aligned", "nn", "local", "mnn"):
        for sym in (True, False):
            comps[f"dense_{s}_{'sym' if sym else 'asym'}"] = lambda cat, cc, s=s, sym=sym: memo.unmasked(cat, cc, s, sym, 0.3)
    diag = {}
    for name, f in comps.items():
        tz = float(np.mean([target_zscore(cc, f(c, cc)) for c, cc in C.items()]))
        rho = float(np.mean([spearman_rowwise(cc.s1, f(c, cc)) for c, cc in C.items()]))
        best, rep, _ = grid_best(
            C, lambda lam, name=name, f=f: (lambda cc, cat=None: fuse({"s1": cc.s1, "x": f(_cat(C, cc), cc)}, {"s1": 1.0, "x": lam})), {"lam": [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5]}
        )
        diag[name] = {"target_z": tz, "spearman_with_s1": rho, "best_lam_add": best["lam"], "Avg_add": rep["macro"]["Avg"], "R@10_add": rep["macro"]["R@10"], "R@50_add": rep["macro"]["R@50"]}
        log.info(f"{name:22s} target_z={tz:+.3f} rho(s1)={rho:+.3f} +λ={best['lam']} Avg={rep['macro']['Avg']:.2f}")
    R["component_diagnostics"] = diag
    names = ["s1", "s_img", "s_txt", "s_dino", "e_dir", "e_loc", "dense_local_sym", "dense_mnn_sym"]
    R["component_spearman"] = {
        a: {b: float(np.mean([spearman_rowwise(comps[a](c, cc), comps[b](c, cc)) for c, cc in C.items()])) for b in names} for a in names
    }

    # ---------------------------------------------------------------- part 2
    base = {}
    best, rep, _ = grid_best(C, lambda: (lambda cc: cc.s_dino), {})
    base["C-B4_dino_only"] = {"params": best, **rep["macro"]}
    best, rep, _ = grid_best(C, lambda lp: (lambda cc: fuse({"s1": cc.s1, "d": cc.s_dino}, {"s1": 1, "d": lp})), {"lp": LAM_P})
    base["C-B5_s1+dino"] = {"params": best, **rep["macro"]}
    best, rep, _ = grid_best(
        C, lambda le, lp: (lambda cc: fuse({"s1": cc.s1, "t": cc.s_txt, "d": cc.s_dino}, {"s1": 1, "t": le, "d": lp})), {"le": LAM_E, "lp": LAM_P}
    )
    base["C-B5b_s1+text+dino"] = {"params": best, **rep["macro"]}
    best, rep, _ = grid_best(C, lambda k: (lambda cc: in_pool_rrf(cc, [cc.s_dino], k)), {"k": [1, 5, 10, 30, 60, 100]})
    base["C-B6_rrf_s1+dino"] = {"params": best, **rep["macro"]}
    best, rep, _ = grid_best(C, lambda k: (lambda cc: in_pool_rrf(cc, [cc.s_txt, cc.s_dino], k)), {"k": [1, 5, 10, 30, 60, 100]})
    base["C-B6b_rrf_s1+text+dino"] = {"params": best, **rep["macro"]}
    R["controlled_baselines"] = base
    for k, v in base.items():
        log.info(f"{k:24s} Avg={v['Avg']:.2f} R@10={v['R@10']:.2f} R@50={v['R@50']:.2f} {v['params']}")

    # ---------------------------------------------------------------- part 3
    stages = {}

    def run_prism(pc: PrismConfig, lam_grid: bool = True) -> tuple[dict, dict]:
        grid = {"le": LAM_E, "lp": LAM_P} if lam_grid else {"le": [pc.lam_e], "lp": [pc.lam_p]}

        def make(le, lp):
            q = replace(pc, lam_e=le, lam_p=lp)
            return lambda cc: prism_scores(cc, _cat(C, cc), q, memo)

        best, rep, _ = grid_best(C, make, grid)
        return best, rep

    # (a) edit variant, with global DINO preservation (no dense yet) to isolate the edit term
    sa = {}
    for ek in ["global", "directional", "local", "global+local", "global+directional"]:
        best, rep, _ = grid_best(
            C,
            lambda le, lp, ek=ek: (lambda cc: fuse({"s1": cc.s1, "e": edit_score(cc, ek), "d": cc.s_dino}, {"s1": 1, "e": le, "d": lp})),
            {"le": LAM_E, "lp": LAM_P},
        )
        sa[ek] = {"params": best, **rep["macro"]}
        log.info(f"(a) edit={ek:20s} Avg={rep['macro']['Avg']:.2f} {best}")
    best_edit = max(sa, key=lambda k: sa[k]["Avg"])
    stages["a_edit"] = sa

    # (b) correspondence strategy, unmasked dense preservation (= C-B7 family)
    sb = {}
    for s in ("aligned", "nn", "local", "mnn"):
        for sym in (True, False):
            pc = PrismConfig(edit=best_edit, strategy=s, symmetric=sym, mask=MaskConfig(kind="none"), fallback=FallbackConfig(enabled=False))
            best, rep = run_prism(pc)
            sb[f"{s}|{'sym' if sym else 'asym'}"] = {"params": best, **rep["macro"]}
            log.info(f"(b) {s:8s} sym={sym} Avg={rep['macro']['Avg']:.2f} {best}")
    kb = max(sb, key=lambda k: sb[k]["Avg"])
    best_strat, best_sym = kb.split("|")[0], kb.split("|")[1] == "sym"
    stages["b_strategy"] = sb
    base["C-B7_dense_unmasked"] = {"params": {"strategy": kb, **sb[kb]["params"]}, **{k: v for k, v in sb[kb].items() if k != "params"}}

    # (c) change mask (fallback at defaults); plus random control with matched coverage
    sc = {}
    mask_grid = [MaskConfig(kind="prior")]
    for ph in ("lexicon", "all"):
        for g in (2.0, 4.0, 8.0):
            for t in (0.5, 1.0, 1.5):
                for hard in (False, True):
                    mask_grid.append(MaskConfig(kind="clip", phrases=ph, gamma=g, tau=t, hard=hard))
    for mc in mask_grid:
        for fb in (FallbackConfig(enabled=False), FallbackConfig()):
            pc = PrismConfig(edit=best_edit, strategy=best_strat, symmetric=best_sym, mask=mc, fallback=fb)
            best, rep = run_prism(pc)
            _, d = memo.masked("dress", C["dress"], pc)
            key = json.dumps({"mask": asdict(mc), "fallback": fb.enabled})
            sc[key] = {"params": best, **rep["macro"], "frac_masked_dress": d["frac_queries_masked"], "mean_cov_dress": d["mean_coverage"]}
            log.info(f"(c) {mc.kind} {mc.phrases} g={mc.gamma} t={mc.tau} hard={mc.hard} fb={fb.enabled} Avg={rep['macro']['Avg']:.2f} masked={d['frac_queries_masked']:.2f} cov={d['mean_coverage']:.3f}")
    kc = max(sc, key=lambda k: sc[k]["Avg"])
    best_mask = MaskConfig(**json.loads(kc)["mask"])
    stages["c_mask"] = sc

    # (d) fallback thresholds for the chosen mask
    sd = {}
    for cov_hi in (0.3, 0.5, 0.7, 1.01):
        for conf_min in (-11.0, 0.5, 1.0, 1.5, 2.0):
            for target in ("dense", "global"):
                fb = FallbackConfig(enabled=True, cov_lo=0.02, cov_hi=cov_hi, conf_min=conf_min, target=target)
                pc = PrismConfig(edit=best_edit, strategy=best_strat, symmetric=best_sym, mask=best_mask, fallback=fb)
                best, rep = run_prism(pc)
                _, d = memo.masked("dress", C["dress"], pc)
                sd[json.dumps(asdict(fb))] = {"params": best, **rep["macro"], "frac_masked_dress": d["frac_queries_masked"]}
    kd = max(sd, key=lambda k: sd[k]["Avg"])
    best_fb = FallbackConfig(**json.loads(kd))
    stages["d_fallback"] = sd
    log.info(f"(d) best fallback {kd} Avg={sd[kd]['Avg']:.2f}")

    # (e) final config + random-mask control with matched coverage (same lambdas re-tuned)
    final = PrismConfig(edit=best_edit, strategy=best_strat, symmetric=best_sym, mask=best_mask, fallback=best_fb)
    best, rep = run_prism(final)
    final = replace(final, lam_e=best["le"], lam_p=best["lp"])
    stages["e_final"] = {"config": final.to_dict(), **rep["macro"], "per_category": rep["per_category"]}
    log.info(f"(e) FINAL Avg={rep['macro']['Avg']:.2f} {final.to_dict()}")

    R["stages"] = stages
    save_json(R, PROJECT_ROOT / "outputs" / "results" / f"{args.split}_rerank_study.json")
    save_json(
        {"prism": final.to_dict(), "baselines": {k: v["params"] for k, v in base.items()}, "K": args.K, "tuned_on": args.split},
        PROJECT_ROOT / "configs" / "prism_frozen.json",
    )


def _cat(C: dict, cc) -> str:
    for k, v in C.items():
        if v is cc:
            return k
    raise KeyError


if __name__ == "__main__":
    main()

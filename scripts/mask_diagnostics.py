#!/usr/bin/env python
"""Why does the instruction mask not help? Diagnostics on a DEVELOPMENT split (devA or devB).

1. How much does masking change the preservation ranking? (Spearman masked vs unmasked within pools)
2. Per edit-class results (lexicon classes; machine labels) for A1 / A6 (unmasked) / A8 (masked) / random.
3. ORACLE mask upper bound: the reference patches whose best MNN match in the GROUND-TRUTH target is
   weakest (bottom q of foreground patches) are declared "changed". This leaks target information
   and is NOT a method — it bounds what perfect change localisation could give the preservation
   term. Asymmetric (reference-side) preservation is used for oracle and its matched unmasked /
   instruction-masked counterparts so the comparison is like-for-like. Weights re-tuned per variant.
"""
from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import replace

import numpy as np
import torch

from prism.localization.instruction import primary_edit_class
from prism.localization.masks import coverage
from prism.reranking.fusion import FallbackConfig, MaskConfig, change_masks, fuse, preserve_component
from prism.reranking.study import PrismConfig, edit_score, evaluate, ranks_of, spearman_rowwise
from prism.evaluation.metrics import summarize
from prism.utils import PROJECT_ROOT, get_logger, save_json

from dev_rerank_study import load  # noqa: E402
from run_ablations import Systems  # noqa: E402

log = get_logger("mask_diag")
LAM = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]


def best_of(C, make):
    best = (-1, None, None)
    for le, lp in itertools.product(LAM, LAM):
        rep, rk = evaluate(C, make(le, lp))
        if rep["macro"]["Avg"] > best[0]:
            best = (rep["macro"]["Avg"], {"le": le, "lp": lp}, rep)
    return best


def oracle_ref_mask(cc, q_frac: float) -> torch.Tensor:
    """[Q,P] mask of reference patches least preserved in the GT target (only where target in pool)."""
    hit = cc.pool == cc.tgt_idx[:, None]
    ok = hit.any(1)
    kt = hit.float().argmax(1)
    r2c = cc.match["mnn"][0].float()  # mutual-NN match quality of each ref patch
    m_t = r2c[torch.arange(len(kt)), kt]  # [Q,P] for the target candidate
    fg = cc.fg_r >= 0.25
    vals = m_t.masked_fill(~fg, 1e4)
    n = (fg.sum(1).float() * q_frac).round().long().clamp_min(1)
    srt = vals.sort(1).values
    thr = srt.gather(1, (n - 1)[:, None])
    m = ((vals <= thr) & fg).float() * cc.fg_r
    return torch.where(ok[:, None], m, torch.zeros_like(m))


def trimmed_pres(cc, strategy: str, q_frac: float) -> torch.Tensor:
    """Mean match over the best (1-q) fraction of each candidate's foreground reference patches."""
    r2c = cc.match[strategy][0].float()  # [Q,K,P]
    fg = (cc.fg_r >= 0.25)[:, None, :].expand_as(r2c)
    vals = r2c.masked_fill(~fg, float("nan"))
    n_fg = fg.sum(-1)
    n_keep = (n_fg.float() * (1 - q_frac)).round().long().clamp_min(1)
    srt = torch.sort(torch.nan_to_num(vals, nan=-1.0), dim=-1, descending=True).values
    idx = torch.arange(srt.shape[-1], device=srt.device)
    keep = idx[None, None, :] < n_keep[..., None]
    return (srt * keep).sum(-1) / n_keep.float()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="devA")
    args = ap.parse_args()
    assert args.split.startswith("dev")
    fz = json.loads((PROJECT_ROOT / "configs" / "prism_frozen.json").read_text())["prism"]
    base = PrismConfig(**{**fz, "mask": MaskConfig(**fz["mask"]), "fallback": FallbackConfig(**fz["fallback"])})
    frozen = json.loads((PROJECT_ROOT / "configs" / "ablations_frozen.json").read_text())["systems"]
    C = load(args.split, 100, None)
    S = Systems(C, base)
    reg = S.registry()
    out: dict = {"split": args.split}

    # 1. masking vs no masking: how different are the preservation rankings?
    rho = {}
    for cat, cc in C.items():
        m = S.masked(cc, base)
        u = S.unmasked(cc)
        rho[cat] = spearman_rowwise(m, u)
        mr, _ = change_masks(cc, base.mask)
        out.setdefault("mask_coverage", {})[cat] = {
            "mean": float(coverage(mr, cc.fg_r).mean()),
            "p10": float(coverage(mr, cc.fg_r).quantile(0.1)),
            "p90": float(coverage(mr, cc.fg_r).quantile(0.9)),
        }
    out["spearman_masked_vs_unmasked"] = rho
    log.info(f"spearman(masked, unmasked) within pools: {rho}")

    # 2. per edit class
    names = ["A1 Stage I only", "C-B5b s1+text+DINO-global", "A8-local-edit+global-DINO", "A6 full w/o localisation (=C-B7 dense unmasked)", "A8 PRISM (full)", "A8-random-mask (matched cov, seed 0)"]
    ranks = {n: {c: ranks_of(cc, reg[n][1](**frozen[n]["params"])(cc)) for c, cc in C.items()} for n in names}
    classes = {c: np.array([primary_edit_class(t) for t in cc.instructions]) for c, cc in C.items()}
    per_class = {}
    for cls in ["localized-only", "mixed", "global-only", "other"]:
        row = {}
        for n in names:
            rr = np.concatenate([ranks[n][c][classes[c] == cls] for c in C])
            if len(rr):
                s = summarize(rr)
                row[n] = {"R@10": s["R@10"], "R@50": s["R@50"], "Avg": (s["R@10"] + s["R@50"]) / 2, "n": s["n"]}
        per_class[cls] = row
        log.info(f"class {cls:15s} n={row[names[0]]['n'] if row else 0} " + " | ".join(f"{n.split()[0]}={row[n]['Avg']:.2f}" for n in row))
    out["per_edit_class"] = per_class

    # 3. oracle masks (asymmetric preservation, reference-side mask only)
    E = lambda cc: edit_score(cc, base.edit)  # noqa: E731
    asym = {}

    def pres_with_ref_mask(cc, mr):
        return preserve_component(cc, base.strategy, mr, None, symmetric=False, keep_min=base.keep_min)[0]

    variants = {"unmasked (asym)": lambda cc: pres_with_ref_mask(cc, None)}
    variants["instruction mask (asym)"] = lambda cc: pres_with_ref_mask(cc, change_masks(cc, base.mask)[0])
    for q in (0.1, 0.2, 0.3, 0.5):
        variants[f"ORACLE mask q={q} (asym)"] = lambda cc, q=q: pres_with_ref_mask(cc, oracle_ref_mask(cc, q))
        # leakage control: EVERY candidate drops its own worst-matched q fraction (no target info)
        variants[f"self-trimmed q={q} (asym)"] = lambda cc, q=q: trimmed_pres(cc, base.strategy, q)
    memo = {}
    for name, f in variants.items():
        for cat, cc in C.items():
            memo[(name, cat)] = f(cc)
        cat_of = {id(v): k for k, v in C.items()}
        avg, params, rep = best_of(C, lambda le, lp, name=name: (lambda cc: fuse({"s1": cc.s1, "e": E(cc), "p": memo[(name, cat_of[id(cc)])]}, {"s1": 1, "e": le, "p": lp})))
        # preservation-only (no edit) as well, to isolate the preservation term
        avg_p, params_p, _ = best_of(C, lambda le, lp, name=name: (lambda cc: fuse({"s1": cc.s1, "p": memo[(name, cat_of[id(cc)])]}, {"s1": 1, "p": lp})))
        tz = float(np.mean([_target_z(cc, memo[(name, c)]) for c, cc in C.items()]))
        asym[name] = {"Avg_with_edit": avg, "params": params, "Avg_pres_only": avg_p, "target_z": tz}
        log.info(f"{name:28s} Avg(s1+edit+pres)={avg:.2f} Avg(s1+pres)={avg_p:.2f} target_z={tz:+.3f}")
    out["oracle"] = asym
    save_json(out, PROJECT_ROOT / "outputs" / "results" / f"{args.split}_mask_diagnostics.json")


def _target_z(cc, comp):
    from prism.reranking.study import target_zscore

    return target_zscore(cc, comp)


if __name__ == "__main__":
    main()

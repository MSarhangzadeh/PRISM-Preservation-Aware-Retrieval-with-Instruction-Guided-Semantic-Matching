#!/usr/bin/env python
"""Round II Priority V — query-dependent verification weights vs fixed weights vs shuffled control.

Components = R7a set (s1, e_loc, e_attr, s_dino, attr_selective). Weights are tuned on devA
separately for each lexicon edit class (localized-only / mixed / global-only; 'other' uses the fixed
weights). Control: the same procedure with class labels randomly permuted within each category
(same class marginals, instruction link destroyed). Evaluated on devB (secondary development split).
"""
from __future__ import annotations

import itertools
import json

import numpy as np
import torch

from prism.evaluation.metrics import paired_bootstrap, summarize, macro
from prism.localization.instruction import primary_edit_class
from prism.reranking.fusion import fuse, reranked_target_ranks
from prism.utils import PROJECT_ROOT, get_logger, save_json

from r2_attr_study import CATS, Comps, load_r2  # noqa: E402

log = get_logger("r2_qdep")
KEYS = ["e_loc", "e_attr", "s_dino", "attr_selective"]
LAM = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
CLASSES = ("localized-only", "mixed", "global-only")


def labels(C, shuffle_seed: int | None):
    out = {}
    for c, cc in C.items():
        lab = np.array([primary_edit_class(t) for t in cc.instructions])
        if shuffle_seed is not None:
            lab = np.random.default_rng(shuffle_seed + hash(c) % 1000).permutation(lab)
        out[c] = lab
    return out


def fused_by_class(comps: Comps, C, lab, wmap, fixed):
    ranks = {}
    for c, cc in C.items():
        t = comps.t[c]
        out = fuse({k: t[k] for k in ["s1"] + KEYS}, {"s1": 1.0, **fixed})
        for cls, w in wmap.items():
            m = torch.as_tensor(lab[c] == cls, device=out.device)
            if m.any():
                fc = fuse({k: t[k] for k in ["s1"] + KEYS}, {"s1": 1.0, **w})
                out = torch.where(m[:, None], fc, out)
        ranks[c] = reranked_target_ranks(cc, out).cpu().numpy()
    return ranks


def avg_of(ranks, mask=None):
    rr = np.concatenate([ranks[c] if mask is None else ranks[c][mask[c]] for c in ranks])
    return (np.mean(rr <= 10) + np.mean(rr <= 50)) * 50


def tune_per_class(comps, C, lab, fixed):
    wmap = {}
    for cls in CLASSES:
        mask = {c: lab[c] == cls for c in C}
        best = (-1, None)
        for vals in itertools.product(*[LAM] * len(KEYS)):
            w = dict(zip(KEYS, vals))
            rk = fused_by_class(comps, C, lab, {cls: w}, fixed)
            a = avg_of(rk, mask)
            if a > best[0]:
                best = (a, w)
        wmap[cls] = best[1]
        log.info(f"class {cls:15s} n={sum(int(m.sum()) for m in mask.values())} best devA-subset Avg={best[0]:.2f} {best[1]}")
    return wmap


def report(ranks):
    per = {c: summarize(r) for c, r in ranks.items()}
    return macro(per)


def main() -> None:
    fixed = json.loads((PROJECT_ROOT / "configs" / "r2_systems_frozen.json").read_text())["systems"]["R7a +edit +attr-edit +DINO +attr-selective"]["weights"]
    fixed = {k: fixed[k] for k in KEYS}
    tuned = PROJECT_ROOT / "outputs" / "results" / "r2_querydep_tuned_devA.json"
    if tuned.exists():  # weights tuned on devA in an earlier run (recovered from its log)
        d = json.loads(tuned.read_text())
        w_q, w_s = d["w_q"], d["w_s"]
    else:
        CA = load_r2("devA")
        compsA = Comps(CA)
        w_q = tune_per_class(compsA, CA, labels(CA, None), fixed)
        w_s = tune_per_class(compsA, CA, labels(CA, 7), fixed)
        save_json({"w_q": w_q, "w_s": w_s}, tuned)
        del CA, compsA
        torch.cuda.empty_cache()
    CB = load_r2("devB")
    compsB = Comps(CB)
    r_fixed = fused_by_class(compsB, CB, labels(CB, None), {}, fixed)
    r_qdep = fused_by_class(compsB, CB, labels(CB, None), w_q, fixed)
    r_shuf = fused_by_class(compsB, CB, labels(CB, 8), w_s, fixed)
    res = {"fixed (R7a)": report(r_fixed), "query-dependent": report(r_qdep), "shuffled-class control": report(r_shuf)}
    for k, v in res.items():
        log.info(f"devB {k:24s} R@10={v['R@10']:.2f} R@50={v['R@50']:.2f} Avg={v['Avg']:.2f}")
    boot = {
        "qdep − fixed": paired_bootstrap(r_fixed, r_qdep, "Avg"),
        "qdep − shuffled": paired_bootstrap(r_shuf, r_qdep, "Avg"),
        "shuffled − fixed": paired_bootstrap(r_fixed, r_shuf, "Avg"),
    }
    for k, b in boot.items():
        log.info(f"devB Δ {k}: {b['diff']:+.2f} [{b['ci95'][0]:+.2f}, {b['ci95'][1]:+.2f}]")
    save_json({"weights_per_class": w_q, "weights_shuffled": w_s, "fixed": fixed, "devB": res, "bootstrap": boot}, PROJECT_ROOT / "outputs" / "results" / "r2_querydep.json")


if __name__ == "__main__":
    main()

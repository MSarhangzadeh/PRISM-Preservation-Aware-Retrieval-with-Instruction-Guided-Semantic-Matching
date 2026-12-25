#!/usr/bin/env python
"""Round III controlled study: intent-aware verification on IDENTICAL Stage I v2 top-100 pools.

--mode tune : devA only. New weights (w_E for the evidence term, w_P for preservation, w_X for controls)
              and the hinge (delta, tau) are chosen on devA; s1 = 1, e_loc = 0.2, s_dino = 0.2 are fixed
              at PRISM v2's frozen values. Writes configs/r3_systems_frozen.json.
--mode eval : any split with frozen params (devB = secondary development; others are confirmation /
              exploratory and must be declared in EXPERIMENTS.md BEFORE running). Paired bootstrap,
              subgroup breakdowns, reference-removed diagnostic, rank-equivalence check abs vs rel.

Lightness and colourfulness comparatives use measured CIELAB (chosen on devA, E-R3-3).
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import random

import numpy as np
import torch

from prism.attributes.components import attr_preservation
from prism.attributes.intent import parse_intent
from prism.datasets.splits import build_all_splits
from prism.evaluation.harness import load_config
from prism.evaluation.metrics import paired_bootstrap, rank_change_stats
from prism.localization.instruction import primary_edit_class
from prism.reranking.fusion import fuse, normalize
from prism.reranking.intent_scoring import AttrTable, IntentConfig, intent_components
from prism.reranking.study import evaluate
from prism.utils import PROJECT_ROOT, get_logger, save_json

from r2_attr_study import CATS, load_r2  # noqa: E402

log = get_logger("r3")
FROZEN = PROJECT_ROOT / "configs" / "r3_systems_frozen.json"
WE = [0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5]
WP = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
HINGE = [(0.0, 0.5), (0.5, 0.5), (1.0, 0.5), (0.0, 1.0), (0.5, 1.0), (1.0, 1.0)]
BASE = {"s1": 1.0, "e_loc": 0.2, "s_dino": 0.2}

# name -> (evidence key, preservation key, extra control key or None, uses hinge)
SYSTEMS = {
    "R3-A1 v3 parser, v2-style evidence": ("e_A1", "p_uni", None, False),
    "R3-A2 + prohibited values": ("e_A2", "p_uni", None, False),
    "R3-A3a + comparatives (absolute)": ("e_A3abs", "p_uni", None, False),
    "R3-A3 + comparatives (reference-relative)": ("e_A3rel", "p_uni", None, True),
    "R3-A4 explicit preservation only": ("e_A3rel", "p_explicit", None, True),
    "R3-A5 unspecified, uniform": ("e_A3rel", "p_unspec", None, True),
    "R3-A5c unspecified, confidence-weighted": ("e_A3rel", "p_conf", None, True),
    "R3-A6 edit-gated uniform preservation": ("e_A3rel", "p_uni_gated", None, True),
    "R3-A6c edit-gated confidence preservation": ("e_A3rel", "p_conf_gated", None, True),
    "R3-A6n no attribute preservation": ("e_A3rel", None, None, True),
    # A7 = selection rule (decided before devB): best devA system (A5) with every component whose removal costs
    # < 0.1 devA Avg dropped -> the reference-relative hinge (A3 - A3a = +0.01) is replaced by absolute comparatives
    "R3-A7 final candidate (absolute comparatives + unspecified agreement)": ("e_A3abs", "p_unspec", None, False),
    # controls
    "R3-C1 shuffled requirements": ("e_A3rel_shuf", "p_uni", None, True),
    "R3-C2 random family suppression (matched budget)": ("e_A3rel", "p_randsupp", None, True),
    "R3-C4 gate from shuffled requirements": ("e_A3rel", "p_uni_gated_shuf", None, True),
    "R3-C3 B2 + fixed identity penalty": ("e_attr", "attr_uniform", "id_pen", False),
}
FROZEN_V2 = {  # Round II frozen systems, re-scored on the same caches (no tuning)
    "R3-B0 Stage I v2": "R0 Stage I v2",
    "R3-B1 PRISM v2 (frozen)": "R7a +edit +attr-edit +DINO +attr-selective",
    "R3-B2 simplified v2 (uniform agreement)": "R7u +edit +attr-edit +DINO +attr-uniform",
    "R3-B3 v2 without attribute agreement": "R7 +edit +attr-edit +DINO",
}


def build(split: str, hinges, lab: bool = True) -> tuple[dict, dict]:
    """Components per category: Round II cache terms + v3 intent terms for each hinge setting."""
    splits, _ = build_all_splits(load_config(), which=(split,))
    C = load_r2(split)
    T: dict = {}
    for cat in CATS:
        cc = C[cat]
        sp = splits[f"{split}_{cat}"]
        gi = sp.gallery_index()
        ref = torch.tensor([gi[q.reference] for q in sp.queries])
        assert torch.equal(torch.tensor([gi[q.target] for q in sp.queries]), cc.tgt_idx.cpu())
        tab = AttrTable(split, cat)
        intents = [parse_intent(t) for t in cc.instructions]
        rng = random.Random(0)
        perm = list(range(len(intents)))
        rng.shuffle(perm)
        shuf = [intents[j] for j in perm]
        mod = cc.extra["attr_mod"].cpu()
        keep_v2 = (~mod).float()
        t = {
            "s1": cc.s1.cpu(), "e_loc": cc.e_loc_abs.cpu(), "s_dino": cc.s_dino.cpu(), "e_attr": cc.extra["e_attr"].cpu(),
            "attr_selective": attr_preservation(cc, keep_v2.to(cc.s1.device)).cpu(),
            "attr_uniform": attr_preservation(cc, torch.ones_like(keep_v2).to(cc.s1.device)).cpu(),
            "id_pen": -(cc.s_img.cpu() >= 0.95).float(),
        }
        for (d, tau) in hinges:
            icfg = IntentConfig(delta=d, tau=tau, lab_lightness=lab, lab_colorfulness=lab)
            comp = intent_components(tab, cc.pool.cpu(), ref, cc.instructions, icfg, intents)
            sh = intent_components(tab, cc.pool.cpu(), ref, cc.instructions, icfg, shuf)
            tag = f"@{d}/{tau}"
            for k in ("e_A3rel", "sat", "p_uni_gated", "p_conf_gated"):
                t[k + tag] = comp[k]
            t["e_A3rel_shuf" + tag] = sh["e_A3rel"]
            t["p_uni_gated_shuf" + tag] = comp["p_uni"] * sh["sat"]
            if "e_A1" not in t:
                for k in ("e_A1", "e_A2", "e_A3abs", "p_uni", "p_unspec", "p_conf", "p_explicit", "e_req", "e_proh"):
                    t[k] = comp[k]
                # random family suppression with the same number of suppressed families as the instruction
                g = torch.Generator().manual_seed(0)
                bc, um = comp["bc"], comp["unspec_mask"][:, 0, :]
                rs = torch.ones_like(um)
                nsup = (1 - um).sum(1).long()
                for i in range(um.shape[0]):
                    if nsup[i] > 0:
                        rs[i, torch.randperm(um.shape[1], generator=g)[: int(nsup[i])]] = 0
                t["p_randsupp"] = (bc * rs[:, None, :]).sum(-1) / rs.sum(-1, keepdim=True).clamp_min(1)
        T[cat] = t
        meta = {"intents": intents, "ref": ref, "sp": sp}
        T[cat]["_meta"] = meta
    return C, T


class Method:
    def __init__(self, T, C):
        self.T = T
        self.cat_of = {id(v): k for k, v in C.items()}

    def __call__(self, weights: dict):
        def m(cc):
            t = self.T[self.cat_of[id(cc)]]
            return fuse({k: t[k] for k in weights}, weights)

        return m


def system_weights(name: str, wE: float, wP: float, hinge, wX: float = 0.0) -> dict:
    ek, pk, xk, uses_h = SYSTEMS[name]
    tag = f"@{hinge[0]}/{hinge[1]}" if uses_h else ""
    w = dict(BASE)
    w[ek + (tag if ek in ("e_A3rel", "e_A3rel_shuf") else "")] = wE
    if pk:
        w[pk + (tag if pk.endswith("gated") or pk.endswith("gated_shuf") else "")] = wP
    if xk:
        w[xk] = wX
    return w


def tune(C, T, only=None) -> dict:
    """The hinge (delta, tau) belongs to the evidence term: it is tuned once with R3-A3 and then reused by
    every system built on that evidence term (only their own weights are tuned)."""
    meth = Method(T, C)
    out = {}
    hinge_a3 = None
    for name, (ek, pk, xk, uses_h) in SYSTEMS.items():
        if only and name not in only:
            continue
        best = (-1, None)
        if xk:
            grid = [(0.0, 0.0, (0.0, 0.5), wx) for wx in (0.1, 0.2, 0.3, 0.5, 1.0, 2.0)]
        else:
            hs = HINGE if (uses_h and hinge_a3 is None) else ([hinge_a3] if uses_h else [(0.0, 0.5)])
            grid = itertools.product(WE, WP if pk else [0.0], hs, [0.0])
        for wE, wP, h, wX in grid:
            if xk:  # identity-penalty control: B2's frozen weights + tuned penalty only
                w = {**json.loads((PROJECT_ROOT / "configs" / "r2_systems_frozen.json").read_text())["systems"]["R7u +edit +attr-edit +DINO +attr-uniform"]["weights"], "id_pen": wX}
            else:
                w = system_weights(name, wE, wP, h)
            rep, _ = evaluate(C, meth(w))
            if rep["macro"]["Avg"] > best[0]:
                best = (rep["macro"]["Avg"], {"weights": w, "wE": wE, "wP": wP, "hinge": list(h), "wX": wX})
            if xk:
                continue
        out[name] = {**best[1], "devA_Avg": best[0]}
        if name.startswith("R3-A3 "):
            hinge_a3 = tuple(best[1]["hinge"])
        log.info(f"tuned {name:52s} devA Avg={best[0]:.2f} {best[1]['weights']}")
    return out


def subgroups(T, cat) -> dict[str, np.ndarray]:
    its = T[cat]["_meta"]["intents"]
    instr = [it.text for it in its]
    ec = [primary_edit_class(s) for s in instr]
    g = {
        "negation": np.array([bool(it.prohibited) or it.negation_cue for it in its]),
        "comparative": np.array([bool(it.comparatives) for it in its]),
        "explicit_preservation": np.array([bool(it.preserved) or it.generic_preserve for it in its]),
        "no_parsed_requirement": np.array([not it.atoms for it in its]),
        "single_requirement": np.array([len(it.atoms) == 1 for it in its]),
        "multiple_requirements": np.array([len(it.atoms) >= 2 for it in its]),
        "ambiguous_or_conflicting": np.array([bool(it.conflicts) for it in its]),
        "localized_only_edit (lexicon)": np.array([e == "localized-only" for e in ec]),
        "global_only_edit (lexicon)": np.array([e == "global-only" for e in ec]),
        "mixed_edit (lexicon)": np.array([e == "mixed" for e in ec]),
    }
    return g


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["tune", "eval"], required=True)
    ap.add_argument("--split", default="devA")
    ap.add_argument("--only", nargs="*", default=None, help="tune only these systems and merge into the frozen file")
    args = ap.parse_args()
    os.environ.setdefault("PRISM_DEVICE", "cpu")
    if args.mode == "tune":
        assert args.split == "devA", "tuning is devA-only"
        if args.only:
            old = json.loads(FROZEN.read_text())
            C, T = build("devA", [tuple(v["hinge"]) for v in old["systems"].values()][:1])
            old["systems"].update(tune(C, T, args.only))
            save_json(old, FROZEN)
            return
        C, T = build("devA", HINGE)
        res = tune(C, T)
        save_json({"tuned_on": "devA", "lab_for_lightness_colorfulness": True, "base_fixed": BASE, "systems": res}, FROZEN)
        return
    fr = json.loads(FROZEN.read_text())["systems"]
    hinges = sorted({tuple(v["hinge"]) for v in fr.values()})
    C, T = build(args.split, hinges)
    meth = Method(T, C)
    r2 = json.loads((PROJECT_ROOT / "configs" / "r2_systems_frozen.json").read_text())["systems"]
    allw = {k: {"s1": 1.0} if v == "R0 Stage I v2" else r2[v]["weights"] for k, v in FROZEN_V2.items()}
    allw.update({k: v["weights"] for k, v in fr.items()})
    results, ranks = {}, {}
    for name, w in allw.items():
        rep, rk = evaluate(C, meth(w))
        results[name] = rep
        ranks[name] = rk
        log.info(f"{name:52s} {args.split} R@10={rep['macro']['R@10']:.2f} R@50={rep['macro']['R@50']:.2f} Avg={rep['macro']['Avg']:.2f}")
    comps = [("R3-B0 Stage I v2", "R3-B1 PRISM v2 (frozen)"), ("R3-B1 PRISM v2 (frozen)", "R3-B2 simplified v2 (uniform agreement)")]
    comps += [("R3-B2 simplified v2 (uniform agreement)", n) for n in fr]
    comps += [("R3-A1 v3 parser, v2-style evidence", "R3-A2 + prohibited values"), ("R3-A2 + prohibited values", "R3-A3a + comparatives (absolute)"),
              ("R3-A3a + comparatives (absolute)", "R3-A3 + comparatives (reference-relative)"),
              ("R3-C1 shuffled requirements", "R3-A3 + comparatives (reference-relative)"),
              ("R3-A3 + comparatives (reference-relative)", "R3-A6 edit-gated uniform preservation"),
              ("R3-C4 gate from shuffled requirements", "R3-A6 edit-gated uniform preservation"),
              ("R3-C2 random family suppression (matched budget)", "R3-A5 unspecified, uniform"),
              ("R3-A3 + comparatives (reference-relative)", "R3-A5c unspecified, confidence-weighted"),
              ("R3-B0 Stage I v2", "R3-A3 + comparatives (reference-relative)"),
              ("R3-B1 PRISM v2 (frozen)", "R3-A7 final candidate (absolute comparatives + unspecified agreement)"),
              ("R3-B0 Stage I v2", "R3-A7 final candidate (absolute comparatives + unspecified agreement)"),
              ("R3-A5 unspecified, uniform", "R3-A7 final candidate (absolute comparatives + unspecified agreement)"),
              ("R3-A6n no attribute preservation", "R3-A7 final candidate (absolute comparatives + unspecified agreement)"),
              ("R3-C2 random family suppression (matched budget)", "R3-A7 final candidate (absolute comparatives + unspecified agreement)")]
    boot = {}
    for a, b in comps:
        if a in ranks and b in ranks:
            boot[f"{b} − {a}"] = {m: paired_bootstrap(ranks[a], ranks[b], m) for m in ("Avg", "R@10", "R@50")}
            x = boot[f"{b} − {a}"]["Avg"]
            log.info(f"Δ[{b[:44]} − {a[:44]}] Avg {x['diff']:+.2f} [{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}]")
    # subgroup breakdowns (sizes reported; small groups are descriptive only)
    sub = {}
    key_sys = ["R3-B0 Stage I v2", "R3-B1 PRISM v2 (frozen)", "R3-B2 simplified v2 (uniform agreement)", "R3-A1 v3 parser, v2-style evidence",
               "R3-A3 + comparatives (reference-relative)", "R3-A6 edit-gated uniform preservation",
               "R3-A7 final candidate (absolute comparatives + unspecified agreement)"]
    groups = {cat: subgroups(T, cat) for cat in CATS}
    for gname in groups[CATS[0]]:
        sub[gname] = {"n": int(sum(groups[c][gname].sum() for c in CATS))}
        for s in key_sys:
            if s not in ranks:
                continue
            r = np.concatenate([ranks[s][c][groups[c][gname]] for c in CATS])
            sub[gname][s] = {"R@10": float(np.mean(r <= 10) * 100), "R@50": float(np.mean(r <= 50) * 100)}
        for tag, a, b in (("A7_minus_B1_Avg", "R3-B1 PRISM v2 (frozen)", "R3-A7 final candidate (absolute comparatives + unspecified agreement)"),
                          ("A7_minus_B2_Avg", "R3-B2 simplified v2 (uniform agreement)", "R3-A7 final candidate (absolute comparatives + unspecified agreement)")):
            if a in ranks and b in ranks and sub[gname]["n"] >= 30:
                sub[gname][tag] = paired_bootstrap({c: ranks[a][c][groups[c][gname]] for c in CATS}, {c: ranks[b][c][groups[c][gname]] for c in CATS}, "Avg")
    # transitions and reference-removed diagnostic
    trans, refrm = {}, {}
    for s in key_sys:
        if s not in ranks:
            continue
        r0 = np.concatenate([ranks["R3-B0 Stage I v2"][c] for c in CATS])
        r1 = np.concatenate([ranks[s][c] for c in CATS])
        inpool = np.concatenate([C[c].target_in_pool.cpu().numpy() for c in CATS])
        trans[s] = {**rank_change_stats(r0, r1, inpool), "into_top10": int(((r0 > 10) & (r1 <= 10)).sum()), "out_of_top10": int(((r0 <= 10) & (r1 > 10)).sum())}
        rr = {}
        for c in CATS:
            fused = meth(allw[s])(C[c])
            order = torch.sort(fused, dim=1, descending=True, stable=True).indices
            top = torch.gather(C[c].pool, 1, order).cpu()
            ref = T[c]["_meta"]["ref"]
            tg = C[c].tgt_idx.cpu()
            tpos = torch.where((top == tg[:, None]).any(1), (top == tg[:, None]).float().argmax(1) + 1, torch.full_like(tg, 10**6))
            rpos = torch.where((top == ref[:, None]).any(1), (top == ref[:, None]).float().argmax(1) + 1, torch.full_like(tg, 10**6))
            rr[c] = {"ref_at_1": float((rpos == 1).float().mean() * 100), "R10_ref_removed": float((torch.where(rpos < tpos, tpos - 1, tpos) <= 10).float().mean() * 100)}
        refrm[s] = {k: float(np.mean([rr[c][k] for c in CATS])) for k in rr[CATS[0]]}
    # rank-equivalence check: absolute vs reference-relative comparatives
    eq = {}
    a, b = fr["R3-A3a + comparatives (absolute)"]["weights"], fr["R3-A3 + comparatives (reference-relative)"]["weights"]  # same weights except the term
    for c in CATS:
        fa = torch.sort(meth(a)(C[c]), dim=1, descending=True, stable=True).indices[:, :10]
        fb = torch.sort(meth(b)(C[c]), dim=1, descending=True, stable=True).indices[:, :10]
        has_cmp = torch.tensor([bool(it.comparatives) for it in T[c]["_meta"]["intents"]])
        eq[c] = {"frac_queries_top10_differs_(with_comparatives)": float((fa != fb).any(1)[has_cmp].float().mean())}
    out = {"split": args.split, "results": results, "bootstrap": boot, "subgroups": sub, "transitions": trans, "reference_removed_diagnostic": refrm, "abs_vs_rel": eq}
    save_json(out, PROJECT_ROOT / "outputs" / "results" / f"{args.split}_r3_study.json")
    np.savez_compressed(PROJECT_ROOT / "outputs" / "results" / f"{args.split}_r3_ranks.npz", **{f"{n}||{c}": ranks[n][c] for n in ranks for c in CATS})


if __name__ == "__main__":
    main()

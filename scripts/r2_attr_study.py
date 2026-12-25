#!/usr/bin/env python
"""Round II Gate 4/5 — attribute-selective preservation vs spatial masking, on identical Stage I v2 pools.

--mode tune  : devA; λ grids per system; writes configs/r2_systems_frozen.json
--mode eval  : devB (secondary dev) / devC (final, once) / val (exploratory); paired bootstrap.

Preservation variants (all with the same edit term and DINOv2 global structure term unless noted):
  attr-selective : mean Bhattacharyya agreement over families the instruction does NOT modify
  attr-uniform   : all families, every query (query-independent weights)
  attr-shuffled  : family weights of a random OTHER query of the same category (instruction
                   conditioning destroyed, weight statistics preserved)
  attr-randsupp  : suppress the same NUMBER of families as the instruction, chosen at random
  attr-coloronly : suppress colour iff the instruction modifies colour (all other families kept)
  attr-inverse   : ONLY the modified families (should be uninformative / harmful)
Spatial variants: dense MNN unmasked / v1 instruction mask / coverage-matched random mask.
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
from dataclasses import replace

import numpy as np
import torch

from prism.attributes.components import attr_preservation
from prism.attributes.ontology import FAMILY_NAMES
from prism.evaluation.metrics import paired_bootstrap, rank_change_stats
from prism.localization.instruction import primary_edit_class
from prism.reranking.components import load_component_cache
from prism.reranking.fusion import FallbackConfig, MaskConfig, fuse, prism_preserve, random_matched_masks
from prism.reranking.study import PreserveMemo, PrismConfig, edit_score, evaluate, target_zscore
from prism.utils import PROJECT_ROOT, get_logger, save_json

log = get_logger("r2_attr")
LAM = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
FROZEN = PROJECT_ROOT / "configs" / "r2_systems_frozen.json"
CATS = ("dress", "shirt", "toptee")
COLOR = FAMILY_NAMES.index("color")


def load_r2(split: str, K: int = 100) -> dict:
    import os

    dev = os.environ.get("PRISM_DEVICE", "cuda")
    C = {}
    for cat in CATS:
        fs = sorted(glob.glob(str(PROJECT_ROOT / "outputs" / "components" / f"{split}_{cat}_K{K}_r2_*.pt")))
        assert len(fs) == 1, fs
        C[cat] = load_component_cache(fs[0], device=dev)
    return C


def v1_mask_config() -> PrismConfig:
    fz = json.loads((PROJECT_ROOT / "configs" / "prism_frozen.json").read_text())["prism"]
    return PrismConfig(**{**fz, "mask": MaskConfig(**fz["mask"]), "fallback": FallbackConfig(**fz["fallback"])})


class Comps:
    """All candidate-level component tensors for one split, computed once."""

    def __init__(self, C: dict, seed: int = 0):
        self.C = C
        self.cat_of = {id(v): k for k, v in C.items()}
        pc = v1_mask_config()
        memo = PreserveMemo()
        g = torch.Generator().manual_seed(seed)
        self.t: dict[str, dict[str, torch.Tensor]] = {}
        for cat, cc in C.items():
            Q = cc.pool.shape[0]
            mod = cc.extra["attr_mod"].to(cc.s1.device)
            Fn = mod.shape[1]
            keep = (~mod).float()
            perm = torch.randperm(Q, generator=g).to(mod.device)
            rand_supp = torch.ones_like(keep)
            n_mod = mod.sum(1)
            for i in range(Q):
                k = int(n_mod[i])
                if k:
                    rand_supp[i, torch.randperm(Fn, generator=g)[:k]] = 0
            color_only = torch.ones_like(keep)
            color_only[:, COLOR] = (~mod[:, COLOR]).float()
            un = memo.unmasked(cat, cc, "mnn", True, 0.3)
            masked = prism_preserve(cc, "mnn", pc.mask, pc.fallback, True, 0.3, pres_unmasked=un)[0]
            rmask = prism_preserve(cc, "mnn", pc.mask, pc.fallback, True, 0.3, pres_unmasked=un, override_masks=random_matched_masks(cc, pc.mask, seed))[0]
            mod_c = mod[:, COLOR][:, None].to(cc.s1.device)
            self.t[cat] = {
                "s1": cc.s1,
                "e_loc": cc.e_loc_abs,
                "e_attr": cc.extra["e_attr"].to(cc.s1.device),
                "s_txt": cc.s_txt,
                "s_dino": cc.s_dino,
                "s_img": cc.s_img,
                "s_img_colorsel": torch.where(mod_c, cc.extra["s_img_nocolor"].to(cc.s1.device), cc.s_img),
                "dense": un,
                "dense_masked_v1": masked,
                "dense_masked_random": rmask,
                "attr_selective": attr_preservation(cc, keep),
                "attr_uniform": attr_preservation(cc, torch.ones_like(keep)),
                "attr_shuffled": attr_preservation(cc, keep[perm]),
                "attr_randsupp": attr_preservation(cc, rand_supp),
                "attr_coloronly": attr_preservation(cc, color_only),
                "attr_inverse": attr_preservation(cc, mod.float()),
            }

    def method(self, weights: dict[str, float]):
        def m(cc):
            t = self.t[self.cat_of[id(cc)]]
            return fuse({k: t[k] for k in weights}, weights)

        return m


SYSTEMS: dict[str, list[str]] = {
    # name -> components (s1 weight fixed to 1, others tuned on the LAM grid)
    "R0 Stage I v2": ["s1"],
    "R1 +edit(local)": ["s1", "e_loc"],
    "R2 +edit +DINO-global (v1-style global)": ["s1", "e_loc", "s_dino"],
    "R2b +DINO-global only": ["s1", "s_dino"],
    "R3 +edit +dense unmasked": ["s1", "e_loc", "dense"],
    "R4 +edit +dense v1 spatial mask (PRISM v1 Stage II)": ["s1", "e_loc", "dense_masked_v1"],
    "R5 +edit +dense random mask": ["s1", "e_loc", "dense_masked_random"],
    "R6 +edit +DINO +attr-selective": ["s1", "e_loc", "s_dino", "attr_selective"],
    "R6u +edit +DINO +attr-uniform": ["s1", "e_loc", "s_dino", "attr_uniform"],
    "R6s +edit +DINO +attr-shuffled": ["s1", "e_loc", "s_dino", "attr_shuffled"],
    "R6r +edit +DINO +attr-random-suppression": ["s1", "e_loc", "s_dino", "attr_randsupp"],
    "R6c +edit +DINO +attr-colour-only": ["s1", "e_loc", "s_dino", "attr_coloronly"],
    "R6i +edit +DINO +attr-inverse": ["s1", "e_loc", "s_dino", "attr_inverse"],
    "R6x +edit +attr-selective (no DINO)": ["s1", "e_loc", "attr_selective"],
    "R6m +edit +DINO +attr-selective +dense v1 mask": ["s1", "e_loc", "s_dino", "attr_selective", "dense_masked_v1"],
    "R7 +edit +attr-edit +DINO": ["s1", "e_loc", "e_attr", "s_dino"],
    "R7a +edit +attr-edit +DINO +attr-selective": ["s1", "e_loc", "e_attr", "s_dino", "attr_selective"],
    "R7u +edit +attr-edit +DINO +attr-uniform": ["s1", "e_loc", "e_attr", "s_dino", "attr_uniform"],
    "R7s +edit +attr-edit +DINO +attr-shuffled": ["s1", "e_loc", "e_attr", "s_dino", "attr_shuffled"],
    "R8 +edit +DINO +CLIP-img colour-selective": ["s1", "e_loc", "s_dino", "s_img_colorsel"],
    "R8u +edit +DINO +CLIP-img": ["s1", "e_loc", "s_dino", "s_img"],
}


def tune(comps: Comps, only: list[str] | None = None) -> dict:
    out = {}
    for name, keys in SYSTEMS.items():
        if only and name not in only:
            continue
        free = [k for k in keys if k != "s1"]
        best = (-1.0, None)
        for vals in itertools.product(*[LAM] * len(free)) if free else [()]:
            w = {"s1": 1.0, **dict(zip(free, vals))}
            rep, _ = evaluate(comps.C, comps.method(w))
            if rep["macro"]["Avg"] > best[0]:
                best = (rep["macro"]["Avg"], w)
        out[name] = {"weights": best[1], "devA_Avg": best[0]}
        log.info(f"tuned {name:52s} devA Avg={best[0]:.2f} {best[1]}")
    return out


COMPARISONS = [
    ("R0 Stage I v2", "R1 +edit(local)"),
    ("R1 +edit(local)", "R2 +edit +DINO-global (v1-style global)"),
    ("R2 +edit +DINO-global (v1-style global)", "R3 +edit +dense unmasked"),
    ("R3 +edit +dense unmasked", "R4 +edit +dense v1 spatial mask (PRISM v1 Stage II)"),
    ("R5 +edit +dense random mask", "R4 +edit +dense v1 spatial mask (PRISM v1 Stage II)"),
    ("R2 +edit +DINO-global (v1-style global)", "R6 +edit +DINO +attr-selective"),
    ("R6u +edit +DINO +attr-uniform", "R6 +edit +DINO +attr-selective"),
    ("R6s +edit +DINO +attr-shuffled", "R6 +edit +DINO +attr-selective"),
    ("R6r +edit +DINO +attr-random-suppression", "R6 +edit +DINO +attr-selective"),
    ("R6c +edit +DINO +attr-colour-only", "R6 +edit +DINO +attr-selective"),
    ("R4 +edit +dense v1 spatial mask (PRISM v1 Stage II)", "R6 +edit +DINO +attr-selective"),
    ("R2 +edit +DINO-global (v1-style global)", "R7 +edit +attr-edit +DINO"),
    ("R6 +edit +DINO +attr-selective", "R7a +edit +attr-edit +DINO +attr-selective"),
    ("R8u +edit +DINO +CLIP-img", "R8 +edit +DINO +CLIP-img colour-selective"),
    ("R7u +edit +attr-edit +DINO +attr-uniform", "R7a +edit +attr-edit +DINO +attr-selective"),
    ("R7s +edit +attr-edit +DINO +attr-shuffled", "R7a +edit +attr-edit +DINO +attr-selective"),
    ("R0 Stage I v2", "R7a +edit +attr-edit +DINO +attr-selective"),
    ("R4 +edit +dense v1 spatial mask (PRISM v1 Stage II)", "R7a +edit +attr-edit +DINO +attr-selective"),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["tune", "eval"], required=True)
    ap.add_argument("--split", default="devA")
    ap.add_argument("--only", default="", help="tune only these systems (comma-separated prefixes) and merge into the frozen file")
    args = ap.parse_args()
    split = "devA" if args.mode == "tune" else args.split
    C = load_r2(split)
    comps = Comps(C)
    # component diagnostics (target z within pool)
    diag = {k: float(np.mean([target_zscore(C[c], comps.t[c][k]) for c in CATS])) for k in comps.t["dress"]}
    log.info(f"{split} target_z: " + ", ".join(f"{k}={v:+.3f}" for k, v in diag.items()))
    if args.mode == "tune":
        only = [n for n in SYSTEMS if any(n.startswith(p) for p in args.only.split(",") if p)] if args.only else None
        fr = tune(comps, only)
        if only and FROZEN.exists():
            old = json.loads(FROZEN.read_text())
            old["systems"].update(fr)
            fr = old["systems"]
        save_json({"tuned_on": "devA", "systems": fr, "diag_target_z": diag}, FROZEN)
        return
    fr = json.loads(FROZEN.read_text())["systems"]
    res, ranks = {}, {}
    for name in SYSTEMS:
        rep, rk = evaluate(C, comps.method(fr[name]["weights"]))
        res[name] = {"weights": fr[name]["weights"], **rep}
        ranks[name] = rk
        log.info(f"{name:52s} {split} R@10={rep['macro']['R@10']:.2f} R@50={rep['macro']['R@50']:.2f} Avg={rep['macro']['Avg']:.2f}")
    boot = {}
    for a, b in COMPARISONS:
        boot[f"{b}  vs  {a}"] = {m: paired_bootstrap(ranks[a], ranks[b], m) for m in ("Avg", "R@10", "R@50")}
        d = boot[f"{b}  vs  {a}"]["Avg"]
        log.info(f"Δ[{b[:40]} − {a[:40]}] Avg {d['diff']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}]")
    # per edit-class breakdown
    per_class = {}
    for cls in ("localized-only", "mixed", "global-only", "other"):
        per_class[cls] = {}
        for name in SYSTEMS:
            rr = np.concatenate([ranks[name][c][np.array([primary_edit_class(t) == cls for t in C[c].instructions])] for c in CATS])
            if len(rr):
                per_class[cls][name] = {"n": int(len(rr)), "R@10": float(np.mean(rr <= 10) * 100), "R@50": float(np.mean(rr <= 50) * 100)}
    changes = {c: rank_change_stats(ranks["R0 Stage I v2"][c], ranks["R6 +edit +DINO +attr-selective"][c], C[c].target_in_pool.cpu().numpy()) for c in CATS}
    save_json({"split": split, "results": res, "bootstrap": boot, "per_edit_class": per_class, "diag_target_z": diag, "rank_changes_R0_to_R6": changes}, PROJECT_ROOT / "outputs" / "results" / f"{split}_r2_attr.json")
    np.savez_compressed(PROJECT_ROOT / "outputs" / "results" / f"{split}_r2_ranks.npz", **{f"{n}||{c}": r for n, rk in ranks.items() for c, r in rk.items()})


if __name__ == "__main__":
    main()

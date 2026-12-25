#!/usr/bin/env python
"""DIAGNOSTIC (not the benchmark protocol): how often does each frozen system rank the REFERENCE image
itself at the top, and what would R@10 be if only that exact image were removed from the ranking?

The official FashionIQ protocol (CLIP4Cir / Pic2Word / SEARLE / LinCIR code) keeps the reference in the
gallery; every number in the report follows that protocol. Preservation-type terms reward an exact copy of
the reference by construction, so this quantifies how much of their effect is spent on the reference.
Only the exact reference ASIN is removed; near-duplicate product photos are not.

    PRISM_DEVICE=cpu PYTHONPATH=src:scripts python scripts/reference_in_gallery.py --split devC
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from prism.datasets.splits import build_all_splits
from prism.evaluation.harness import load_config
from prism.reranking.fusion import FallbackConfig, MaskConfig, fuse
from prism.reranking.study import PrismConfig
from prism.utils import PROJECT_ROOT, get_logger, save_json

from dev_rerank_study import load as load_v1  # noqa: E402
from r2_attr_study import CATS, Comps, load_r2  # noqa: E402
from run_ablations import Systems  # noqa: E402

log = get_logger("refgal")
V2_SYSTEMS = ["R0 Stage I v2", "R2 +edit +DINO-global (v1-style global)", "R4 +edit +dense v1 spatial mask (PRISM v1 Stage II)",
              "R7 +edit +attr-edit +DINO", "R7a +edit +attr-edit +DINO +attr-selective", "R7u +edit +attr-edit +DINO +attr-uniform"]


def stats(top: np.ndarray, ref: np.ndarray, tgt: np.ndarray) -> dict:
    """top: [Q, K] gallery indices in ranked order."""
    Q, K = top.shape
    rpos = np.array([np.flatnonzero(top[i] == ref[i])[0] + 1 if (top[i] == ref[i]).any() else K + 1 for i in range(Q)])
    tpos = np.array([np.flatnonzero(top[i] == tgt[i])[0] + 1 if (top[i] == tgt[i]).any() else 10**6 for i in range(Q)])
    tpos_rm = np.where(rpos < tpos, tpos - 1, tpos)
    return {"ref_at_1": float(np.mean(rpos == 1) * 100), "ref_in_top10": float(np.mean(rpos <= 10) * 100), "ref_in_pool": float(np.mean(rpos <= K) * 100),
            "R10": float(np.mean(tpos <= 10) * 100), "R10_ref_removed": float(np.mean(tpos_rm <= 10) * 100),
            "R50": float(np.mean(tpos <= 50) * 100), "R50_ref_removed": float(np.mean(tpos_rm <= 50) * 100)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="devC")
    args = ap.parse_args()
    splits, _ = build_all_splits(load_config(), which=(args.split,))
    C2 = load_r2(args.split)
    comps = Comps(C2)
    sysw = json.loads((PROJECT_ROOT / "configs" / "r2_systems_frozen.json").read_text())["systems"]
    C1 = load_v1(args.split, 100, None)
    fz = json.loads((PROJECT_ROOT / "configs" / "prism_frozen.json").read_text())["prism"]
    base = PrismConfig(**{**fz, "mask": MaskConfig(**fz["mask"]), "fallback": FallbackConfig(**fz["fallback"])})
    reg = Systems(C1, base).registry()
    f1 = json.loads((PROJECT_ROOT / "configs" / "ablations_frozen.json").read_text())["systems"]["A8 PRISM (full)"]["params"]
    out: dict = {"split": args.split, "note": "diagnostic; reported benchmark numbers keep the reference in the gallery", "per_category": {}}
    for cat in CATS:
        sp = splits[f"{args.split}_{cat}"]
        gi = sp.gallery_index()
        ref = np.array([gi[q.reference] for q in sp.queries])
        tgt = np.array([gi[q.target] for q in sp.queries])
        cc2, cc1 = C2[cat], C1[cat]
        assert np.array_equal(tgt, cc2.tgt_idx.cpu().numpy())
        t = comps.t[cat]
        res = {}
        for name in V2_SYSTEMS:
            w = sysw[name]["weights"]
            fv = fuse({k: t[k] for k in w}, w)
            o = torch.sort(fv, dim=1, descending=True, stable=True).indices
            res[name] = stats(torch.gather(cc2.pool, 1, o).cpu().numpy(), ref, tgt)
        fv1 = reg["A8 PRISM (full)"][1](**f1)(cc1)
        o1 = torch.sort(fv1, dim=1, descending=True, stable=True).indices
        res["PRISM v1 (own pool)"] = stats(torch.gather(cc1.pool, 1, o1).cpu().numpy(), ref, tgt)
        res["v1 Stage I (own pool)"] = stats(cc1.pool.cpu().numpy(), ref, tgt)
        res["n_ref_equals_target"] = int((ref == tgt).sum())
        out["per_category"][cat] = res
    names = V2_SYSTEMS + ["v1 Stage I (own pool)", "PRISM v1 (own pool)"]
    out["macro"] = {n: {k: float(np.mean([out["per_category"][c][n][k] for c in CATS])) for k in out["per_category"][CATS[0]][n]} for n in names}
    lines = [f"# Reference-in-gallery diagnostic — {args.split} (NOT the benchmark protocol)", "",
             "| System | ref @1 (%) | ref in top-10 (%) | R@10 | R@10 ref removed | R@50 | R@50 ref removed |", "|---|---|---|---|---|---|---|"]
    for n in names:
        m = out["macro"][n]
        lines.append(f"| {n} | {m['ref_at_1']:.1f} | {m['ref_in_top10']:.1f} | {m['R10']:.2f} | {m['R10_ref_removed']:.2f} | {m['R50']:.2f} | {m['R50_ref_removed']:.2f} |")
    md = "\n".join(lines)
    print(md)
    save_json(out, PROJECT_ROOT / "outputs" / "results" / f"{args.split}_reference_in_gallery.json")
    (PROJECT_ROOT / "outputs" / "results" / f"{args.split}_reference_in_gallery.md").write_text(md + "\n")


if __name__ == "__main__":
    main()

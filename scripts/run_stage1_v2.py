#!/usr/bin/env python
"""Gate 2 — literature-based Stage I (textual inversion + PDV-F), tuned on devA, checked on devB.

Usage:
  python scripts/run_stage1_v2.py --mode tune               # devA grid, writes configs/stage1_v2.json
  python scripts/run_stage1_v2.py --mode eval --split devB  # frozen config vs S0, bootstrap, cand. recall
Composed queries are cached per split in artifacts/stage1_cache/.
"""
from __future__ import annotations

import argparse
import itertools
import json

import numpy as np
import torch

from prism.evaluation.harness import build_context, evaluate_scores, load_config, report
from prism.evaluation.metrics import paired_bootstrap
from prism.retrieval.first_stage import clip_sum, format_texts
from prism.retrieval.textual_inversion import composed_queries, load_phi, pdv_f, ref_unnormalised
from prism.utils import PROJECT_ROOT, get_logger, save_json, set_seed

log = get_logger("stage1_v2")
KS = (50, 100, 200, 500)
FROZEN = PROJECT_ROOT / "configs" / "stage1_v2.json"


def ref_lastin(ctx, bank) -> torch.Tensor:
    sidx = ctx.store.index()
    rows = np.array([sidx[q.reference] for q in bank.queries])
    order = np.argsort(rows)
    arr = ctx.store.array("clip_lastin")
    x = np.empty((len(rows), 257, 1024), dtype=np.float16)
    x[order] = arr[rows[order]]
    return torch.from_numpy(x).to(bank.device)


def queries_for(ctx, split: str, cat: str, method: str):
    path = PROJECT_ROOT / "artifacts" / "stage1_cache" / f"{split}_{cat}_{method}.pt"
    bank = ctx.banks[f"{split}_{cat}"]
    if path.exists():
        d = torch.load(path, map_location=bank.device)  # cached composed queries (device follows the bank)
        return d["comp"], d["base"]
    phi = load_phi(method, str(bank.device))
    li = ref_lastin(ctx, bank)
    ref_u = torch.cat([ref_unnormalised(ctx.clip.model, li[i : i + 32]) for i in range(0, len(li), 32)])
    comp, base = composed_queries(ctx.clip, phi, ref_u, [q.captions for q in bank.queries], batch=64)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"comp": comp.cpu(), "base": base.cpu()}, path)
    return comp, base


def stage1_scores(ctx, split: str, cat: str, spec: dict) -> torch.Tensor:
    """Full-gallery Stage I scores [Q,G] for a config dict."""
    bank = ctx.banks[f"{split}_{cat}"]
    if spec["method"] == "S0":
        T = ctx.text_cache.encode(format_texts(bank, "{caption}"), bank.device)
        return clip_sum(bank, T, 0.3)
    comp, base = queries_for(ctx, split, cat, spec["phi"])
    img = bank.clip_g[bank.ref_idx]
    if spec["method"] == "alone":
        q = comp
    elif spec["method"] == "pdvf":
        q = pdv_f(base, comp, img, spec["a_i"], spec["a_t"], spec["beta"])
    elif spec["method"] == "chord":
        return chord_scores(bank.clip_g, comp, base, img, spec["lam"])
    elif spec["method"] == "fuse":
        T = ctx.text_cache.encode(format_texts(bank, "{caption}"), bank.device)
        return (1 - spec["w"]) * clip_sum(bank, T, 0.3) + spec["w"] * (comp @ bank.clip_g.T)
    else:
        raise ValueError(spec)
    return q @ bank.clip_g.T


@torch.no_grad()
def chord_scores(G: torch.Tensor, comp, base, img, lam: float, batch: int = 32) -> torch.Tensor:
    """Chord (Kwon, PACT, arXiv 2609.31202 Eq. 12): cos(q,g) + λ·cos(q − q0, g − r); the
    reference-relative term is 0 for a gallery item identical to the reference (App. D.1)."""
    out = comp @ G.T
    dq = torch.nn.functional.normalize(comp - base, dim=-1)
    for i in range(0, len(comp), batch):
        d = G[None].half() - img[i : i + batch, None].half()  # [B,G,D]
        n = d.float().norm(dim=-1).clamp_min(1e-6)
        rel = torch.einsum("bgd,bd->bg", d, dq[i : i + batch].half()).float() / n
        rel = torch.where(n > 1e-4, rel, torch.zeros_like(rel))
        out[i : i + batch] += lam * rel
    return out


def evaluate(ctx, split, spec):
    ranks = {c: evaluate_scores(ctx.banks[f"{split}_{c}"], stage1_scores(ctx, split, c, spec)) for c in ("dress", "shirt", "toptee")}
    rep = report(ranks)
    rep["cand_recall"] = {k: float(np.mean([np.mean(r <= k) * 100 for r in ranks.values()])) for k in KS}
    return rep, ranks


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["tune", "eval", "chord"], required=True)
    ap.add_argument("--split", default="devA")
    args = ap.parse_args()
    set_seed(0)
    cfg = load_config()
    import os

    DEV = os.environ.get("PRISM_DEVICE", "cuda")
    if args.mode == "chord":  # published baseline: tune λ on devA, report devB; does not touch stage1_v2.json
        out = {}
        ctxA = build_context(cfg, splits=("devA",), dense=False)
        grid = [0.1, 0.2, 0.34, 0.5, 0.75, 1.0]
        tuned = {lam: evaluate(ctxA, "devA", {"method": "chord", "phi": "lincir", "lam": lam})[0]["macro"]["Avg"] for lam in grid}
        lam = max(tuned, key=tuned.get)
        log.info(f"Chord devA Avg by λ: {tuned} -> λ={lam}")
        del ctxA
        ctxB = build_context(cfg, splits=(args.split,), dense=False)
        rep, rk = evaluate(ctxB, args.split, {"method": "chord", "phi": "lincir", "lam": lam})
        rep0, rk0 = evaluate(ctxB, args.split, {"method": "S0"})
        fz = json.loads(FROZEN.read_text())
        rep2, rk2 = evaluate(ctxB, args.split, fz["stage1"])
        for n, r in [("S0", rep0), (f"LinCIR+Chord λ={lam}", rep), ("PDV-F(LinCIR)", rep2)]:
            log.info(f"{args.split} {n:22s} R@10={r['macro']['R@10']:.2f} R@50={r['macro']['R@50']:.2f} Avg={r['macro']['Avg']:.2f} cand={ {k: round(v, 1) for k, v in r['cand_recall'].items()} }")
        b = paired_bootstrap(rk, rk2, "Avg")
        log.info(f"Δ PDV-F − Chord Avg {b['diff']:+.2f} {b['ci95']}")
        save_json({"devA_by_lambda": tuned, "lambda": lam, "chord": rep, "S0": rep0, "pdvf": rep2, "pdvf_minus_chord": b}, PROJECT_ROOT / "outputs" / "results" / f"{args.split}_stage1_chord.json")
        return
    split = "devA" if args.mode == "tune" else args.split
    ctx = build_context(cfg, splits=(split,), dense=False, device=DEV)
    if args.mode == "tune":
        rows = []
        specs = [{"method": "S0"}] + [{"method": "alone", "phi": p} for p in ("lincir", "searle")]
        specs += [{"method": "fuse", "phi": "lincir", "w": w} for w in (0.2, 0.3, 0.4, 0.5, 0.6)]
        for p in ("lincir", "searle"):
            for a_i, a_t, beta in itertools.product((0.9, 1.0, 1.1, 1.2, 1.3), (0.6, 0.8, 1.0, 1.2), (0.4, 0.5, 0.6, 0.7)):
                specs.append({"method": "pdvf", "phi": p, "a_i": a_i, "a_t": a_t, "beta": beta})
        for spec in specs:
            rep, _ = evaluate(ctx, split, spec)
            rows.append({"spec": spec, **{k: rep["macro"][k] for k in ("R@10", "R@50", "Avg")}, "cand_recall": rep["cand_recall"]})
        best = max(rows, key=lambda r: r["Avg"])
        best_of = {name: max((r for r in rows if r["spec"]["method"] == m and r["spec"].get("phi", "lincir") == p), key=lambda r: r["Avg"]) for name, m, p in [("S0", "S0", "lincir"), ("lincir_alone", "alone", "lincir"), ("searle_alone", "alone", "searle"), ("fuse_lincir", "fuse", "lincir"), ("pdvf_lincir", "pdvf", "lincir"), ("pdvf_searle", "pdvf", "searle")]}
        for k, r in best_of.items():
            log.info(f"{k:14s} devA R@10={r['R@10']:.2f} R@50={r['R@50']:.2f} Avg={r['Avg']:.2f} cand={r['cand_recall']} {r['spec']}")
        save_json({"tuned_on": "devA", "n_configs": len(rows), "best": best, "best_of": best_of, "all": rows}, PROJECT_ROOT / "outputs" / "results" / "devA_stage1_v2.json")
        save_json({"stage1": best["spec"], "baselines": {k: v["spec"] for k, v in best_of.items()}}, FROZEN)
        ctx.text_cache.save()
        return
    fz = json.loads(FROZEN.read_text())
    res, ranks = {}, {}
    for name, spec in fz["baselines"].items():
        rep, rk = evaluate(ctx, split, spec)
        res[name] = {"spec": spec, **rep}
        ranks[name] = rk
        log.info(f"{name:14s} {split} R@10={rep['macro']['R@10']:.2f} R@50={rep['macro']['R@50']:.2f} Avg={rep['macro']['Avg']:.2f} cand={ {k: round(v, 1) for k, v in rep['cand_recall'].items()} }")
    boot = {}
    for name in res:
        if name != "S0":
            boot[name] = {m: paired_bootstrap(ranks["S0"], ranks[name], m) for m in ("R@10", "R@50", "Avg")}
            b = boot[name]
            log.info(f"Δ {name} − S0: R@10 {b['R@10']['diff']:+.2f} {b['R@10']['ci95']}  R@50 {b['R@50']['diff']:+.2f} {b['R@50']['ci95']}")
    # complementarity of candidate sets: target found within top-K by S0, new, either
    comp = {}
    for K in KS:
        a = np.concatenate([ranks["S0"][c] <= K for c in ranks["S0"]])
        b = np.concatenate([ranks["pdvf_lincir"][c] <= K for c in ranks["S0"]])
        comp[K] = {"S0": float(a.mean() * 100), "pdvf_lincir": float(b.mean() * 100), "union": float((a | b).mean() * 100), "only_S0": float((a & ~b).mean() * 100), "only_new": float((~a & b).mean() * 100)}
    log.info(f"complementarity {comp}")
    save_json({"split": split, "results": res, "bootstrap_vs_S0": boot, "complementarity": comp}, PROJECT_ROOT / "outputs" / "results" / f"{split}_stage1_v2.json")
    np.savez_compressed(PROJECT_ROOT / "outputs" / "results" / f"{split}_stage1_v2_ranks.npz", **{f"{n}||{c}": r for n, rk in ranks.items() for c, r in rk.items()})


if __name__ == "__main__":
    main()

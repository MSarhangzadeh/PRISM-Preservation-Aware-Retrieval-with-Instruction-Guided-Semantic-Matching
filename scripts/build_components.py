#!/usr/bin/env python
"""Build and persist Stage II ComponentCaches for a split (all three categories).

Stage I config is read from the development tuning result (outputs/results/devA_first_stage.json)
unless overridden, so devA, devB and val share an identical, frozen Stage I.

Usage: python scripts/build_components.py --split devA --K 100 [--variant clearclip]
"""
from __future__ import annotations

import argparse
import json
import time

import torch

from prism.evaluation.harness import build_context, load_config
from prism.reranking.components import compute_components
from prism.utils import PROJECT_ROOT, get_logger, save_json, set_seed, stable_hash

log = get_logger("components")


def stage1_config(cfg: dict) -> dict:
    p = PROJECT_ROOT / "outputs" / "results" / "devA_first_stage.json"
    if p.exists():
        ch = json.loads(p.read_text())["chosen_stage1"]
        return {"method": ch["method"], "text_template": ch["text_template"], "alpha": ch["alpha"]}
    return {"method": cfg["first_stage"]["method"], "text_template": cfg["first_stage"]["text_template"], "alpha": cfg["first_stage"]["alpha"]}


def cache_path(split: str, cat: str, K: int, meta: dict):
    return PROJECT_ROOT / "outputs" / "components" / f"{split}_{cat}_K{K}_{stable_hash(meta, 8)}.pt"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="devA")
    ap.add_argument("--K", type=int, default=100)
    ap.add_argument("--J", type=int, default=6)
    ap.add_argument("--variant", default=None)
    ap.add_argument("--radius", type=float, default=3.0)
    ap.add_argument("--phrase_template", default="{phrase}")
    ap.add_argument("--strategies", default="aligned,nn,local,mnn")
    ap.add_argument("--batch", type=int, default=16, help="queries per GPU batch (lower for large K)")
    ap.add_argument("--splits_family", default=None, help="split family to build (e.g. devC); defaults to --split")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    fs = stage1_config(cfg)
    variant = args.variant or cfg["encoders"]["dense_variant"]
    timings = {}
    clip = None
    for cat in ("dress", "shirt", "toptee"):
        ctx = build_context(cfg, splits=(args.split,), dense=True, categories=(cat,), with_clip=clip is None, dense_device="cpu")
        clip = clip or ctx.clip
        ctx.clip = clip
        ctx.text_cache.enc = clip
        bank = ctx.banks[f"{args.split}_{cat}"]
        strategies = tuple(args.strategies.split(","))
        meta = {"fs": fs, "K": args.K, "J": args.J, "variant": variant, "radius": args.radius, "pt": args.phrase_template}
        if strategies != ("aligned", "nn", "local", "mnn"):
            meta["strategies"] = list(strategies)
        out = cache_path(args.split, cat, args.K, meta)
        if out.exists():
            log.info(f"exists: {out.name}")
            continue
        torch.cuda.synchronize()
        t0 = time.time()
        cc = compute_components(
            bank, ctx.clip, ctx.text_cache, fs, K=args.K, J=args.J, dense_variant=variant, phrase_template=args.phrase_template, radius=args.radius,
            strategies=strategies,
            batch=args.batch,
            store_device="cpu",
        )
        torch.cuda.synchronize()
        timings[cat] = {"seconds": time.time() - t0, "n_queries": len(bank.queries), "K": args.K}
        ctx.text_cache.save()
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cc.to("cpu").__dict__, out)
        log.info(f"{cat}: target-in-pool {cc.target_in_pool.float().mean():.3f}  {timings[cat]}  -> {out.name}")
        del cc, bank, ctx
        torch.cuda.empty_cache()
    save_json(timings, PROJECT_ROOT / "outputs" / "benchmarks" / f"components_{args.split}_K{args.K}.json")


if __name__ == "__main__":
    main()

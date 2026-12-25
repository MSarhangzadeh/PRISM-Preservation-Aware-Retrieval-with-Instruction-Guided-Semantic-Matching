#!/usr/bin/env python
"""Round II ComponentCaches: Stage I v2 pools (PDV-F LinCIR, configs/stage1_v2.json) + attribute components.

Usage: python scripts/build_components_v2.py --split devA [--K 100] [--stage1 v2|S0]
"""
from __future__ import annotations

import argparse
import json
import time

import torch

from prism.attributes.components import attribute_components
from prism.attributes.selective import AttributeSpace
from prism.evaluation.harness import build_context, load_config
from prism.reranking.components import compute_components
from prism.utils import PROJECT_ROOT, get_logger, save_json, set_seed, stable_hash

from run_stage1_v2 import stage1_scores  # noqa: E402

log = get_logger("components_v2")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="devA")
    ap.add_argument("--K", type=int, default=100)
    ap.add_argument("--stage1", default="v2", choices=["v2", "S0"])
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()
    if args.split.startswith("devC"):
        man = json.loads((PROJECT_ROOT / "configs" / "devC_manifest.json").read_text())
        log.info(f"devC manifest sha256 {man['sha256']} (final confirmation build)")
    set_seed(0)
    cfg = load_config()
    spec = json.loads((PROJECT_ROOT / "configs" / "stage1_v2.json").read_text())["stage1"] if args.stage1 == "v2" else {"method": "S0"}
    cU = torch.load(PROJECT_ROOT / "artifacts" / "attributes" / "color_image_subspace_r16.pt")["U"]
    clip = None
    timings = {}
    for cat in ("dress", "shirt", "toptee"):
        meta = {"stage1": spec, "K": args.K, "J": 6, "variant": "clearclip", "radius": 3.0, "strategies": ["mnn"], "attr": "v1"}
        out = PROJECT_ROOT / "outputs" / "components" / f"{args.split}_{cat}_K{args.K}_r2_{stable_hash(meta, 8)}.pt"
        if out.exists():
            log.info(f"exists {out.name}")
            continue
        ctx = build_context(cfg, splits=(args.split,), dense=True, categories=(cat,), with_clip=clip is None, dense_device="cpu")
        clip = clip or ctx.clip
        ctx.clip = clip
        ctx.text_cache.enc = clip
        bank = ctx.banks[f"{args.split}_{cat}"]
        torch.cuda.synchronize()
        t0 = time.time()
        s_full = stage1_scores(ctx, args.split, cat, spec)
        cc = compute_components(bank, clip, ctx.text_cache, {"text_template": "{caption}", **spec}, K=args.K, strategies=("mnn",), batch=args.batch, s_full=s_full, store_device="cpu")
        del s_full
        space = AttributeSpace(clip.encode_text, cat)
        cc.extra = attribute_components(bank, cc, space, cU.cuda())
        cc.meta.update(meta)
        torch.cuda.synchronize()
        timings[cat] = {"seconds": time.time() - t0, "n_queries": len(bank.queries)}
        ctx.text_cache.save()
        torch.save(cc.to("cpu").__dict__, out)
        log.info(f"{cat}: target-in-pool {cc.target_in_pool.float().mean():.3f} {timings[cat]} -> {out.name}")
        del cc, bank, ctx
        torch.cuda.empty_cache()
    save_json(timings, PROJECT_ROOT / "outputs" / "benchmarks" / f"components_r2_{args.split}_K{args.K}_{args.stage1}.json")


if __name__ == "__main__":
    main()

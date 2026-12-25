#!/usr/bin/env python
"""Qualitative comparison Stage I v2 / PRISM v1 / PRISM v2 / PRISM v3 (frozen), rule-based selection, seed 0.

Buckets (per category, one query each, drawn with a fixed seed):
  v3_fix      : target in PRISM v3 top-10 but not in PRISM v2 top-10
  v3_hurt     : target in PRISM v2 top-10 but not in PRISM v3 top-10 (failure)
  negation_fix: as v3_fix, restricted to instructions with a prohibited requirement or negation cue
  both_miss   : target in the pool but outside top-10 of v2 and v3 (failure)
  no_pool     : target outside the top-100 pool (no reranker can help)
Each figure shows the parsed v3 intent (required / prohibited / comparative / preserved / unspecified).
Real computed rankings only; NOTE v1 ranks come from v1's own Stage I pool.
"""
from __future__ import annotations

import argparse
import json
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageOps

from prism.attributes.ontology import FAMILY_NAMES
from prism.datasets.splits import build_all_splits
from prism.evaluation.harness import load_config
from prism.reranking.fusion import FallbackConfig, MaskConfig, fuse
from prism.reranking.study import PrismConfig
from prism.utils import PROJECT_ROOT, save_json

from dev_rerank_study import load as load_v1  # noqa: E402
from r3_study import CATS, Method, build  # noqa: E402
from run_ablations import Systems  # noqa: E402


def thumb(path, size=150, color=None):
    im = Image.open(path).convert("RGB")
    im.thumbnail((size, size))
    canvas = Image.new("RGB", (size, size), "white")
    canvas.paste(im, ((size - im.size[0]) // 2, (size - im.size[1]) // 2))
    if color:
        canvas = ImageOps.expand(canvas.resize((size - 8, size - 8)), border=4, fill=color)
    return np.asarray(canvas)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="devC")
    args = ap.parse_args()
    cfg = load_config()
    splits, fiq = build_all_splits(cfg, which=(args.split,))
    v3 = json.loads((PROJECT_ROOT / "configs" / "prism_v3_frozen.json").read_text())
    C, T = build(args.split, [tuple([v3["intent_config"]["delta"], v3["intent_config"]["tau"]])])
    meth = Method(T, C)
    w2 = json.loads((PROJECT_ROOT / "configs" / "r2_systems_frozen.json").read_text())["systems"]["R7a +edit +attr-edit +DINO +attr-selective"]["weights"]
    C1 = load_v1(args.split, 100, None)
    fz = json.loads((PROJECT_ROOT / "configs" / "prism_frozen.json").read_text())["prism"]
    reg = Systems(C1, PrismConfig(**{**fz, "mask": MaskConfig(**fz["mask"]), "fallback": FallbackConfig(**fz["fallback"])})).registry()
    f1 = json.loads((PROJECT_ROOT / "configs" / "ablations_frozen.json").read_text())["systems"]["A8 PRISM (full)"]["params"]
    out_dir = PROJECT_ROOT / "outputs" / "figures" / f"qualitative_v3_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    manifest = []
    for cat in CATS:
        cc, cc1 = C[cat], C1[cat]
        sp = splits[f"{args.split}_{cat}"]
        gal = sp.gallery
        its = T[cat]["_meta"]["intents"]

        def top(fused, pool):
            return torch.gather(pool, 1, torch.sort(fused, dim=1, descending=True, stable=True).indices).cpu().numpy()

        L = {"Stage I v2": cc.pool.cpu().numpy(), "PRISM v1": top(reg["A8 PRISM (full)"][1](**f1)(cc1), cc1.pool),
             "PRISM v2": top(meth(w2)(cc), cc.pool), "PRISM v3": top(meth(v3["weights"])(cc), cc.pool)}
        tgt = cc.tgt_idx.cpu().numpy()

        def rank(lst, i):
            h = np.flatnonzero(lst[i] == tgt[i])
            return int(h[0]) + 1 if len(h) else 10**6

        R = {k: np.array([rank(v, i) for i in range(len(tgt))]) for k, v in L.items()}
        neg = np.array([bool(it.prohibited) or it.negation_cue for it in its])
        inpool = R["Stage I v2"] < 10**6
        buckets = {"v3_fix": np.flatnonzero((R["PRISM v3"] <= 10) & (R["PRISM v2"] > 10)),
                   "v3_hurt": np.flatnonzero((R["PRISM v2"] <= 10) & (R["PRISM v3"] > 10)),
                   "negation_fix": np.flatnonzero((R["PRISM v3"] <= 10) & (R["PRISM v2"] > 10) & neg),
                   "both_miss": np.flatnonzero(inpool & (R["PRISM v2"] > 10) & (R["PRISM v3"] > 10)),
                   "no_pool": np.flatnonzero(~inpool)}
        manifest.append({"category": cat, "bucket_sizes": {b: int(len(v)) for b, v in buckets.items()}, "n_queries": int(len(tgt))})
        for b, idx in buckets.items():
            if not len(idx):
                continue
            qi = rng.choice(list(idx))
            q, it = sp.queries[qi], its[qi]
            fig = plt.figure(figsize=(14, 9.4))
            gs = fig.add_gridspec(5, 6, width_ratios=[1.25, 1, 1, 1, 1, 1], height_ratios=[0.55, 1, 1, 1, 1])
            ax = fig.add_subplot(gs[1:3, 0]); ax.imshow(thumb(fiq.image_path(q.reference), 220)); ax.set_title("reference", fontsize=9); ax.axis("off")
            ax = fig.add_subplot(gs[3:5, 0]); ax.imshow(thumb(fiq.image_path(q.target), 220, "#1a9850")); ax.set_title("annotated target", fontsize=9); ax.axis("off")
            for ri, (name, lst) in enumerate(L.items()):
                for j in range(5):
                    ax = fig.add_subplot(gs[ri + 1, 1 + j])
                    a = gal[lst[qi][j]]
                    col = "#1a9850" if lst[qi][j] == tgt[qi] else ("#f46d43" if a == q.reference else None)
                    ax.imshow(thumb(fiq.image_path(a), 150, col)); ax.axis("off")
                    if j == 0:
                        r = R[name][qi]
                        ax.set_title(f"{name} (target rank {r if r < 10**6 else '>100'})", fontsize=8, loc="left")
            ax = fig.add_subplot(gs[0, :]); ax.axis("off")
            unspec = [f for f in FAMILY_NAMES if f not in it.mentioned and f not in it.preserved]
            ax.text(0, 0.5, f"[{cat}] \"{cc.instructions[qi]}\"\nv3 intent — required: {[a.key() for a in it.required] or '—'}  prohibited: {[a.key() for a in it.prohibited] or '—'}\n"
                            f"comparative: {[a.key() for a in it.comparatives] or '—'}  preserved: {sorted(it.preserved) or '—'}  unspecified (weak agreement): {', '.join(unspec) or '—'}",
                    fontsize=8.5, va="center", wrap=True)
            fig.suptitle(f"{args.split} · bucket '{b}' (rule-based, seed 0) · green = annotated target, orange = the reference itself", fontsize=9)
            fn = out_dir / f"{cat}_{b}_{qi}.png"
            fig.savefig(fn, dpi=105, bbox_inches="tight")
            plt.close(fig)
            manifest.append({"file": fn.name, "category": cat, "bucket": b, "qid": q.qid, "instruction": cc.instructions[qi], **{f"rank_{k}": int(v[qi]) for k, v in R.items()}})
    save_json(manifest, out_dir / "manifest.json")


if __name__ == "__main__":
    main()

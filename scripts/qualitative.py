#!/usr/bin/env python
"""Qualitative comparison figures: Stage I v2 vs PRISM v1 vs PRISM v2 (real computed evidence only).

Selection is transparent and rule-based (no hand picking): queries are bucketed by outcome and ONE
query per bucket and category is drawn with a fixed seed (0):
  fix      : target outside v2-Stage-I top-10 but inside PRISM v2 top-10
  v2>v1    : target in PRISM v2 top-10 but not in PRISM v1 top-10
  hurt     : target in Stage I v2 top-10 but pushed out by PRISM v2 (failure)
  both_miss: target in pool but outside top-10 for every system (failure)
  no_pool  : target outside the top-100 pool (no reranker can recover it)
Each figure: reference + instruction + parsed attribute families (changed / preserved) + requested
values; top-5 of each system (target framed green; reference copy framed orange); per-component
z-scores of PRISM v2 for the target and v2's top-1.
NOTE: v1 ranks come from v1's own Stage I pool; v2 / Stage I v2 from the v2 pool.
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

from prism.attributes.ontology import FAMILIES, FAMILY_NAMES, requested
from prism.datasets.splits import build_all_splits
from prism.evaluation.harness import load_config
from prism.reranking.fusion import FallbackConfig, MaskConfig, fuse, normalize
from prism.reranking.study import PrismConfig
from prism.utils import PROJECT_ROOT, get_logger, save_json

from dev_rerank_study import load as load_v1  # noqa: E402
from r2_attr_study import CATS, Comps, load_r2  # noqa: E402
from run_ablations import Systems  # noqa: E402

log = get_logger("qual")
V2 = "R7a +edit +attr-edit +DINO +attr-selective"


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
    ap.add_argument("--split", default="val")
    ap.add_argument("--per_bucket", type=int, default=1)
    args = ap.parse_args()
    cfg = load_config()
    splits, fiq = build_all_splits(cfg, which=(args.split,))
    C2 = load_r2(args.split)
    comps = Comps(C2)
    w2 = json.loads((PROJECT_ROOT / "configs" / "r2_systems_frozen.json").read_text())["systems"][V2]["weights"]
    C1 = load_v1(args.split, 100, None)
    fz = json.loads((PROJECT_ROOT / "configs" / "prism_frozen.json").read_text())["prism"]
    base = PrismConfig(**{**fz, "mask": MaskConfig(**fz["mask"]), "fallback": FallbackConfig(**fz["fallback"])})
    S1 = Systems(C1, base)
    reg = S1.registry()
    f1 = json.loads((PROJECT_ROOT / "configs" / "ablations_frozen.json").read_text())["systems"]["A8 PRISM (full)"]["params"]
    out_dir = PROJECT_ROOT / "outputs" / "figures" / f"qualitative_{args.split}"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    manifest = []
    for cat in CATS:
        sp = splits[f"{args.split}_{cat}"]
        gal = sp.gallery
        cc2, cc1 = C2[cat], C1[cat]
        t = comps.t[cat]
        keys = [k for k in w2 if k != "s1"]
        fv2 = fuse({k: t[k] for k in w2}, w2)
        fv1 = reg["A8 PRISM (full)"][1](**f1)(cc1)
        o2 = torch.sort(fv2, dim=1, descending=True, stable=True).indices
        o1 = torch.sort(fv1, dim=1, descending=True, stable=True).indices
        top2 = torch.gather(cc2.pool, 1, o2).cpu().numpy()
        top1 = torch.gather(cc1.pool, 1, o1).cpu().numpy()
        st1 = cc2.pool.cpu().numpy()
        tgt = cc2.tgt_idx.cpu().numpy()
        assert np.array_equal(tgt, cc1.tgt_idx.cpu().numpy())

        def rank(lst, i):
            h = np.flatnonzero(lst[i] == tgt[i])
            return int(h[0]) + 1 if len(h) else 10**6

        r_s, r_1, r_2 = (np.array([rank(L, i) for i in range(len(tgt))]) for L in (st1, top1, top2))
        buckets = {
            "fix": np.flatnonzero((r_s > 10) & (r_2 <= 10) & (r_s < 10**6)),
            "v2>v1": np.flatnonzero((r_2 <= 10) & (r_1 > 10)),
            "hurt": np.flatnonzero((r_s <= 10) & (r_2 > 10)),
            "both_miss": np.flatnonzero((r_s < 10**6) & (r_s > 10) & (r_1 > 10) & (r_2 > 10)),
            "no_pool": np.flatnonzero(r_s == 10**6),
        }
        zt = {k: normalize(t[k].float()) for k in w2}
        for b, idx in buckets.items():
            if len(idx) == 0:
                continue
            for qi in rng.sample(list(idx), min(args.per_bucket, len(idx))):
                q = sp.queries[qi]
                ins = cc2.instructions[qi]
                mod = [FAMILY_NAMES[j] for j in np.flatnonzero(cc2.extra["attr_mod"][qi].cpu().numpy())]
                req = {f: [FAMILIES[f]["values"][v] for v in d["values"]] + ([{1: "longer", -1: "shorter"}[d["direction"]]] if d["direction"] else []) for f, d in requested(ins).items()}
                fig = plt.figure(figsize=(15, 8.0))
                gs = fig.add_gridspec(4, 7, width_ratios=[1.25, 1, 1, 1, 1, 1, 1.6], height_ratios=[0.42, 1, 1, 1])
                ax = fig.add_subplot(gs[0:2, 0])
                ax.imshow(thumb(fiq.image_path(q.reference), 220))
                ax.set_title("reference", fontsize=9)
                ax.axis("off")
                ax = fig.add_subplot(gs[2:4, 0])
                ax.imshow(thumb(fiq.image_path(q.target), 220, "#1a9850"))
                ax.set_title("annotated target", fontsize=9)
                ax.axis("off")
                rows = [("Stage I v2", st1[qi], r_s[qi]), ("PRISM v1", top1[qi], r_1[qi]), ("PRISM v2", top2[qi], r_2[qi])]
                for ri, (name, lst, rr) in enumerate(rows):
                    for j in range(5):
                        ax = fig.add_subplot(gs[ri + 1, 1 + j])
                        a = gal[lst[j]]
                        col = "#1a9850" if lst[j] == tgt[qi] else ("#f46d43" if a == q.reference else None)
                        ax.imshow(thumb(fiq.image_path(a), 150, col))
                        ax.axis("off")
                        if j == 0:
                            ax.set_title(f"{name} (target rank {rr if rr < 10**6 else '>100'})", fontsize=8, loc="left")
                ax = fig.add_subplot(gs[0, 1:6])
                ax.axis("off")
                txt = f"[{cat}] \"{ins}\"\nchanged families: {', '.join(mod) or '—'}   preserved: {', '.join(f for f in FAMILY_NAMES if f not in mod)}\nrequested values: {req or '—'}"
                ax.text(0, 0.5, txt, fontsize=9, va="center", wrap=True)
                ax = fig.add_subplot(gs[1:4, 6])
                kt = np.flatnonzero(cc2.pool[qi].cpu().numpy() == tgt[qi])
                top1k = int(o2[qi, 0])
                names = keys + ["s1"]
                vals_top = [float(zt[k][qi, top1k]) for k in names]
                y = np.arange(len(names))
                ax.barh(y + 0.2, vals_top, 0.4, label="v2 top-1", color="#999999")
                if len(kt):
                    ax.barh(y - 0.2, [float(zt[k][qi, kt[0]]) for k in names], 0.4, label="target", color="#1a9850")
                ax.set_yticks(y)
                ax.set_yticklabels(names, fontsize=8)
                ax.axvline(0, color="k", lw=0.5)
                ax.set_title("PRISM v2 component z-scores\n(within the pool)", fontsize=8)
                ax.legend(fontsize=7)
                fig.suptitle(f"{args.split} · bucket '{b}' · green frame = annotated target, orange = the reference itself", fontsize=9)
                fn = out_dir / f"{cat}_{b}_{qi}.png"
                fig.savefig(fn, dpi=110, bbox_inches="tight")
                plt.close(fig)
                manifest.append({"file": fn.name, "category": cat, "bucket": b, "qid": q.qid, "instruction": ins, "rank_stage1_v2": int(r_s[qi]), "rank_v1": int(r_1[qi]), "rank_v2": int(r_2[qi])})
        counts = {b: int(len(v)) for b, v in buckets.items()}
        log.info(f"{cat}: bucket sizes {counts}")
        manifest.append({"category": cat, "bucket_sizes": counts, "n_queries": int(len(tgt))})
    save_json(manifest, out_dir / "manifest.json")


if __name__ == "__main__":
    main()

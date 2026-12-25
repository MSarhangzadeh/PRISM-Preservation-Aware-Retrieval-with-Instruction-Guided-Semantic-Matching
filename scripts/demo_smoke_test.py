#!/usr/bin/env python
"""Smoke test + consistency check of the online demo pipeline (src/prism/pipeline.py, demo/app.py).

For n random official-val queries per category (seed 0) it runs the ONLINE pipeline from cached
gallery features and compares the target's rank in the top-K list of Stage I v2, PRISM v1 and PRISM v2
with the OFFLINE evaluation ranks saved by the experiment scripts (val_stage1_v2_ranks.npz /
val_ranks.npz / val_r2_ranks.npz). It also exercises the upload path (re-encoding a gallery image from
its file) and the Gradio `run` handler. Results -> outputs/results/demo_smoke_test.json.

    PYTHONPATH=src:scripts python scripts/demo_smoke_test.py --device cpu --n 15
"""
from __future__ import annotations

import argparse
import importlib.util
import random
import time

import numpy as np
from PIL import Image

from prism.datasets.fashioniq import CATEGORIES
from prism.datasets.splits import build_all_splits
from prism.evaluation.harness import load_config
from prism.pipeline import Gallery, Models
from prism.utils import PROJECT_ROOT, get_logger, save_json

log = get_logger("smoke")
R = PROJECT_ROOT / "outputs" / "results"
OFFLINE = {"stage1": ("val_r2_ranks.npz", "R0 Stage I v2"), "v1": ("val_ranks.npz", "A8 PRISM (full)"),
           "v2": ("val_r2_ranks.npz", "R7a +edit +attr-edit +DINO +attr-selective"),
           "v3": ("val_r3_ranks.npz", "R3-A7 final candidate (absolute comparatives + unspecified agreement)")}


def rank_in(lst, t):
    return lst.index(t) + 1 if t in lst else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--K", type=int, default=100)
    args = ap.parse_args()
    t0 = time.time()
    models = Models(args.device)
    log.info(f"models loaded on {args.device} in {time.time() - t0:.0f}s")
    splits, _ = build_all_splits(load_config(), which=("val",))
    off = {k: np.load(R / f) for k, (f, _) in OFFLINE.items()}
    spec = importlib.util.spec_from_file_location("demo_app", PROJECT_ROOT / "demo" / "app.py")
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    app.STATE["models"], app.STATE["galleries"] = models, {}
    out = {"device": args.device, "n_per_category": args.n, "K": args.K, "categories": {}}
    rng = random.Random(0)
    for cat in CATEGORIES:
        t1 = time.time()
        g = app.gallery_for(cat)
        sp = splits[f"val_{cat}"]
        assert list(g.asins) == list(sp.gallery), "demo gallery != evaluation gallery"
        log.info(f"{cat}: gallery {len(g.asins)} built in {time.time() - t1:.0f}s")
        gi = {a: i for i, a in enumerate(g.asins)}
        rec = []
        for qi in sorted(rng.sample(range(len(sp.queries)), args.n)):
            q = sp.queries[qi]
            caps = (q.captions[0], q.captions[1] if len(q.captions) > 1 else "")
            res = g.query(g.gallery_ref(gi[q.reference]), caps, K=args.K)
            t = gi[q.target]
            row = {"qi": qi, "qid": q.qid}
            for k, lst in (("stage1", res.stage1), ("v1", res.v1), ("v2", res.v2), ("v3", res.v3)):
                o = int(off[k][f"{OFFLINE[k][1]}||{cat}"][qi])
                row[k] = {"online": rank_in(lst, t), "offline": o if o <= args.K else None}
            row["ms"] = {k: round(v, 1) for k, v in res.timings_ms.items()}
            rec.append(row)
        agree = {k: float(np.mean([r[k]["online"] == r[k]["offline"] for r in rec])) for k in OFFLINE}
        near = {k: float(np.mean([(r[k]["online"] is None) == (r[k]["offline"] is None) and (r[k]["online"] is None or abs(r[k]["online"] - r[k]["offline"]) <= 2) for r in rec])) for k in OFFLINE}
        # upload path: re-encode the reference from its image file
        q = sp.queries[rec[0]["qi"]]
        caps = (q.captions[0], q.captions[1] if len(q.captions) > 1 else "")
        up = g.encode_upload(Image.open(g.path(gi[q.reference])))
        r_up = g.query(up, caps, K=args.K)
        r_gal = g.query(g.gallery_ref(gi[q.reference]), caps, K=args.K)
        overlap = {k: len(set(getattr(r_up, k)[:10]) & set(getattr(r_gal, k)[:10])) / 10 for k in ("stage1", "v1", "v2", "v3")}
        # Gradio handler end to end
        hout = app.run(cat, gi[q.reference], None, caps[0], caps[1], args.K, True)
        handler_ok = len(hout) == 10 and len(hout[0]) == 10 and len(hout[2]) == 10 and len(hout[3]) == 10 and len(hout[6]) == 10 and len(hout[7]) == 10
        out["categories"][cat] = {"exact_rank_agreement": agree, "within2_agreement": near, "upload_vs_cached_top10_overlap": overlap,
                                  "handler_ok": bool(handler_ok), "queries": rec}
        log.info(f"{cat}: exact {agree} | within±2 {near} | upload top-10 overlap {overlap} | handler {handler_ok}")
    save_json(out, R / "demo_smoke_test.json")
    log.info(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""RQ3 / Round III efficiency: per-stage online latency of the REAL online pipeline (src/prism/pipeline.py),
the same code the demo runs, for Stage I v2, PRISM v1, v2 and v3 on identical queries.

val dress gallery (3,817 images), batch size 1, CUDA-synchronised, 10 warm-up + N timed queries (seed 0).
GPU is SHARED with other users: timings are labelled contended and reported with the measured GPU load.
Offline costs (feature extraction, attribute tables) are reported separately from the cache metadata.
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import time

import numpy as np
import torch

from prism.pipeline import Gallery, Models
from prism.utils import PROJECT_ROOT, save_json


def gpu_load() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    except Exception:
        return "n/a"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--K", type=int, default=100)
    args = ap.parse_args()
    t0 = time.time()
    models = Models("cuda")
    t_models = time.time() - t0
    t0 = time.time()
    g = Gallery(models, "dress")
    t_gallery = time.time() - t0
    caps = [c for c in g.fiq.captions("dress", "val")]
    rng = random.Random(0)
    qs = rng.sample(caps, args.n + 10)
    n_params = {"clip": sum(p.numel() for p in models.clip.model.parameters()), "dino": sum(p.numel() for p in models.dino.model.parameters()) if hasattr(models.dino, "model") else None,
                "lincir_phi": sum(p.numel() for p in models.phi.parameters())}
    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()
    rows = []
    for j, c in enumerate(qs):
        ref = g.gallery_ref(g.asins.index(c["candidate"]))
        cp = (c["captions"][0], c["captions"][1] if len(c["captions"]) > 1 else "")
        res = g.query(ref, cp, K=args.K, run_v1=True, run_v2=True, run_v3=True)
        if j >= 10:
            rows.append(res.timings_ms)
    keys = list(rows[0])
    stat = {k: {"median_ms": float(np.median([r[k] for r in rows])), "p95_ms": float(np.percentile([r[k] for r in rows], 95))} for k in keys}
    e2e = {
        "stage1_v2_only": [r["text_ms"] + r["stage1_ms"] for r in rows],
        "prism_v2": [r["text_ms"] + r["stage1_ms"] + r["stage2_v2_ms"] for r in rows],
        "prism_v3": [r["text_ms"] + r["stage1_ms"] + r["stage2_v2_ms"] + r["stage2_v3_ms"] for r in rows],
    }
    out = {"n_queries": len(rows), "K": args.K, "gallery": "val dress (3,817)", "per_stage": stat,
           "end_to_end": {k: {"median_ms": float(np.median(v)), "p95_ms": float(np.percentile(v, 95)), "throughput_qps": 1000 / float(np.mean(v))} for k, v in e2e.items()},
           "note": "v3 Stage II reuses v2's phrase evidence and DINOv2 terms (identical pool); stage2_v3_ms is the extra cost of the intent terms. "
                   "prism_v3 end-to-end therefore counts stage2_v2_ms (shared components) + stage2_v3_ms (upper bound).",
           "peak_extra_gpu_mem_gb": (torch.cuda.max_memory_allocated() - base_mem) / 1e9, "model_load_s": t_models, "gallery_build_s": t_gallery,
           "n_params": n_params, "external_model_calls_per_query": 0, "gpu": torch.cuda.get_device_name(0), "gpu_load_at_end": gpu_load(),
           "contended": True}
    save_json(out, PROJECT_ROOT / "outputs" / "benchmarks" / "latency_online_v3.json")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

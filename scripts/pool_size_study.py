#!/usr/bin/env python
"""RQ2 pool-size sensitivity of the FROZEN PRISM v1 systems (no re-tuning): K ∈ {50,100,200,500}.

Pools are nested (top-K of the same Stage I), so a K=500 cache sliced to K gives exactly the K-pool.
Note: reranking exactly K candidates cannot change Recall@K (e.g. R@50 is fixed at K=50).
Runs on CPU (device arg) because shared GPUs were saturated.
"""
from __future__ import annotations

import argparse
import glob
import json

import numpy as np
import torch

from prism.evaluation.metrics import macro, summarize
from prism.reranking.components import load_component_cache, slice_cache
from prism.reranking.fusion import FallbackConfig, MaskConfig
from prism.reranking.study import PrismConfig, evaluate
from prism.utils import PROJECT_ROOT, get_logger, save_json

from run_ablations import Systems  # noqa: E402

log = get_logger("poolsize")
CATS = ("dress", "shirt", "toptee")
NAMES = ["A1 Stage I only", "C-B5 s1+DINO-global", "A6 full w/o localisation (=C-B7 dense unmasked)", "A8 PRISM (full)", "A8-local-edit+global-DINO"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.set_num_threads(32)
    fz = json.loads((PROJECT_ROOT / "configs" / "prism_frozen.json").read_text())["prism"]
    base = PrismConfig(**{**fz, "mask": MaskConfig(**fz["mask"]), "fallback": FallbackConfig(**fz["fallback"])})
    frozen = json.loads((PROJECT_ROOT / "configs" / "ablations_frozen.json").read_text())["systems"]
    full = {}
    for cat in CATS:
        fs = sorted(glob.glob(str(PROJECT_ROOT / "outputs" / "components" / f"{args.split}_{cat}_K500_*.pt")))
        fs = [f for f in fs if "_r2_" not in f]
        assert len(fs) == 1, fs
        full[cat] = load_component_cache(fs[0], device=args.device)
    out = {}
    for K in (50, 100, 200, 500):
        C = {c: slice_cache(cc, K) for c, cc in full.items()}
        S = Systems(C, base)
        reg = S.registry()
        row = {"cand_recall": float(np.mean([cc.target_in_pool.float().mean().item() * 100 for cc in C.values()]))}
        for n in NAMES:
            rep, _ = evaluate(C, reg[n][1](**frozen[n]["params"]))
            row[n] = rep["macro"]
        out[K] = row
        log.info(f"K={K} cand={row['cand_recall']:.1f} " + " | ".join(f"{n.split()[0]} {row[n]['R@10']:.2f}/{row[n]['R@50']:.2f}/{row[n]['Avg']:.2f}" for n in NAMES))
    save_json(out, PROJECT_ROOT / "outputs" / "results" / f"{args.split}_pool_size_v1.json")


if __name__ == "__main__":
    main()

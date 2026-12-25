#!/usr/bin/env python
"""Blinded 'plausible alternatives' for the 100-item devA diagnostic subset (Round III annotation study).

For each item: 4 images from PRISM v2's devA top ranks (excluding the annotated target and the reference
itself) + 2 random images from pool positions 51-100 (control), shuffled with a fixed seed. The annotator
sees only the shuffled images (diagnostic_alternatives.json); the source of each image is stored separately
(diagnostic_alternatives_key.json) and is used only when analysing the annotations.
"""
from __future__ import annotations

import json
import os
import random

import torch

from prism.datasets.splits import build_all_splits
from prism.evaluation.harness import load_config
from prism.reranking.fusion import fuse
from prism.utils import PROJECT_ROOT

from r2_attr_study import CATS, Comps, load_r2  # noqa: E402

A = PROJECT_ROOT / "data" / "annotations"


def main() -> None:
    os.environ.setdefault("PRISM_DEVICE", "cpu")
    items = json.loads((A / "diagnostic_subset.json").read_text())
    want = {it["qid"] for it in items}
    splits, _ = build_all_splits(load_config(), which=("devA",))
    C = load_r2("devA")
    comps = Comps(C)
    w = json.loads((PROJECT_ROOT / "configs" / "r2_systems_frozen.json").read_text())["systems"]["R7a +edit +attr-edit +DINO +attr-selective"]["weights"]
    rng = random.Random(0)
    shown, key = {}, {}
    for cat in CATS:
        sp = splits[f"devA_{cat}"]
        cc = C[cat]
        order = torch.sort(fuse({k: comps.t[cat][k] for k in w}, w), dim=1, descending=True, stable=True).indices
        ranked = torch.gather(cc.pool, 1, order).cpu()
        for qi, q in enumerate(sp.queries):
            if q.qid not in want:
                continue
            gal = sp.gallery
            top = [gal[int(k)] for k in ranked[qi] if gal[int(k)] not in (q.target, q.reference)][:4]
            low = [gal[int(k)] for k in cc.pool[qi, 50:].cpu() if gal[int(k)] not in (q.target, q.reference) and gal[int(k)] not in top]
            ctrl = rng.sample(low, 2)
            lst = [(a, "prism_v2_top") for a in top] + [(a, "random_pool_51_100") for a in ctrl]
            rng.shuffle(lst)
            shown[q.qid] = [a for a, _ in lst]
            key[q.qid] = [s for _, s in lst]
    assert len(shown) == len(want), (len(shown), len(want))
    (A / "diagnostic_alternatives.json").write_text(json.dumps(shown, indent=1))
    (A / "diagnostic_alternatives_key.json").write_text(json.dumps(key, indent=1))
    print(f"alternatives for {len(shown)} items")


if __name__ == "__main__":
    main()

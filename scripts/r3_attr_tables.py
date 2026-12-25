#!/usr/bin/env python
"""Round III per-image attribute tables (cheap, reusable by any candidate generator's pool).

For every gallery image of every split/category:
  dist[family]  [N, V]  zero-shot CLIP value distribution (temperature 100); v2 ontology prompts except the
                        two negated prompts rewritten affirmatively (intent.V3_PROMPT_OVERRIDES)
  scalar[name]  [N]     p(positive pole) of a CLIP prompt pair (intent.SCALARS), temperature 100
  lab           [N, 4]  measured CIELAB statistics over non-white pixels of the pad-to-square 224 image:
                        L* mean, L* median, chroma C*ab mean, foreground fraction
Lab statistics are computed once per image (cached in artifacts/attributes/r3_lab.npz).

    PYTHONPATH=src python scripts/r3_attr_tables.py [--device cuda|cpu] [--workers 16]
"""
from __future__ import annotations

import argparse
import os
from multiprocessing import Pool

import numpy as np
import torch
from PIL import Image

from prism.attributes.intent import SCALARS, v3_prompts
from prism.attributes.measure import srgb_to_lab
from prism.attributes.ontology import FAMILY_NAMES, GARMENT_WORD
from prism.datasets.fashioniq import FashionIQ
from prism.datasets.splits import build_all_splits
from prism.encoders.models import ClipEncoder, EncoderConfig
from prism.encoders.preprocess import PreprocessConfig, geometric
from prism.evaluation.harness import load_config, open_store

from prism.utils import PROJECT_ROOT, get_logger

log = get_logger("r3_tables")
OUT = PROJECT_ROOT / "artifacts" / "attributes"
_PRE: PreprocessConfig | None = None


def lab_stats(path: str) -> np.ndarray:
    im = np.asarray(geometric(Image.open(path).convert("RGB"), _PRE), dtype=np.uint8)
    fg = im.min(axis=2) < _PRE.fg_threshold
    if fg.sum() < 50:
        return np.array([np.nan, np.nan, np.nan, fg.mean()], np.float32)
    lab = srgb_to_lab(im[fg])
    chroma = np.sqrt(lab[:, 1] ** 2 + lab[:, 2] ** 2)
    return np.array([lab[:, 0].mean(), np.median(lab[:, 0]), chroma.mean(), fg.mean()], np.float32)


def _init(pre):
    global _PRE
    _PRE = pre
    torch.set_num_threads(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    cfg = load_config()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "r3_tables").mkdir(exist_ok=True)
    pre = PreprocessConfig(**cfg["preprocess"])
    fiq = FashionIQ(PROJECT_ROOT / cfg["data"]["fashioniq_root"])
    splits, _ = build_all_splits(cfg, which=("devA", "devB", "devC", "val"))
    asins = sorted({a for sp in splits.values() for a in sp.gallery})
    labf = OUT / "r3_lab.npz"
    if labf.exists():
        d = np.load(labf, allow_pickle=True)
        lab = dict(zip(d["asins"].tolist(), d["stats"]))
    else:
        log.info(f"measuring Lab statistics for {len(asins)} images with {args.workers} workers")
        paths = [str(fiq.image_path(a)) for a in asins]
        with Pool(args.workers, initializer=_init, initargs=(pre,)) as pool:
            stats = pool.map(lab_stats, paths, chunksize=64)
        np.savez(labf, asins=np.array(asins), stats=np.stack(stats))
        lab = dict(zip(asins, stats))
    store = open_store(cfg)
    sidx = store.index()
    G_all = store.array("clip_global")
    clip = ClipEncoder(EncoderConfig(**cfg["encoders"]), args.device)
    for key, sp in sorted(splits.items()):
        split, cat = key.split("_")
        out = OUT / "r3_tables" / f"{key}.pt"
        if out.exists():
            continue
        rows = np.array([sidx[a] for a in sp.gallery])
        o = np.argsort(rows)
        G = np.empty((len(rows), G_all.shape[1]), np.float32)
        G[o] = G_all[rows[o]]
        G = torch.from_numpy(G).to(args.device)
        dist = {}
        for f in FAMILY_NAMES:
            T = clip.encode_text(v3_prompts(f, cat)).to(args.device).float()
            dist[f] = (100 * G.float() @ T.T).softmax(-1)
        g = GARMENT_WORD[cat]
        scal = {}
        for name, (pos, neg) in SCALARS.items():
            T = clip.encode_text([pos.format(garment=g), neg.format(garment=g)]).to(args.device).float()
            scal[name] = (100 * G @ T.T).softmax(-1)[:, 0].cpu()
        torch.save({"asins": list(sp.gallery), "dist": {f: dist[f].half().cpu() for f in FAMILY_NAMES}, "scalar": scal,
                    "lab": torch.from_numpy(np.stack([lab[a] for a in sp.gallery]))}, out)
        log.info(f"{key}: {len(rows)} images")


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    main()

#!/usr/bin/env python
"""Extract and cache CLIP (global + last-block input) and DINOv2 (CLS + patch) features.

The image set is the union of every gallery and reference image used by the configured splits
(val + development splits), so all experiments read from one cache.

Usage: python scripts/extract_features.py --config configs/default.yaml [--limit N]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from prism.datasets.splits import build_all_splits
from prism.encoders.models import ClipEncoder, DinoEncoder, EncoderConfig
from prism.encoders.preprocess import ImageDataset, PreprocessConfig
from prism.indexing.feature_store import FeatureStore
from prism.utils import get_logger, load_yaml, save_json, set_seed

log = get_logger("extract")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N images")
    ap.add_argument("--splits", default="val,devA,devB", help="comma list of split families whose images to encode")
    args = ap.parse_args()
    cfg = load_yaml(args.config)
    set_seed(cfg["seed"])
    enc_cfg = EncoderConfig(**cfg["encoders"])
    pre_cfg = PreprocessConfig(**cfg["preprocess"])

    splits, fiq = build_all_splits(cfg, which=tuple(args.splits.split(",")))
    needed: set[str] = set()
    for sp in splits.values():
        needed |= set(sp.gallery) | {q.reference for q in sp.queries}
    asins = sorted(a for a in needed if fiq.is_available(a))
    n_unavail = len(needed) - len(asins)
    if args.limit:
        asins = asins[: args.limit]
    est = len(asins) * (257 * 1024 * 2 + 256 * 768 * 2 + 768 * 8 + 256 * 2) / 1e9
    log.info(f"{len(asins)} images to encode ({n_unavail} unavailable, reported in split reports); est. cache {est:.1f} GB")

    store_enc = {k: v for k, v in enc_cfg.as_dict().items() if k != "dense_variant"}
    store = FeatureStore.create_or_open(store_enc, pre_cfg.as_dict(), asins)
    asins = store.asins  # append-only order (existing rows never move)
    done = store.array("done", "r+")
    # per-image provenance: re-encode any image whose source changed (e.g. mirror -> official)
    src_path = store.root / "sources.json"
    recorded = json.loads(src_path.read_text()) if src_path.exists() else {}
    current = {a: fiq.source(a) for a in asins}
    stale = [i for i, a in enumerate(asins) if done[i] and recorded.get(a) != current[a]]
    if stale:
        log.info(f"{len(stale)} cached images changed source -> re-encoding")
        done[stale] = False
    todo = np.flatnonzero(~done)
    log.info(f"store {store.root.name}: {len(todo)} remaining")
    if len(todo) == 0:
        src_path.write_text(json.dumps({a: current[a] for i, a in enumerate(asins) if done[i]}))
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip = ClipEncoder(enc_cfg, device)
    dino = DinoEncoder(enc_cfg, device)
    paths = [fiq.image_path(asins[i]) for i in todo]
    dl = torch.utils.data.DataLoader(
        ImageDataset(paths, pre_cfg), batch_size=args.batch, num_workers=args.workers, pin_memory=True
    )
    arr = {n: store.array(n, "r+") for n in ["clip_global", "clip_lastin", "dino_cls", "dino_patch", "fg"]}
    t0 = time.time()
    pos = 0
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for xc, xd, fg in tqdm(dl, desc="encode"):
        idx = todo[pos : pos + len(xc)]
        pos += len(xc)
        with torch.no_grad(), torch.autocast(device, dtype=torch.float16, enabled=device == "cuda"):
            g, lastin = clip.encode_image(xc.to(device, non_blocking=True), return_lastin=True)
            dc, dp = dino.encode_image(xd.to(device, non_blocking=True))
        arr["clip_global"][idx] = g.cpu().numpy()
        arr["clip_lastin"][idx] = lastin.half().cpu().numpy()
        arr["dino_cls"][idx] = dc.cpu().numpy()
        arr["dino_patch"][idx] = dp.half().cpu().numpy()
        arr["fg"][idx] = fg.numpy().astype(np.float16)
        done[idx] = True
    for a in arr.values():
        a.flush()
    done.flush()
    src_path.write_text(json.dumps({a: current[a] for i, a in enumerate(asins) if done[i]}))
    dt = time.time() - t0
    stats = {
        "store": store.root.name,
        "n_images": len(asins),
        "n_encoded_this_run": int(len(todo)),
        "seconds": dt,
        "images_per_second": len(todo) / dt,
        "peak_gpu_mem_gb": torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0,
        "cache_bytes": store.size_bytes(),
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "batch": args.batch,
    }
    save_json(stats, Path("outputs/benchmarks/extract_features.json"))
    log.info(json.dumps(stats))


if __name__ == "__main__":
    main()

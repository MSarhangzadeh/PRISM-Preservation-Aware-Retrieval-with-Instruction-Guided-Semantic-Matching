#!/usr/bin/env python
"""Supervised garment-part localisation (Round II comparison #8, "improved spatial localisation").

Model: `sayeed99/segformer-b3-fashion` (SegFormer-B3 fine-tuned on Fashionpedia, 46 classes + bg;
licence per model card: NVIDIA SegFormer licence — research/evaluation use only; selected by Agent B,
docs/round2/agentB_localization.md, informal FashionIQ check: sleeves 25/26, collarless necklines
22/25, collars 8/10). Input = our pad-to-square image resized to 512; output = fraction of pixels of
each part in every cell of the shared 16×16 grid. Stored as uint8 (×255) in
artifacts/parts/segformer_b3_grids.npy [N_store, 5, 256] aligned with the feature store row order.
Parts: sleeve, neckline, collar, pocket, garment (any garment class except parts).
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from prism.datasets.splits import build_all_splits
from prism.encoders.preprocess import PreprocessConfig, geometric, load_rgb
from prism.evaluation.harness import load_config, open_store
from prism.utils import PROJECT_ROOT, get_logger

log = get_logger("segparts")
PARTS = ("sleeve", "neckline", "collar", "pocket", "garment")
GARMENT_WORDS = ("shirt", "blouse", "top", "t-shirt", "sweatshirt", "sweater", "cardigan", "jacket", "vest", "pants", "shorts", "skirt", "coat", "dress", "jumpsuit", "cape")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="devA,devB")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    from transformers import SegformerForSemanticSegmentation

    cfg = load_config()
    store = open_store(cfg)
    sidx = store.index()
    splits, fiq = build_all_splits(cfg, which=tuple(args.splits.split(",")))
    need = sorted({a for sp in splits.values() for a in sp.gallery})
    out_p = PROJECT_ROOT / "artifacts" / "parts" / "segformer_b3_grids.npy"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if out_p.exists():
        grids = np.load(out_p, mmap_mode="r+")
        if grids.shape[0] < len(store.asins):
            g2 = np.zeros((len(store.asins), len(PARTS), 256), dtype=np.uint8)
            g2[: grids.shape[0]] = grids
            np.save(out_p, g2)
            grids = np.load(out_p, mmap_mode="r+")
        done = np.load(out_p.with_suffix(".done.npy"))
        if len(done) < len(store.asins):
            done = np.concatenate([done, np.zeros(len(store.asins) - len(done), bool)])
    else:
        np.save(out_p, np.zeros((len(store.asins), len(PARTS), 256), dtype=np.uint8))
        grids = np.load(out_p, mmap_mode="r+")
        done = np.zeros(len(store.asins), bool)
    todo = [a for a in need if not done[sidx[a]]]
    log.info(f"{len(need)} gallery images, {len(todo)} to segment")
    model = SegformerForSemanticSegmentation.from_pretrained("sayeed99/segformer-b3-fashion").cuda().eval().half()
    id2l = {int(k): v.lower() for k, v in model.config.id2label.items()}
    cls_of = {p: [k for k, v in id2l.items() if v == p or v.startswith(p)] for p in ("sleeve", "neckline", "collar", "pocket")}
    cls_of["garment"] = [k for k, v in id2l.items() if any(w in v for w in GARMENT_WORDS)]
    log.info({p: [id2l[k] for k in v] for p, v in cls_of.items()})
    pc = PreprocessConfig(**cfg["preprocess"])
    mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 3, 1, 1)
    for i in tqdm(range(0, len(todo), args.batch)):
        chunk = todo[i : i + args.batch]
        ims = [np.asarray(geometric(load_rgb(fiq.image_path(a)), pc).resize((512, 512))) for a in chunk]
        x = torch.from_numpy(np.stack(ims)).cuda().permute(0, 3, 1, 2).float() / 255
        x = ((x - mean) / std).half()
        with torch.no_grad():
            logits = model(pixel_values=x).logits.float()  # [B,C,128,128]
        lab = logits.argmax(1)
        for p_i, p in enumerate(PARTS):
            m = torch.zeros_like(lab, dtype=torch.float32)
            for k in cls_of[p]:
                m += (lab == k).float()
            cell = F.adaptive_avg_pool2d(m[:, None], 16).view(len(chunk), 256)
            rows = [sidx[a] for a in chunk]
            grids[rows, p_i] = (cell.clamp(0, 1) * 255).round().byte().cpu().numpy()
        for a in chunk:
            done[sidx[a]] = True
        if (i // args.batch) % 50 == 0:
            grids.flush()
            np.save(out_p.with_suffix(".done.npy"), done)
    grids.flush()
    np.save(out_p.with_suffix(".done.npy"), done)


if __name__ == "__main__":
    main()

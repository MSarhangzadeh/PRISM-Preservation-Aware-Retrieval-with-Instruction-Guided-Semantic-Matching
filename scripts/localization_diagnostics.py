#!/usr/bin/env python
"""Localisation diagnostics for Module A (devA references only; automatic proxies, NOT human labels).

(1) Synthetic pointing game. A solid coloured square (4x4 patches = 56x56 px) is pasted at a random
    foreground location of a real garment image; the phrase "<colour>" (and "a <colour> square") is
    localised. Hit = arg-max relevance patch inside the pasted square. Mass = fraction of the soft
    mask inside it. Chance level = square area / foreground area.
(2) Part-prior agreement on real instructions. For phrases whose lexicon type is exactly one of
    {sleeve, neckline, length, strap, graphic}, the fraction of soft-mask mass that falls inside
    the rule-based part region for that type, divided by the region's share of the foreground
    (ratio 1 = no better than a uniform mask; > 1 = concentrates on the plausible garment part).
    The part regions are hand-written heuristics, so this is a weak sanity check, not ground truth.
(3) Mean relevance heatmaps per type and variant (figure).
Variants: vanilla / maskclip / clearclip dense CLIP from the cached last-block input.
"""
from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn.functional as F

from prism.datasets.splits import build_all_splits
from prism.encoders.models import ClipEncoder, EncoderConfig
from prism.encoders.preprocess import CLIP_MEAN, CLIP_STD, PreprocessConfig, foreground_grid, geometric, load_rgb, to_tensor
from prism.evaluation.harness import load_config, open_store
from prism.localization.instruction import edit_types, split_phrases
from prism.localization.masks import PRIOR_TYPES, phrase_relevance, prior_masks_batch, soft_mask_from_relevance
from prism.datasets.fashioniq import join_captions
from prism.utils import PROJECT_ROOT, save_json, set_seed

VARIANTS = ("vanilla", "valueonly", "maskclip", "clearclip")
COLORS = {"red": (220, 30, 30), "green": (30, 170, 40), "blue": (30, 60, 220), "yellow": (240, 220, 20)}
GAMMA, TAU = 4.0, 1.0


def main() -> None:
    cfg = load_config()
    set_seed(0)
    splits, fiq = build_all_splits(cfg, which=("devA",))
    store = open_store(cfg)
    sidx = store.index()
    clip = ClipEncoder(EncoderConfig(**cfg["encoders"]))
    pc = PreprocessConfig(**cfg["preprocess"])
    rng = random.Random(0)
    out: dict = {"synthetic": {}, "part_agreement": {}, "notes": "automatic proxies; not human annotations"}

    # ---------------- (1) synthetic pointing game
    refs = sorted({q.reference for k, sp in splits.items() for q in sp.queries})
    sample = rng.sample(refs, 400)
    ims, boxes, fgs, cols = [], [], [], []
    for a in sample:
        im = geometric(load_rgb(fiq.image_path(a)), pc)
        fg = foreground_grid(im, pc).reshape(16, 16)
        cand = [(r, c) for r in range(0, 13) for c in range(0, 13) if fg[r : r + 4, c : c + 4].mean() > 0.9]
        if not cand:
            continue
        r, c = rng.choice(cand)
        name = rng.choice(list(COLORS))
        arr = np.array(im)
        arr[r * 14 : (r + 4) * 14, c * 14 : (c + 4) * 14] = COLORS[name]
        from PIL import Image

        im2 = Image.fromarray(arr)
        ims.append(to_tensor(im2, CLIP_MEAN, CLIP_STD))
        box = torch.zeros(16, 16)
        box[r : r + 4, c : c + 4] = 1
        boxes.append(box.flatten())
        fgs.append(torch.from_numpy(foreground_grid(im2, pc)))
        cols.append(name)
    X = torch.stack(ims).cuda()
    B = torch.stack(boxes).cuda()
    FG = torch.stack(fgs).cuda()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        _, lastin = clip.encode_image(X, return_lastin=True)
    for tmpl in ("{c}", "a {c} square"):
        T = clip.encode_text([tmpl.format(c=c) for c in cols])
        for v in VARIANTS:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                D = clip.dense_from_lastin(lastin, v).float()
            z = phrase_relevance(D, FG, T[:, None, :].expand(-1, 1, -1).squeeze(1)[:, None, :]).squeeze(1)  # [N,P]
            hit = B.gather(1, z.masked_fill(FG < 0.25, -1e4).argmax(1, keepdim=True)).squeeze(1)
            m = torch.sigmoid(GAMMA * (z - TAU)) * FG
            mass = (m * B).sum(1) / m.sum(1).clamp_min(1e-6)
            chance = (B.sum(1) / FG.sum(1)).mean()
            out["synthetic"][f"{v}|{tmpl}"] = {
                "pointing_acc": float(hit.mean()),
                "mask_mass_in_box": float(mass.mean()),
                "chance_mass": float(chance),
                "n": len(cols),
            }
            print(f"synthetic {v:9s} {tmpl:14s} hit={hit.mean():.3f} mass={mass.mean():.3f} chance={chance:.3f}")

    # ---------------- (2) part-prior agreement on real phrases
    items = []  # (asin, phrase, type)
    for k, sp in splits.items():
        for q in sp.queries:
            for p in split_phrases(join_captions(q.captions)):
                ts = edit_types(p) & set(PRIOR_TYPES)
                if len(ts) == 1 and not (edit_types(p) & {"color", "pattern", "material"}):
                    items.append((q.reference, p, next(iter(ts))))
    rng.shuffle(items)
    per_type: dict[str, list] = {t: [] for t in PRIOR_TYPES}
    for it in items:
        if len(per_type[it[2]]) < 300:
            per_type[it[2]].append(it)
    sel = [it for t in PRIOR_TYPES for it in per_type[t]]
    rows = np.array([sidx[a] for a, _, _ in sel])
    order = np.argsort(rows)
    li = np.empty((len(rows), 257, 1024), dtype=np.float16)
    li[order] = store.array("clip_lastin")[rows[order]]
    fgr = torch.from_numpy(store.array("fg")[rows].astype(np.float32)).cuda()
    T = clip.encode_text([p for _, p, _ in sel])
    onehot = torch.zeros(len(sel), len(PRIOR_TYPES), device="cuda")
    for i, (_, _, t) in enumerate(sel):
        onehot[i, PRIOR_TYPES.index(t)] = 1
    region = prior_masks_batch(onehot, fgr)
    heat = {}
    for v in VARIANTS:
        D = []
        for i in range(0, len(sel), 256):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                D.append(clip.dense_from_lastin(torch.from_numpy(li[i : i + 256]).cuda(), v).float())
        D = torch.cat(D)
        z = phrase_relevance(D, fgr, T[:, None, :].squeeze(1)[:, None, :]).squeeze(1)
        m = soft_mask_from_relevance(z[:, None, :], fgr, GAMMA, TAU)
        frac = (m * region).sum(1) / m.sum(1).clamp_min(1e-6)
        share = region.sum(1) / fgr.sum(1).clamp_min(1e-6)
        res = {}
        for j, t in enumerate(PRIOR_TYPES):
            s = onehot[:, j] > 0
            if s.any():
                res[t] = {
                    "n": int(s.sum()),
                    "mass_in_part": float(frac[s].mean()),
                    "uniform_share": float(share[s].mean()),
                    "ratio": float(frac[s].mean() / share[s].mean()),
                    "mean_coverage": float((m[s].sum(1) / fgr[s].sum(1)).mean()),
                }
                heat[(v, t)] = m[s].mean(0).view(16, 16).cpu().numpy()
        out["part_agreement"][v] = res
        print(v, {t: round(r["ratio"], 2) for t, r in res.items()})
    save_json(out, PROJECT_ROOT / "outputs" / "results" / "devA_localization_diagnostics.json")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(VARIANTS), len(PRIOR_TYPES), figsize=(2.2 * len(PRIOR_TYPES), 2.3 * len(VARIANTS)))
    for i, v in enumerate(VARIANTS):
        for j, t in enumerate(PRIOR_TYPES):
            ax = axes[i, j]
            if (v, t) in heat:
                ax.imshow(heat[(v, t)], cmap="magma", vmin=0)
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(t, fontsize=10)
            if j == 0:
                ax.set_ylabel(v, fontsize=10)
    fig.suptitle("Mean soft change mask on reference images, by phrase type (devA)", fontsize=10)
    fig.tight_layout()
    p = PROJECT_ROOT / "outputs" / "figures" / "localization_mean_masks.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=150)
    print("saved", p)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Gate 4a — controlled mechanistic validation of attribute-selective preservation (synthetic edits).

On 200 real devA garments we apply controlled edits: hue rotation of the garment pixels (colour
change, shape fixed), dark stripe overlay (pattern change), 10% shift+scale (nuisance), and an
unrelated garment (reference point). For each similarity we report the normalised drop
  (sim(identity) − sim(edit)) / (sim(identity) − sim(other garment)),
i.e. the fraction of the "different garment" gap that the edit costs.

Desired behaviour of colour-suppressed preservation: hue drop ≈ 0 while stripes / other-garment
discrimination is retained. Controls: random subspace with the same rank. The image-derived colour
subspace is estimated from hue-rotated copies of 300 DISJOINT devB references.
Synthetic diagnostics only — not a substitute for real-data evaluation.
"""
from __future__ import annotations

import random

import numpy as np
import torch

from prism.attributes.ontology import FAMILY_NAMES
from prism.attributes.selective import AttributeSpace, bhattacharyya, image_subspace, project_out, random_basis
from prism.datasets.splits import build_all_splits
from prism.encoders.models import ClipEncoder, DinoEncoder, EncoderConfig
from prism.encoders.preprocess import CLIP_MEAN, CLIP_STD, IMAGENET_MEAN, IMAGENET_STD, PreprocessConfig, geometric, load_rgb, to_tensor
from prism.evaluation.harness import load_config
from prism.utils import PROJECT_ROOT, get_logger, save_json, set_seed

from diagnose_masking import _hue, _stripes  # noqa: E402

log = get_logger("attr_mech")


def main() -> None:
    set_seed(0)
    cfg = load_config()
    splits, fiq = build_all_splits(cfg, which=("devA", "devB"))
    pc = PreprocessConfig(**cfg["preprocess"])
    enc = EncoderConfig(**cfg["encoders"])
    clip, dino = ClipEncoder(enc), DinoEncoder(enc)
    rng = random.Random(0)
    refsA = sorted({q.reference for k, sp in splits.items() if k.startswith("devA") for q in sp.queries})
    refsB = sorted({q.reference for k, sp in splits.items() if k.startswith("devB") for q in sp.queries} - set(refsA))
    test = rng.sample(refsA, 200)
    fit = rng.sample(refsB, 300)

    def load_ims(asins):
        return [geometric(load_rgb(fiq.image_path(a)), pc) for a in asins]

    def edits(ims, hue_shift=0.5):
        from PIL import Image

        out = {"identity": [], "hue": [], "stripes": [], "shift_scale": [], "other_garment": []}
        for i, im in enumerate(ims):
            arr = np.array(im)
            fg = arr.min(2) < pc.fg_threshold
            out["identity"].append(im)
            out["hue"].append(Image.fromarray(_hue(arr, fg, hue_shift)))
            out["stripes"].append(Image.fromarray(_stripes(arr, fg)))
            w = im.size[0]
            canvas = Image.new("RGB", (w, w), (255, 255, 255))
            canvas.paste(im.resize((int(w * 0.9), int(w * 0.9))), (int(w * 0.08), int(w * 0.02)))
            out["shift_scale"].append(canvas)
            out["other_garment"].append(ims[(i + 1) % len(ims)])
        return out

    @torch.no_grad()
    def clip_emb(ims):
        x = torch.stack([to_tensor(m, CLIP_MEAN, CLIP_STD) for m in ims]).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            return torch.cat([clip.encode_image(x[i : i + 64])[0] for i in range(0, len(x), 64)])

    @torch.no_grad()
    def dino_emb(ims):
        x = torch.stack([to_tensor(m, IMAGENET_MEAN, IMAGENET_STD) for m in ims]).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            return torch.cat([dino.encode_image(x[i : i + 64])[0] for i in range(0, len(x), 64)])

    # image-derived colour subspace from DISJOINT images, several hue shifts
    fit_ims = load_ims(fit)
    base_fit = clip_emb(fit_ims)
    deltas = []
    for h in (0.2, 0.4, 0.6, 0.8):
        e = edits(fit_ims, h)
        deltas.append(clip_emb(e["hue"]) - base_fit)
    deltas = torch.cat(deltas)

    out_dir = PROJECT_ROOT / "artifacts" / "attributes"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"U": image_subspace(deltas, 16).cpu(), "fit_asins": fit, "note": "PCA of CLIP embedding shifts under hue rotation (0.2/0.4/0.6/0.8) of 300 devB refs"}, out_dir / "color_image_subspace_r16.pt")
    test_ims = load_ims(test)
    E = edits(test_ims)
    X = {k: clip_emb(v) for k, v in E.items()}
    Dn = {k: dino_emb(v) for k, v in E.items()}

    spaces = {}
    for cat in ("dress", "shirt", "toptee"):
        spaces[cat] = AttributeSpace(clip.encode_text, cat)
    # category-agnostic: use the 'dress' prompts for the mixed test set, and also average results over categories
    sp = spaces["dress"]
    r_col = sp.U["color"].shape[1]
    g = torch.Generator().manual_seed(0)
    variants = {
        "clip_raw": None,
        "clip_minus_color_text": sp.U["color"],
        f"clip_minus_random_rank{r_col}": random_basis(768, r_col, g, "cuda"),
        "clip_minus_pattern_text": sp.U["pattern"],
        "clip_minus_color_image_r8": image_subspace(deltas, 8),
        "clip_minus_color_image_r16": image_subspace(deltas, 16),
        "clip_minus_random_rank16": random_basis(768, 16, g, "cuda"),
        "clip_minus_all_families_text": sp.basis(FAMILY_NAMES),
    }
    res = {}
    for name, U in variants.items():
        ref = project_out(X["identity"], U)
        res[name] = {k: float((ref * project_out(v, U)).sum(-1).mean()) for k, v in X.items()}
    res["dino_cls"] = {k: float((Dn["identity"] * v).sum(-1).mean()) for k, v in Dn.items()}
    dists = {k: sp.distributions(v) for k, v in X.items()}
    for f in FAMILY_NAMES:
        res[f"attrdist_{f}"] = {k: float(bhattacharyya(dists["identity"][f], dists[k][f]).mean()) for k in X}
    norm = {}
    for name, d in res.items():
        gap = d["identity"] - d["other_garment"]
        norm[name] = {e: (d["identity"] - d[e]) / gap if abs(gap) > 1e-6 else float("nan") for e in ("hue", "stripes", "shift_scale")}
        norm[name]["gap_to_other_garment"] = gap
    pcos = {f"{a}~{b}": [round(float(x), 3) for x in sp.principal_cosines(a, b)[:3]] for a, b in [("color", "pattern"), ("color", "material"), ("pattern", "graphic"), ("sleeve", "length"), ("neckline", "sleeve")]}
    # how much of the image-derived hue variation lies in the text colour subspace?
    Ui = image_subspace(deltas, 8)
    overlap = float(torch.linalg.svdvals(Ui.T @ sp.U["color"]).pow(2).mean())
    for k, v in norm.items():
        log.info(f"{k:34s} hue {v['hue']:+.3f}  stripes {v['stripes']:+.3f}  shift {v['shift_scale']:+.3f}  gap {v['gap_to_other_garment']:.3f}")
    log.info(f"principal cosines between text subspaces: {pcos}")
    log.info(f"mean squared cosine between image-derived hue subspace (r8) and text colour subspace: {overlap:.3f}")
    save_json(
        {"raw": res, "normalised_drop": norm, "principal_cosines": pcos, "hue_image_vs_text_overlap": overlap, "n_test": len(test), "n_fit": len(fit)},
        PROJECT_ROOT / "outputs" / "results" / "attr_mechanism_synthetic.json",
    )


if __name__ == "__main__":
    main()

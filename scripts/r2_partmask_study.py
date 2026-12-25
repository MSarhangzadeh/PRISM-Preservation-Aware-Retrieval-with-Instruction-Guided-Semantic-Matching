#!/usr/bin/env python
"""Round II comparison #8 — would spatial masking help if the edited region were localised correctly?

Supervised Fashionpedia SegFormer part grids (scripts/segformer_part_grids.py) give the mask for
instruction families with a garment-part region: sleeve -> sleeve; neckline -> neckline ∪ collar;
strap -> neckline ∪ sleeve; length -> bottom quarter of the garment region. Reference AND candidate
masks come from their own segmentations. Masks are compared on IDENTICAL Stage I v2 pools with the
same fusion (s1 + e_loc + dense MNN preservation, weights of R3 tuned on devA), so only the mask
differs:
  unmasked | ClearCLIP instruction mask (v1) | SegFormer part mask | random mask matched to the
  SegFormer coverage (per reference and per candidate).
Evaluated on the PART-ADDRESSABLE subset (instruction modifies sleeve / neckline / strap / length).
"""
from __future__ import annotations

import argparse
import os
import json

import numpy as np
import torch

from prism.attributes.ontology import modified_families
from prism.datasets.splits import build_all_splits
from prism.evaluation.harness import load_config, open_store
from prism.evaluation.metrics import paired_bootstrap
from prism.localization.masks import coverage, random_blob_mask
from prism.reranking.fusion import FallbackConfig, MaskConfig, change_masks, fuse, preserve_component, reranked_target_ranks
from prism.reranking.study import target_zscore
from prism.utils import PROJECT_ROOT, get_logger, save_json

from r2_attr_study import CATS, load_r2  # noqa: E402

log = get_logger("partmask")
PART_IDX = {"sleeve": 0, "neckline": 1, "collar": 2, "pocket": 3, "garment": 4}


def part_mask(grid: torch.Tensor, fams: set[str]) -> torch.Tensor:
    """grid [..., 5, 256] float in [0,1] -> mask [..., 256]."""
    m = torch.zeros(grid.shape[:-2] + (256,), device=grid.device)
    if "sleeve" in fams or "strap" in fams:
        m = torch.maximum(m, grid[..., PART_IDX["sleeve"], :])
    if "neckline" in fams or "strap" in fams:
        m = torch.maximum(m, torch.maximum(grid[..., PART_IDX["neckline"], :], grid[..., PART_IDX["collar"], :]))
    if "length" in fams:
        gar = grid[..., PART_IDX["garment"], :].reshape(grid.shape[:-2] + (16, 16))
        rows = (gar.amax(-1) > 0.1).float()  # [...,16] rows containing garment
        idx = torch.arange(16, device=grid.device).float()
        last = (rows * idx).amax(-1, keepdim=True)
        first = torch.where(rows > 0, idx, torch.full_like(idx, 99)).amin(-1, keepdim=True)
        h = (last - first + 1).clamp_min(1)
        bottom = (idx >= last - 0.25 * h + 1e-6).float()  # bottom quarter of the garment extent
        m = torch.maximum(m, (gar * bottom[..., None]).reshape(m.shape))
    return m.clamp(0, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="devA")
    args = ap.parse_args()
    dev = os.environ.get("PRISM_DEVICE", "cuda")
    cfg = load_config()
    store = open_store(cfg)
    sidx = store.index()
    grids_all = np.load(PROJECT_ROOT / "artifacts" / "parts" / "segformer_b3_grids.npy", mmap_mode="r")
    done = np.load(PROJECT_ROOT / "artifacts" / "parts" / "segformer_b3_grids.done.npy")
    splits, _ = build_all_splits(cfg, which=(args.split,))
    w = json.loads((PROJECT_ROOT / "configs" / "r2_systems_frozen.json").read_text())["systems"]["R3 +edit +dense unmasked"]["weights"]
    C = load_r2(args.split)
    fz = json.loads((PROJECT_ROOT / "configs" / "prism_frozen.json").read_text())["prism"]
    mc = MaskConfig(**fz["mask"])
    ranks = {k: {} for k in ("unmasked", "clearclip", "segformer", "random_matched")}
    tz = {k: [] for k in ranks}
    stats = {}
    for cat in CATS:
        cc = C[cat]
        sp = splits[f"{args.split}_{cat}"]
        gal = sp.gallery
        assert all(done[sidx[a]] for a in gal), "segment all gallery images first"
        G = torch.from_numpy(grids_all[[sidx[a] for a in gal]].astype(np.float32) / 255).to(dev)  # [Gal,5,256]
        gpos = {a: i for i, a in enumerate(gal)}
        ref = torch.tensor([gpos[q.reference] for q in sp.queries], device=dev)
        fams = [modified_families(t) for t in cc.instructions]
        sub = np.array([bool(f & {"sleeve", "neckline", "length"}) for f in fams])
        sub_t = torch.as_tensor(sub, device=dev)
        mr = torch.stack([part_mask(G[ref[i]], fams[i]) for i in range(len(fams))]) * cc.fg_r
        pool = cc.pool.to(dev)
        mcand = torch.stack([part_mask(G[pool[i]], fams[i]) for i in range(len(fams))]) * cc.fg_c.float()
        mr = torch.where(sub_t[:, None], mr, torch.zeros_like(mr))
        mcand = torch.where(sub_t[:, None, None], mcand, torch.zeros_like(mcand))
        g = torch.Generator().manual_seed(0)
        Q, K, P = mcand.shape
        rr = random_blob_mask(cc.fg_r, coverage(mr, cc.fg_r), g)
        rc = random_blob_mask(cc.fg_c.float().reshape(Q * K, P), coverage(mcand.reshape(Q * K, P), cc.fg_c.float().reshape(Q * K, P)), g).view(Q, K, P)
        cr, ccand = change_masks(cc, mc)
        pres = {
            "unmasked": preserve_component(cc, "mnn", None, None, True, 0.0)[0],
            "clearclip": preserve_component(cc, "mnn", cr, ccand, True, 0.0)[0],
            "segformer": preserve_component(cc, "mnn", mr, mcand, True, 0.0)[0],
            "random_matched": preserve_component(cc, "mnn", rr, rc, True, 0.0)[0],
        }
        stats[cat] = {
            "n_subset": int(sub.sum()),
            "segformer_ref_cov_mean": float(coverage(mr, cc.fg_r)[sub_t].mean()),
            "frac_subset_with_nonempty_part_mask": float((coverage(mr, cc.fg_r)[sub_t] > 0.01).float().mean()),
            "clearclip_ref_cov_mean": float(coverage(cr, cc.fg_r)[sub_t].mean()),
        }
        for k, p in pres.items():
            f = fuse({"s1": cc.s1, "e_loc": cc.e_loc_abs, "dense": p}, w)
            ranks[k][cat] = reranked_target_ranks(cc, f).cpu().numpy()[sub]
            hit = (cc.pool == cc.tgt_idx[:, None]).any(1).cpu().numpy() & sub
            if hit.any():
                from prism.reranking.fusion import normalize

                z = normalize(p.float())
                hm = cc.pool == cc.tgt_idx[:, None]
                tz[k].append(float(z[hm & sub_t[:, None]].mean()))
        log.info(f"{cat}: {stats[cat]}")
    res = {}
    for k in ranks:
        rr = np.concatenate([ranks[k][c] for c in CATS])
        res[k] = {"R@10": float(np.mean(rr <= 10) * 100), "R@50": float(np.mean(rr <= 50) * 100), "target_z": float(np.mean(tz[k])), "n": int(len(rr))}
        res[k]["Avg"] = (res[k]["R@10"] + res[k]["R@50"]) / 2
        log.info(f"{args.split} part-addressable subset  {k:15s} R@10={res[k]['R@10']:.2f} R@50={res[k]['R@50']:.2f} Avg={res[k]['Avg']:.2f} target_z={res[k]['target_z']:+.3f} n={res[k]['n']}")
    boot = {f"{b} − {a}": paired_bootstrap(ranks[a], ranks[b], "Avg") for a, b in [("unmasked", "segformer"), ("clearclip", "segformer"), ("random_matched", "segformer"), ("unmasked", "clearclip")]}
    for k, b in boot.items():
        log.info(f"Δ {k}: {b['diff']:+.2f} [{b['ci95'][0]:+.2f}, {b['ci95'][1]:+.2f}]")
    save_json({"split": args.split, "weights": w, "stats": stats, "results": res, "bootstrap": boot}, PROJECT_ROOT / "outputs" / "results" / f"{args.split}_r2_partmask.json")


if __name__ == "__main__":
    main()

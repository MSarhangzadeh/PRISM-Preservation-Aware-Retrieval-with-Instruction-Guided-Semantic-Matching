#!/usr/bin/env python
"""Gate 3 — why does instruction-guided spatial masking fail?  Development split only (devA).

Each hypothesis gets a targeted measurement. The GT target is used ONLY for diagnosis, never for
scoring candidates. "target_z" = mean per-query z-score of the target's value within the pool
(queries with target in pool): how strongly a score singles out the true target.

H1 localisation   : do instruction masks fall where reference and target actually differ?
                    Δ = mean MNN match quality outside − inside the mask, for the target vs the
                    other pool candidates (same masks). Localisation is "valid" if Δ_target > Δ_others.
H2 representation : synthetic controlled edits on real garments (hue rotation of the garment,
                    stripe overlay, small shift+scale nuisance) — sensitivity of DINOv2 dense
                    preservation / DINOv2 CLS / CLIP global, normalised by the drop to an unrelated
                    garment of the same category.
H3 over-suppression: target_z of preservation computed OUTSIDE the mask (PRISM), INSIDE the mask
                    only, unmasked, and outside/inside coverage-matched random masks.
H4 correspondence : spatial displacement and mutual-match rate of MNN matches, target vs others.
H5 redundancy     : target_z of dense preservation after regressing out global DINO (per query).
H6 benchmark      : how similar are FashionIQ targets to their references, relative to the pool?
"""
from __future__ import annotations

import colorsys
import json
import random

import numpy as np
import torch

from prism.encoders.models import DinoEncoder, EncoderConfig
from prism.encoders.preprocess import IMAGENET_MEAN, IMAGENET_STD, PreprocessConfig, foreground_grid, geometric, load_rgb, to_tensor
from prism.evaluation.harness import build_context, load_config
from prism.reranking.fusion import FallbackConfig, MaskConfig, change_masks, normalize, preserve_component, random_matched_masks
from prism.reranking.study import PrismConfig, target_zscore
from prism.utils import PROJECT_ROOT, get_logger, save_json, set_seed
from prism.verification.preserve import grid_distance, match_scores, patch_sim

from dev_rerank_study import load  # noqa: E402

log = get_logger("diag")


def frozen_base() -> PrismConfig:
    fz = json.loads((PROJECT_ROOT / "configs" / "prism_frozen.json").read_text())["prism"]
    return PrismConfig(**{**fz, "mask": MaskConfig(**fz["mask"]), "fallback": FallbackConfig(**fz["fallback"])})


def tz(cc, x) -> float:
    return target_zscore(cc, x)


def main() -> None:
    set_seed(0)
    base = frozen_base()
    C = load("devA", 100, None)
    out: dict = {"split": "devA"}

    # ------------------------------------------------------------------ H3, H5, H6, H1
    h1, h3, h5, h6 = {}, {}, {}, {}
    for cat, cc in C.items():
        hit = cc.pool == cc.tgt_idx[:, None]
        ok = hit.any(1)
        mr, mc = change_masks(cc, base.mask)
        rr, rc = random_matched_masks(cc, base.mask, seed=0)
        S = base.strategy
        un = preserve_component(cc, S, None, None, True, base.keep_min)[0]
        outside = preserve_component(cc, S, mr, mc, True, keep_min=0.0)[0]
        inside = preserve_component(cc, S, cc.fg_r - mr, cc.fg_c.float() - mc, True, keep_min=0.0)[0]
        r_out = preserve_component(cc, S, rr, rc, True, keep_min=0.0)[0]
        r_in = preserve_component(cc, S, cc.fg_r - rr, cc.fg_c.float() - rc, True, keep_min=0.0)[0]
        h3[cat] = {k: tz(cc, v) for k, v in {"unmasked": un, "outside_instr": outside, "inside_instr": inside, "outside_random": r_out, "inside_random": r_in}.items()}
        # H5: residual of dense preservation after per-query OLS on global DINO
        x, y = normalize(cc.s_dino), normalize(un)
        beta = (x * y).mean(1, keepdim=True)
        resid = y - beta * x
        rho = float(((x - x.mean(1, keepdim=True)) * (y - y.mean(1, keepdim=True))).mean(1).div(x.std(1) * y.std(1) + 1e-6).mean())
        h5[cat] = {"target_z_dense": tz(cc, un), "target_z_dino_global": tz(cc, cc.s_dino), "pearson_dense_vs_dino_global": rho, "target_z_dense_residual": tz(cc, resid), "mean_beta": float(beta.mean())}
        # H6: target similarity to reference relative to pool
        kt = hit.float().argmax(1)
        ar = torch.arange(len(kt), device=kt.device)
        for name, sc in {"dino_cls": cc.s_dino, "clip_img": cc.s_img}.items():
            t = sc[ar, kt][ok]
            others = sc[ok].masked_fill(hit[ok], float("nan"))
            h6.setdefault(cat, {})[name] = {
                "target_mean": float(t.mean()),
                "pool_mean": float(torch.nanmean(others)),
                "pool_top1_mean": float(torch.nan_to_num(others, nan=-9).max(1).values.mean()),
                "frac_target_is_pool_argmax": float((t >= torch.nan_to_num(others, nan=-9).max(1).values).float().mean()),
                "frac_target_above_pool_median": float((t[:, None] > torch.nan_to_num(others, nan=9)).float().mean()),
            }
        # H1: is match quality lower INSIDE the mask for the target than for other candidates?
        a = cc.match[S][0].float()  # ref->cand per ref patch [Q,K,P]
        fgw = cc.fg_r * (cc.fg_r >= 0.25)
        w_in = (mr * fgw)[:, None, :]
        w_out = ((1 - mr) * fgw)[:, None, :]
        q_in = (a * w_in).sum(-1) / w_in.sum(-1).clamp_min(1e-6)
        q_out = (a * w_out).sum(-1) / w_out.sum(-1).clamp_min(1e-6)
        d = q_out - q_in  # positive = mask region is less preserved than the rest
        wr_in = (rr * fgw)[:, None, :]
        wr_out = ((1 - rr) * fgw)[:, None, :]
        dr = (a * wr_out).sum(-1) / wr_out.sum(-1).clamp_min(1e-6) - (a * wr_in).sum(-1) / wr_in.sum(-1).clamp_min(1e-6)
        dt = d[ar, kt][ok]
        do = d[ok].masked_fill(hit[ok], float("nan"))
        drt = dr[ar, kt][ok]
        dro = dr[ok].masked_fill(hit[ok], float("nan"))
        h1[cat] = {
            "delta_target_instr": float(dt.mean()),
            "delta_others_instr": float(torch.nanmean(do)),
            "delta_target_random": float(drt.mean()),
            "delta_others_random": float(torch.nanmean(dro)),
            "localisation_signal": float(dt.mean() - torch.nanmean(do)),
            "random_signal": float(drt.mean() - torch.nanmean(dro)),
        }
        log.info(f"{cat}: H1 {h1[cat]}")
        log.info(f"{cat}: H3 {h3[cat]}")
        log.info(f"{cat}: H5 {h5[cat]}")
        log.info(f"{cat}: H6 {h6[cat]}")
    out.update({"H1_localisation": h1, "H3_over_suppression": h3, "H5_redundancy": h5, "H6_benchmark": h6})
    del C
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------ H4 correspondence geometry
    cfg = load_config()
    h4 = {}
    dist = grid_distance("cuda")
    for cat in ("dress", "shirt", "toptee"):
        ctx = build_context(cfg, splits=("devA",), dense=True, categories=(cat,), with_clip=False)
        bank = ctx.banks[f"devA_{cat}"]
        cc = load("devA", 100, None)[cat]
        hit = cc.pool == cc.tgt_idx[:, None]
        qs = torch.nonzero(hit.any(1)).flatten()[:600]
        g = torch.Generator().manual_seed(0)
        disp_t, disp_o, mut_t, mut_o = [], [], [], []
        for q in qs.tolist():
            kt = int(hit[q].float().argmax())
            others = [k for k in torch.randperm(100, generator=g).tolist() if k != kt][:5]
            r = bank.ref_idx[q]
            cands = cc.pool[q, [kt] + others]
            Sm = patch_sim(bank.dino_patch[r][None], bank.dino_patch[cands][None])[0]  # [6,P,P]
            fgr, fgc = bank.fg[r], bank.fg[cands]
            valid = (fgr[None, :, None] >= 0.25) & (fgc[:, None, :] >= 0.25)
            Sv = Sm.masked_fill(~valid, -4)
            j = Sv.argmax(-1)  # [6,P] best cand patch for each ref patch
            back = Sv.argmax(-2)  # [6,Q]
            mutual = torch.gather(back, 1, j) == torch.arange(256, device=j.device)
            fg_ok = (fgr >= 0.25)[None].expand_as(mutual)
            d = dist[torch.arange(256, device=j.device)[None].expand_as(j), j]
            m = mutual & fg_ok
            disp_t.append(float(d[0][m[0]].mean()) if m[0].any() else np.nan)
            disp_o.append(float(d[1:][m[1:]].mean()) if m[1:].any() else np.nan)
            mut_t.append(float(m[0].float().sum() / fg_ok[0].float().sum().clamp_min(1)))
            mut_o.append(float(m[1:].float().sum() / fg_ok[1:].float().sum().clamp_min(1)))
        h4[cat] = {
            "n_queries": len(qs),
            "mutual_rate_target": float(np.nanmean(mut_t)),
            "mutual_rate_others": float(np.nanmean(mut_o)),
            "mean_displacement_target_patches": float(np.nanmean(disp_t)),
            "mean_displacement_others_patches": float(np.nanmean(disp_o)),
        }
        log.info(f"{cat}: H4 {h4[cat]}")
        del ctx, bank, cc
        torch.cuda.empty_cache()
    out["H4_correspondence"] = h4

    # ------------------------------------------------------------------ H2 synthetic sensitivity
    out["H2_representation"] = synthetic_sensitivity(cfg)
    save_json(out, PROJECT_ROOT / "outputs" / "results" / "devA_masking_diagnosis.json")


def _stripes(arr: np.ndarray, fg: np.ndarray, period: int = 12) -> np.ndarray:
    out = arr.copy()
    rows = (np.arange(arr.shape[0]) // (period // 2)) % 2 == 0
    sel = fg & rows[:, None]
    out[sel] = (out[sel] * 0.25).astype(np.uint8)
    return out


def _hue(arr: np.ndarray, fg: np.ndarray, shift: float = 0.5) -> np.ndarray:
    a = arr.astype(np.float32) / 255.0
    import matplotlib.colors as mc

    hsv = mc.rgb_to_hsv(a)
    hsv[..., 0] = np.where(fg, (hsv[..., 0] + shift) % 1.0, hsv[..., 0])
    hsv[..., 1] = np.where(fg, np.maximum(hsv[..., 1], 0.5), hsv[..., 1])  # make colour visible on grey garments
    return (mc.hsv_to_rgb(hsv) * 255).astype(np.uint8)


def synthetic_sensitivity(cfg) -> dict:
    """Controlled edits on 200 real devA garments (automatic, synthetic; not a substitute for real data)."""
    from PIL import Image

    from prism.datasets.splits import build_all_splits
    from prism.encoders.models import ClipEncoder
    from prism.encoders.preprocess import CLIP_MEAN, CLIP_STD

    splits, fiq = build_all_splits(cfg, which=("devA",))
    pc = PreprocessConfig(**cfg["preprocess"])
    enc = EncoderConfig(**cfg["encoders"])
    dino, clip = DinoEncoder(enc), ClipEncoder(enc)
    rng = random.Random(0)
    imgs = rng.sample(sorted({q.reference for k, sp in splits.items() for q in sp.queries}), 200)
    edits = {"identity": [], "hue": [], "stripes": [], "shift_scale": [], "other_garment": []}
    base_ims = [geometric(load_rgb(fiq.image_path(a)), pc) for a in imgs]
    for i, im in enumerate(base_ims):
        arr = np.array(im)
        fg = arr.min(2) < pc.fg_threshold
        edits["identity"].append(im)
        edits["hue"].append(Image.fromarray(_hue(arr, fg)))
        edits["stripes"].append(Image.fromarray(_stripes(arr, fg)))
        w = im.size[0]
        sc = im.resize((int(w * 0.9), int(w * 0.9)))
        canvas = Image.new("RGB", (w, w), (255, 255, 255))
        canvas.paste(sc, (int(w * 0.08), int(w * 0.02)))
        edits["shift_scale"].append(canvas)
        edits["other_garment"].append(base_ims[(i + 1) % len(base_ims)])

    def enc_all(ims):
        xd = torch.stack([to_tensor(m, IMAGENET_MEAN, IMAGENET_STD) for m in ims]).cuda()
        xc = torch.stack([to_tensor(m, CLIP_MEAN, CLIP_STD) for m in ims]).cuda()
        fg = torch.stack([torch.from_numpy(foreground_grid(m, pc)) for m in ims]).cuda()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            c, p = dino.encode_image(xd)
            g, _ = clip.encode_image(xc)
        return c, p, g, fg

    R = enc_all(edits["identity"])
    dist = grid_distance("cuda")
    res = {}
    for name, ims in edits.items():
        c, p, g, fg = enc_all(ims)
        S = patch_sim(R[1], p[:, None])  # [N,1,P,P]
        a, b = match_scores(S, R[3], fg[:, None], "mnn", dist)
        from prism.verification.preserve import preservation

        pres, _ = preservation(a, b, R[3], fg[:, None], None, None, True, 0.0)
        res[name] = {
            "dino_dense_mnn": float(pres.mean()),
            "dino_cls": float((R[0] * c).sum(-1).mean()),
            "clip_global": float((R[2] * g).sum(-1).mean()),
        }
    # normalised sensitivity: (identity - edit) / (identity - other_garment)
    norm = {}
    for name in ("hue", "stripes", "shift_scale"):
        norm[name] = {k: (res["identity"][k] - res[name][k]) / max(1e-6, res["identity"][k] - res["other_garment"][k]) for k in res["identity"]}
    log.info(f"H2 raw {res}")
    log.info(f"H2 normalised drop (fraction of identity→other-garment gap) {norm}")
    return {"raw_similarity": res, "normalised_drop": norm, "n_images": len(imgs)}


if __name__ == "__main__":
    main()

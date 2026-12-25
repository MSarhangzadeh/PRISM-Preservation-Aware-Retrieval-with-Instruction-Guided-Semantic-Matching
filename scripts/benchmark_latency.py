#!/usr/bin/env python
"""RQ3 — online single-query latency of PRISM v1 and v2 (devA dress gallery; timings on a SHARED GPU).

Offline (excluded from online latency, reported separately): image features (CLIP global, dense
ClearCLIP, DINOv2 CLS/patches, foreground grids), per-image attribute distributions, and the
textual-inversion base query "a photo of $" per image.
Online per query (batch size 1, CUDA-synchronised, 20 warm-up + N timed queries):
  v1: CLIP text (instruction + phrases) → Stage I α-sum over the gallery → top-K →
      Stage II [localised phrase evidence, ClearCLIP masks, DINOv2 MNN masked preservation, fusion]
  v2: φ(ref) + 2 composed text passes → PDV-F → top-K → Stage II [phrase evidence, attribute
      edit + attribute-selective preservation, DINOv2 global, fusion]
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from prism.attributes.ontology import FAMILY_NAMES, modified_families, requested
from prism.attributes.selective import AttributeSpace, bhattacharyya
from prism.evaluation.harness import build_context, load_config
from prism.localization.instruction import split_phrases
from prism.localization.masks import phrase_relevance, soft_mask_from_relevance
from prism.reranking.fusion import normalize
from prism.retrieval.textual_inversion import composed_queries, load_phi, pdv_f, ref_unnormalised
from prism.utils import PROJECT_ROOT, get_logger, save_json
from prism.verification.edit import phrase_evidence
from prism.verification.preserve import grid_distance, match_scores, patch_sim, preservation

log = get_logger("bench")


def sync():
    torch.cuda.synchronize()


def main() -> None:
    cfg = load_config()
    ctx = build_context(cfg, splits=("devA",), dense=False, categories=("dress",))
    bank = ctx.banks["devA_dress"]
    # load only what the online pipeline needs, streaming the large last-block cache from disk
    sidx = ctx.store.index()
    rows = np.array([sidx[a] for a in bank.split.gallery])
    order = np.argsort(rows)
    dp = np.empty((len(rows), 256, 768), dtype=np.float16)
    dp[order] = ctx.store.array("dino_patch")[rows[order]]
    bank.dino_patch = torch.from_numpy(dp).cuda()
    del dp
    lastin_mm = ctx.store.array("clip_lastin")

    def lastin_rows(i0, i1):
        r = rows[i0:i1]
        o = np.argsort(r)
        x = np.empty((len(r), 257, 1024), dtype=np.float16)
        x[o] = lastin_mm[r[o]]
        return torch.from_numpy(x).cuda()

    clip = ctx.clip
    dev = "cuda"
    t_off = {}
    sync()
    t0 = time.perf_counter()
    Dc = torch.empty(bank.n_gallery, 256, 768, dtype=torch.float16, device=dev)
    for i in range(0, bank.n_gallery, 256):
        with torch.autocast("cuda", dtype=torch.float16):
            Dc[i : i + 256] = clip.dense_from_lastin(lastin_rows(i, i + 256), "clearclip").half()
    sync()
    t_off["dense_clip_gallery_s"] = time.perf_counter() - t0
    space = AttributeSpace(clip.encode_text, "dress")
    t0 = time.perf_counter()
    dist = space.distributions(bank.clip_g)
    sync()
    t_off["attribute_distributions_gallery_s"] = time.perf_counter() - t0
    phi = load_phi("lincir")
    # unnormalised reference embeddings (offline per image)
    t0 = time.perf_counter()
    ref_u_all = torch.cat([ref_unnormalised(clip.model, lastin_rows(i, i + 128)) for i in range(0, bank.n_gallery, 128)])
    sync()
    t_off["unnormalised_global_gallery_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    base_all = torch.cat([composed_queries(clip, phi, ref_u_all[i : i + 256], [("x", "y")] * len(ref_u_all[i : i + 256]))[1] for i in range(0, bank.n_gallery, 256)])
    sync()
    t_off["textual_inversion_base_query_gallery_s"] = time.perf_counter() - t0
    # stacked distributions for one-shot Bhattacharyya over all families
    Dall = torch.cat([dist[f] for f in FAMILY_NAMES], 1)  # [G, sumV]
    seg = torch.cat([torch.full((dist[f].shape[1],), j, device=dev) for j, f in enumerate(FAMILY_NAMES)])
    torch.cuda.empty_cache()
    dist_m = grid_distance(dev)
    fs = json.loads((PROJECT_ROOT / "configs" / "stage1_v2.json").read_text())["stage1"]
    w2 = json.loads((PROJECT_ROOT / "configs" / "r2_systems_frozen.json").read_text())["systems"]["R7a +edit +attr-edit +DINO +attr-selective"]["weights"]
    G = bank.clip_g

    @torch.no_grad()
    def v1(q, K):
        T = {}
        sync(); a = time.perf_counter()
        ins = bank.instructions[q]
        ps = list(dict.fromkeys(split_phrases(ins)))[:6]
        E = clip.encode_text([ins] + ps)
        t, Tp = E[:1], E[1:][None]
        sync(); T["text"] = time.perf_counter() - a; a = time.perf_counter()
        r = bank.ref_idx[q]
        s = 0.3 * (G[r] @ G.T) + 0.7 * (t[0] @ G.T)
        s1, pool = s.topk(K)
        sync(); T["stage1"] = time.perf_counter() - a; a = time.perf_counter()
        fgr, fgc = bank.fg[r][None], bank.fg[pool][None]
        e = phrase_evidence(Dc[pool][None], fgc, Tp, torch.ones(1, Tp.shape[1], dtype=torch.bool, device=dev))
        zr = phrase_relevance(Dc[r][None], fgr, Tp[0])
        zc = phrase_relevance(Dc[pool][None], fgc, Tp[0])
        mr = soft_mask_from_relevance(zr, fgr, 4.0, 0.5)
        mc = soft_mask_from_relevance(zc, fgc, 4.0, 0.5)
        S = patch_sim(bank.dino_patch[r][None], bank.dino_patch[pool][None])
        m1, m2 = match_scores(S, fgr, fgc, "mnn", dist_m)
        pres, _ = preservation(m1, m2, fgr, fgc, mr, mc, True, 0.3)
        f = normalize(s1[None]) + 0.5 * normalize(e) + 0.5 * normalize(pres)
        order = f[0].argsort(descending=True)
        _ = pool[order]
        sync(); T["stage2"] = time.perf_counter() - a
        return T

    @torch.no_grad()
    def v2(q, K):
        T = {}
        sync(); a = time.perf_counter()
        qq = bank.queries[q]
        r = bank.ref_idx[q]
        comp, base = composed_queries(clip, phi, ref_u_all[r][None], [qq.captions], base=base_all[r][None])
        ins = bank.instructions[q]
        ps = list(dict.fromkeys(split_phrases(ins)))[:6]
        Tp = clip.encode_text(ps)[None]
        sync(); T["text"] = time.perf_counter() - a; a = time.perf_counter()
        qv = pdv_f(base, comp, G[r][None], fs["a_i"], fs["a_t"], fs["beta"])
        s1, pool = (qv[0] @ G.T).topk(K)
        sync(); T["stage1"] = time.perf_counter() - a; a = time.perf_counter()
        fgc = bank.fg[pool][None]
        e = phrase_evidence(Dc[pool][None], fgc, Tp, torch.ones(1, Tp.shape[1], dtype=torch.bool, device=dev))
        mods = modified_families(ins)
        keep = torch.tensor([0.0 if f in mods else 1.0 for f in FAMILY_NAMES], device=dev)
        prod = (Dall[r][None] * Dall[pool]).clamp_min(0).sqrt()  # [K, sumV]
        bc = torch.zeros(K, len(FAMILY_NAMES), device=dev).index_add_(1, seg, prod)
        ap = (bc * keep).sum(-1) / keep.sum().clamp_min(1e-6)
        parts = []
        for fam, d in requested(ins).items():
            pc = dist[fam][pool]
            if d["values"]:
                parts.append(normalize(torch.log(pc[:, d["values"]].sum(-1) + 1e-6)[None])[0])
            if d["direction"]:
                ordv = torch.arange(pc.shape[1], device=dev, dtype=torch.float32) / (pc.shape[1] - 1)
                parts.append(normalize((d["direction"] * (pc * ordv).sum(-1))[None])[0])
        ea = torch.stack(parts).mean(0) if parts else torch.zeros(K, device=dev)
        sd = bank.dino_g[r] @ bank.dino_g[pool].T
        f = normalize(s1[None]) + w2["e_loc"] * normalize(e) + w2["e_attr"] * normalize(ea[None]) + w2["s_dino"] * normalize(sd[None]) + w2["attr_selective"] * normalize(ap[None])
        _ = pool[f[0].argsort(descending=True)]
        sync(); T["stage2"] = time.perf_counter() - a
        return T

    out = {"offline": t_off, "gpu": torch.cuda.get_device_name(0), "note": "shared GPU (other users' jobs running): contended timings", "gallery_size": bank.n_gallery}
    rng = np.random.default_rng(0)
    qs = rng.choice(len(bank.queries), 220, replace=False)
    for name, fn in (("v1", v1), ("v2", v2)):
        for K in (50, 100, 200, 500):
            torch.cuda.reset_peak_memory_stats()
            base_mem = torch.cuda.memory_allocated()
            recs = [fn(int(q), K) for q in qs]
            recs = recs[20:]
            tot = np.array([sum(r.values()) for r in recs]) * 1000
            out[f"{name}_K{K}"] = {
                **{f"{k}_median_ms": float(np.median([r[k] for r in recs]) * 1000) for k in recs[0]},
                "total_median_ms": float(np.median(tot)),
                "total_p95_ms": float(np.percentile(tot, 95)),
                "peak_extra_gpu_mb": (torch.cuda.max_memory_allocated() - base_mem) / 1e6,
                "n": len(recs),
            }
            log.info(f"{name} K={K}: {out[f'{name}_K{K}']}")
    save_json(out, PROJECT_ROOT / "outputs" / "benchmarks" / "latency_online.json")


if __name__ == "__main__":
    main()

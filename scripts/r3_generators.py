#!/usr/bin/env python
"""Does the verification transfer across candidate generators WITHOUT retuning? (Round III, Priority V)

For each generator (S0 CLIP alpha-sum, LinCIR alone, SEARLE-XL alone, PDV-F(SEARLE), PDV-F(LinCIR) = Stage I v2)
the top-100 pool is reranked by Stage II systems with weights FROZEN on Stage I v2 pools of devA:
  gen alone | + fusion control (R2: s1 + e_loc + DINO global) | + PRISM v2 (R7a) | + simplified v2 (R7u) | + PRISM v3.
Components use the same definitions as the Round II caches (e_loc = ClearCLIP phrase evidence, J = 6 phrases;
s_dino = DINOv2 CLS cosine; v2 attribute terms from v2 prompts; v3 terms from the v3 tables).
Identical pools within a generator; different generators have different pools (labelled as such).

    PYTHONPATH=src:scripts python scripts/r3_generators.py --split devC        # exploratory, declared beforehand
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from prism.attributes.ontology import FAMILY_NAMES, modified_families, requested
from prism.attributes.selective import bhattacharyya
from prism.evaluation.harness import build_context, load_config
from prism.evaluation.metrics import paired_bootstrap, summarize
from prism.reranking.components import build_phrases
from prism.reranking.fusion import fuse, normalize
from prism.reranking.intent_scoring import TABLES, AttrTable, IntentConfig, intent_components
from prism.retrieval.first_stage import ranks_from_scores
from prism.utils import PROJECT_ROOT, get_logger, save_json
from prism.verification.edit import phrase_evidence

from run_stage1_v2 import stage1_scores  # noqa: E402

log = get_logger("r3_gen")
CATS = ("dress", "shirt", "toptee")
S1V2 = json.loads((PROJECT_ROOT / "configs" / "stage1_v2.json").read_text())["stage1"]
GENERATORS = {
    "S0 CLIP alpha-sum (v1 Stage I)": {"method": "S0"},
    "LinCIR alone": {"method": "alone", "phi": "lincir"},
    "SEARLE-XL alone": {"method": "alone", "phi": "searle"},
    "PDV-F (SEARLE-XL)": {**S1V2, "phi": "searle"},
    "PDV-F (LinCIR) = Stage I v2": S1V2,
}


def v2_terms(tab2: AttrTable, pool, ref, instructions):
    Q, K = pool.shape
    e = torch.zeros(Q, K)
    sel, uni = torch.zeros(Q, K), torch.zeros(Q, K)
    for i, ins in enumerate(instructions):
        parts = []
        for f, d in requested(ins).items():
            pc = tab2.dist[f][pool[i]]
            if d["values"]:
                parts.append(normalize(torch.log(pc[:, d["values"]].sum(-1) + 1e-6)[None])[0])
            if d["direction"]:
                V = pc.shape[1]
                parts.append(normalize((d["direction"] * (pc * torch.arange(V) / (V - 1)).sum(-1))[None])[0])
        if parts:
            e[i] = torch.stack(parts).mean(0)
        bc = torch.stack([bhattacharyya(tab2.dist[f][ref[i]][None], tab2.dist[f][pool[i]]) for f in FAMILY_NAMES], -1)
        keep = torch.tensor([0.0 if f in modified_families(ins) else 1.0 for f in FAMILY_NAMES])
        sel[i] = (bc * keep).sum(-1) / keep.sum().clamp_min(1e-6)
        uni[i] = bc.mean(-1)
    return e, sel, uni


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--K", type=int, default=100)
    args = ap.parse_args()
    cfg = load_config()
    r2 = json.loads((PROJECT_ROOT / "configs" / "r2_systems_frozen.json").read_text())["systems"]
    v3 = json.loads((PROJECT_ROOT / "configs" / "prism_v3_frozen.json").read_text())
    icfg = IntentConfig(**v3["intent_config"])
    SYS = {"alone": {"s1": 1.0}, "+ fusion control (R2)": r2["R2 +edit +DINO-global (v1-style global)"]["weights"],
           "+ PRISM v2 (R7a)": r2["R7a +edit +attr-edit +DINO +attr-selective"]["weights"],
           "+ simplified v2 (R7u)": r2["R7u +edit +attr-edit +DINO +attr-uniform"]["weights"], "+ PRISM v3": v3["weights"]}
    ctx = build_context(cfg, splits=(args.split,), dense=True, dense_device="cpu")
    ranks = {g: {s: {} for s in SYS} for g in GENERATORS}
    cand_recall = {g: {} for g in GENERATORS}
    for cat in CATS:
        bank = ctx.banks[f"{args.split}_{cat}"]
        dev = bank.device
        Dc = torch.empty(bank.n_gallery, 256, 768, dtype=torch.float16)
        for i in range(0, bank.n_gallery, 64):
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                Dc[i : i + 64] = ctx.clip.dense_from_lastin(bank.clip_lastin[i : i + 64].to(dev), "clearclip").half().cpu()
        phrases, valid, _ = build_phrases(bank.instructions, 6)
        flat = [p for ps in phrases for p in ps]
        E = ctx.text_cache.encode(flat, dev)
        Tp = torch.zeros(len(phrases), 6, E.shape[1], device=dev)
        o = 0
        for i, ps in enumerate(phrases):
            Tp[i, : len(ps)] = E[o : o + len(ps)]
            o += len(ps)
        valid = valid.to(dev)
        tab3 = AttrTable(args.split, cat)
        tab2 = AttrTable.__new__(AttrTable)
        d2 = torch.load(TABLES.parent / "r3_tables_v2prompts" / f"{args.split}_{cat}.pt")
        tab2.dist = {f: d2["dist"][f].float() for f in FAMILY_NAMES}
        ref = torch.as_tensor(bank.ref_idx).cpu()
        tgt = torch.as_tensor(bank.tgt_idx).cpu()
        for g, spec in GENERATORS.items():
            with torch.no_grad():
                S = stage1_scores(ctx, args.split, cat, spec)
                rank_full = ranks_from_scores(S)
                r1 = rank_full[torch.arange(len(tgt), device=S.device), tgt.to(S.device)].cpu() + 1
                s1, pool = S.topk(args.K, dim=1)
                del S, rank_full
                pool_c, s1 = pool.cpu(), s1.cpu()
                t = {"s1": s1, "s_dino": torch.einsum("qd,qkd->qk", bank.dino_g[ref.to(dev)], bank.dino_g[pool]).cpu()}
                el = torch.empty(len(tgt), args.K)
                for b in range(0, len(tgt), 16):
                    sl = slice(b, b + 16)
                    el[sl] = phrase_evidence(Dc[pool_c[sl]].to(dev), bank.fg[pool[sl]], Tp[sl], valid[sl]).cpu()
                t["e_loc"] = el
            t["e_attr"], t["attr_selective"], t["attr_uniform"] = v2_terms(tab2, pool_c, ref, bank.instructions)
            t.update({k: v for k, v in intent_components(tab3, pool_c, ref, bank.instructions, icfg).items() if v.dim() == 2})
            inpool = (pool_c == tgt[:, None])
            cand_recall[g][cat] = float(inpool.any(1).float().mean() * 100)
            for s, w in SYS.items():
                f = fuse({k: t[k] for k in w}, w)
                order = torch.sort(f, dim=1, descending=True, stable=True).indices
                hit = torch.gather(pool_c, 1, order) == tgt[:, None]
                rk = torch.where(hit.any(1), hit.float().argmax(1) + 1, r1)
                ranks[g][s][cat] = rk.numpy().astype(float)
            log.info(f"{cat} {g}: " + " ".join(f"{s}={np.mean([np.mean(ranks[g][s][cat] <= 10)]) * 100:.2f}" for s in SYS))
    out = {"split": args.split, "K": args.K, "weights_frozen_on": "devA Stage I v2 pools", "generators": {}}
    for g in GENERATORS:
        rep = {s: {k: float(np.mean([summarize(ranks[g][s][c])[k] for c in CATS])) for k in ("R@10", "R@50")} for s in SYS}
        for s in rep:
            rep[s]["Avg"] = (rep[s]["R@10"] + rep[s]["R@50"]) / 2
        boot = {f"{b} − {a}": paired_bootstrap(ranks[g][a], ranks[g][b], "Avg") for a, b in
                [("alone", "+ PRISM v3"), ("alone", "+ PRISM v2 (R7a)"), ("+ PRISM v2 (R7a)", "+ PRISM v3"), ("+ simplified v2 (R7u)", "+ PRISM v3"),
                 ("+ fusion control (R2)", "+ PRISM v3")]}
        out["generators"][g] = {"systems": rep, "bootstrap": boot, "cand_recall@K": float(np.mean(list(cand_recall[g].values())))}
        log.info(f"{g}: " + " | ".join(f"{s} {rep[s]['Avg']:.2f}" for s in SYS) + " || " +
                 " ".join(f"{k}: {v['diff']:+.2f} [{v['ci95'][0]:+.2f},{v['ci95'][1]:+.2f}]" for k, v in boot.items()))
    save_json(out, PROJECT_ROOT / "outputs" / "results" / f"{args.split}_r3_generators.json")


if __name__ == "__main__":
    main()

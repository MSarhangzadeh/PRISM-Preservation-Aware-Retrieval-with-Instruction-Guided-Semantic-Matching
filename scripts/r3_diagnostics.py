#!/usr/bin/env python
"""Round III Gate 2 — mechanistic diagnostics on DEVELOPMENT data (devA by default), Stage I v2 pools.

1. Evidence validity: does each requirement's evidence rank the annotated target above the other pool
   candidates?  AUC_target = P(e(target) > e(candidate)) averaged over queries whose target is in the
   pool (0.5 = uninformative). Required / prohibited values, comparatives per family and per measurement
   (CLIP prompt-pair scalar vs measured CIELAB). For comparatives also the direction agreement
   P(d*(m_target - m_ref) > 0) against the same rate for random pool candidates.
2. Identity attraction: exact reference and CLIP near-duplicates (cos >= thr) in the v2 top-10; how
   often the TARGET itself is a near-duplicate of the reference; satisfaction of the reference vs target.
3. Preservation over-constraint: for families the instruction does NOT mention, how often the target's
   confident attribute value differs from the reference's, vs random pool candidates; AUC of agreement.
Writes outputs/results/r3_diagnostics_{split}.json.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from prism.attributes.intent import parse_intent
from prism.attributes.ontology import FAMILY_NAMES
from prism.datasets.splits import build_all_splits
from prism.evaluation.harness import load_config, open_store
from prism.reranking.fusion import fuse
from prism.reranking.intent_scoring import AttrTable, IntentConfig, query_components
from prism.utils import PROJECT_ROOT, get_logger, save_json

from r2_attr_study import CATS, Comps, load_r2  # noqa: E402

log = get_logger("r3_diag")


def auc_row(v: torch.Tensor, t: int) -> float:
    """P(v[t] > v[c]) over c != t, ties count 1/2."""
    o = torch.cat([v[:t], v[t + 1:]])
    return float(((v[t] > o).float() + 0.5 * (v[t] == o).float()).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="devA")
    ap.add_argument("--dup_thr", type=float, default=0.95)
    args = ap.parse_args()
    assert args.split in ("devA", "devB"), "diagnostics are development-only"
    os.environ.setdefault("PRISM_DEVICE", "cpu")
    cfg = load_config()
    splits, _ = build_all_splits(cfg, which=(args.split,))
    C = load_r2(args.split)
    comps = Comps(C)
    w2 = json.loads((PROJECT_ROOT / "configs" / "prism_v2_frozen.json").read_text())["stage2_weights"]
    w2 = {"s1": 1.0, "e_loc": w2["e_loc"], "e_attr": w2["e_attr"], "s_dino": w2["s_dino"], "attr_selective": w2["attr_selective"]}
    store = open_store(cfg)
    sidx = store.index()
    Gall = store.array("clip_global")
    icfg_clip, icfg_lab = IntentConfig(), IntentConfig(lab_lightness=True, lab_colorfulness=True)
    acc: dict = {"req": [], "proh": [], "cmp": {}, "dir_agree": {}, "dir_agree_pool": {}}
    ident = {"ref_top10": [], "dup_top10": [], "target_is_dup": [], "n_dup_pool": [], "sat_ref": [], "sat_tgt": [], "sat_pool": [], "sat_tgt_gt_ref": []}
    pres = {f: {"tgt_diff": [], "pool_diff": [], "auc": []} for f in FAMILY_NAMES}
    pres_mentioned = {f: {"tgt_diff": [], "pool_diff": []} for f in FAMILY_NAMES}
    for cat in CATS:
        cc = C[cat]
        sp = splits[f"{args.split}_{cat}"]
        gi = sp.gallery_index()
        tab = AttrTable(args.split, cat)
        rows = np.array([sidx[a] for a in sp.gallery])
        o = np.argsort(rows)
        G = np.empty((len(rows), Gall.shape[1]), np.float32)
        G[o] = Gall[rows[o]]
        G = torch.nn.functional.normalize(torch.from_numpy(G), dim=-1)
        fv2 = fuse({k: comps.t[cat][k] for k in w2}, w2)
        order = torch.sort(fv2, dim=1, descending=True, stable=True).indices
        top10 = torch.gather(cc.pool, 1, order)[:, :10].cpu()
        pool_all = cc.pool.cpu()
        for qi, q in enumerate(sp.queries):
            it = parse_intent(cc.instructions[qi])
            ref, tgt = gi[q.reference], gi[q.target]
            pool = pool_all[qi]
            hit = (pool == tgt).nonzero()
            # identity attraction
            cos = G[pool] @ G[ref]
            dup = (cos >= args.dup_thr) & (pool != ref)
            ident["ref_top10"].append(bool((top10[qi] == ref).any()))
            ident["dup_top10"].append(bool(((G[top10[qi]] @ G[ref] >= args.dup_thr) & (top10[qi] != ref)).any()))
            ident["target_is_dup"].append(bool(float(G[tgt] @ G[ref]) >= args.dup_thr))
            ident["n_dup_pool"].append(int(dup.sum()))
            # preservation over-constraint (confident reference value)
            for f in FAMILY_NAMES:
                pr, pt, pc = tab.dist[f][ref], tab.dist[f][tgt], tab.dist[f][pool]
                if pr.max() < 0.5:
                    continue
                a = int(pr.argmax())
                bucket = pres_mentioned[f] if f in it.mentioned else pres[f]
                bucket["tgt_diff"].append(int(pt.argmax()) != a)
                bucket["pool_diff"].append(float((pc.argmax(-1) != a).float().mean()))
                if f not in it.mentioned and len(hit):
                    from prism.attributes.selective import bhattacharyya
                    pres[f]["auc"].append(auc_row(bhattacharyya(pr[None], pc), int(hit[0])))
            if not it.atoms:
                continue
            comp = query_components(tab, pool, ref, it, icfg_clip)
            if len(hit):
                t = int(hit[0])
                sat = comp["sat"]
                sref = float(query_components(tab, torch.tensor([ref, ref]), ref, it, icfg_clip)["sat"][0])
                ident["sat_ref"].append(sref)
                ident["sat_tgt"].append(float(sat[t]))
                ident["sat_pool"].append(float(sat.mean()))
                ident["sat_tgt_gt_ref"].append(float(sat[t]) > sref)
                for a in it.atoms:
                    if a.kind == "value" and not a.comparative:
                        p = tab.dist[a.family][pool][:, list(a.values)].sum(-1)
                        (acc["req"] if a.polarity > 0 else acc["proh"]).append(auc_row(p if a.polarity > 0 else -p, t))
            for a in it.atoms:
                if a.kind == "value" and not a.comparative:
                    continue
                name = a.family if a.kind != "value" else f"{a.family}-value"
                for tag, icfg in (("clip", icfg_clip), ("lab", icfg_lab)):
                    if tag == "lab" and a.family not in ("lightness", "colorfulness"):
                        continue
                    key = f"{name}/{tag}"
                    m = tab.measure(a, pool, icfg)
                    mt = tab.measure(a, torch.tensor([tgt]), icfg)[0]
                    mr = tab.measure(a, torch.tensor([ref]), icfg)[0]
                    acc["dir_agree"].setdefault(key, []).append(float(a.direction * (mt - mr) > 0))
                    acc["dir_agree_pool"].setdefault(key, []).append(float((a.direction * (m - mr) > 0).float().mean()))
                    if len(hit):
                        acc["cmp"].setdefault(key, []).append(auc_row(a.direction * m, int(hit[0])))
        log.info(f"{cat} done")
    res = {"split": args.split, "dup_thr": args.dup_thr,
           "evidence_auc": {"required": (float(np.mean(acc["req"])), len(acc["req"])), "prohibited": (float(np.mean(acc["proh"])), len(acc["proh"])),
                            **{k: (float(np.mean(v)), len(v)) for k, v in sorted(acc["cmp"].items())}},
           "comparative_direction_agreement": {k: {"target": float(np.mean(v)), "random_pool": float(np.mean(acc["dir_agree_pool"][k])), "n": len(v)} for k, v in sorted(acc["dir_agree"].items())},
           "identity": {k: float(np.mean(v)) for k, v in ident.items() if v},
           "identity_n": {k: len(v) for k, v in ident.items()},
           "preservation_unmentioned": {f: {"target_differs": float(np.mean(d["tgt_diff"])) if d["tgt_diff"] else None, "pool_differs": float(np.mean(d["pool_diff"])) if d["pool_diff"] else None,
                                            "agreement_auc": float(np.mean(d["auc"])) if d["auc"] else None, "n": len(d["tgt_diff"])} for f, d in pres.items()},
           "preservation_mentioned": {f: {"target_differs": float(np.mean(d["tgt_diff"])) if d["tgt_diff"] else None, "pool_differs": float(np.mean(d["pool_diff"])) if d["pool_diff"] else None, "n": len(d["tgt_diff"])} for f, d in pres_mentioned.items()}}
    print(json.dumps(res, indent=1))
    save_json(res, PROJECT_ROOT / "outputs" / "results" / f"r3_diagnostics_{args.split}.json")


if __name__ == "__main__":
    main()

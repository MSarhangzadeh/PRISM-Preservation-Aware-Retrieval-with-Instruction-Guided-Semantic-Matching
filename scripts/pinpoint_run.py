#!/usr/bin/env python
"""PinPoint external confirmation (pre-registered in configs/r3_preregistration.md; D19).

--stage stage1 : Stage I over the full 109,600-image index for the pre-specified fashion subset rows:
                 S0 (CLIP 0.3*img + 0.7*text) and Stage I v2 (PDV-F LinCIR, frozen configs/stage1_v2.json).
                 Saves top-K pools and writes artifacts/pinpoint/dense_needed.txt (union of Stage I v2 pools).
--stage stage2 : Stage II components on the IDENTICAL Stage I v2 pools; frozen systems (v2 / simplified v2 /
                 v3) fused with their frozen weights; official evaluate.py metrics + per-row metrics with the
                 official functions; paired bootstrap clustered by query image.
Adaptations (frozen before any PinPoint score, see pre-registration): single instruction -> LinCIR prompt
"a photo of $ that {instruction}"; attribute prompts use the first garment noun of the instruction
(GARMENT_TERMS) or "outfit"; query image kept in the index (official), query-image-removed = diagnostic.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from prism.attributes.intent import SCALARS, parse_intent
from prism.attributes.ontology import FAMILIES, FAMILY_NAMES, modified_families, requested
from prism.attributes.selective import bhattacharyya
from prism.encoders.models import ClipEncoder, EncoderConfig
from prism.evaluation.harness import load_config
from prism.localization.instruction import split_phrases
from prism.reranking.fusion import fuse, normalize
from prism.reranking.intent_scoring import AttrTable, IntentConfig, query_components
from prism.retrieval.textual_inversion import encode_with_pseudo, load_phi, pdv_f, ref_unnormalised
from prism.utils import PROJECT_ROOT, get_logger, save_json
from prism.verification.edit import phrase_evidence

log = get_logger("pinpoint")
PP = PROJECT_ROOT / "data" / "pinpoint"
A = PROJECT_ROOT / "artifacts" / "pinpoint"
RES = PROJECT_ROOT / "outputs" / "results" / "pinpoint"
FASHION = ["Women's Fashion", "Men's Fashion", "Children's Fashion"]
GARMENT_TERMS = ["dress", "gown", "skirt", "shirt", "blouse", "t-shirt", "tshirt", "tee", "top", "sweater", "cardigan", "hoodie", "sweatshirt",
                 "jacket", "coat", "blazer", "vest", "jumpsuit", "romper", "pants", "trousers", "jeans", "shorts", "leggings", "suit",
                 "shoes", "shoe", "sneakers", "boots", "heels", "sandals", "loafers", "bag", "handbag", "purse", "backpack", "hat", "cap",
                 "scarf", "belt", "necklace", "earrings", "bracelet", "ring", "watch", "sunglasses", "swimsuit", "bikini", "outfit"]


def garment_word(instr: str) -> str:
    toks = re.findall(r"[a-z]+(?:-[a-z]+)?", instr.lower())
    for t in toks:
        if t in GARMENT_TERMS:
            return {"tshirt": "t-shirt", "tee": "t-shirt", "shoe": "shoes"}.get(t, t)
    return "outfit"


def subset() -> pd.DataFrame:
    df = pd.read_parquet(PP / "pinpoint-dataset" / "pinpoint_licensed.parquet")
    single = df.query_image_signature2.isna() | df.query_image_signature2.isin(["None", "", "nan"])
    sub = df[df.l1_interest.isin(FASHION) & df.query_category.isin(["Swap", "Negation"]) & single].reset_index(drop=True)
    assert len(sub) == 1731 and sub.query_image_signature.nunique() == 311, (len(sub), sub.query_image_signature.nunique())
    return sub


@torch.no_grad()
def stage1(K: int = 100) -> None:
    cfg = load_config()
    sub = subset()
    sigs = json.loads((A / "index_signatures.json").read_text())
    pos = {s: i for i, s in enumerate(sigs)}
    G = F.normalize(torch.from_numpy(np.load(A / "clip_g.npy").astype(np.float32)).cuda(), dim=-1)
    ok = torch.from_numpy(np.load(A / "ok.npy")).cuda()
    qsig = json.loads((A / "query_signatures.json").read_text())
    qpos = {s: i for i, s in enumerate(qsig)}
    ql = np.load(A / "query_lastin.npy", mmap_mode="r")
    clip = ClipEncoder(EncoderConfig(**cfg["encoders"]), "cuda")
    phi = load_phi("lincir", "cuda")
    spec = json.loads((PROJECT_ROOT / "configs" / "stage1_v2.json").read_text())["stage1"]
    rows = []
    for i, r in sub.iterrows():
        rows.append({"query_id": r.query_id, "qimg": r.query_image_signature, "instruction": r.instruction})
    li = torch.from_numpy(np.stack([ql[qpos[r["qimg"]]] for r in rows]).astype(np.float32)).cuda()
    ref_u = torch.cat([ref_unnormalised(clip.model, li[j : j + 64].half()) for j in range(0, len(rows), 64)]).float()
    img = G[[pos[r["qimg"]] for r in rows]]
    tok = clip.tokenizer
    comps, bases = [], []
    for j in range(0, len(rows), 128):
        p = phi(ref_u[j : j + 128])
        prom = [f"a photo of $ that {r['instruction'].strip().rstrip('.')}" for r in rows[j : j + 128]] + ["a photo of $"] * len(p)
        with torch.autocast("cuda", dtype=torch.float16):
            e = encode_with_pseudo(clip.model, tok(prom).cuda(), p.repeat(2, 1))
        e = F.normalize(e.float(), dim=-1)
        comps.append(e[: len(p)])
        bases.append(e[len(p):])
    comp, base = torch.cat(comps), torch.cat(bases)
    q2 = pdv_f(base, comp, img, spec["a_i"], spec["a_t"], spec["beta"])
    T = clip.encode_text([r["instruction"] for r in rows]).cuda().float()
    out = {}
    for name, q in (("S0", None), ("stage1_v2", q2)):
        S = (0.3 * img @ G.T + 0.7 * T @ G.T) if name == "S0" else q @ G.T
        S = S.masked_fill(~ok[None], -1e4)  # images that failed to download can never be retrieved
        top = S.topk(K, dim=1)
        out[name] = {"pool": top.indices.cpu(), "score": top.values.cpu()}
    torch.save({"rows": rows, "pools": out, "K": K}, A / "stage1_pools.pt")
    need = sorted({sigs[int(k)] for k in out["stage1_v2"]["pool"].flatten()} | {r["qimg"] for r in rows})
    (A / "dense_needed.txt").write_text("\n".join(need))
    log.info(f"stage1 done: {len(rows)} rows, dense needed for {len(need)} images")


def write_results(name: str, rows, lists, sigs) -> dict:
    res = {re.sub(r"^query_", "", r["query_id"]).zfill(5): {"retrieved_items": [sigs[int(k)] for k in lst[:50]]} for r, lst in zip(rows, lists)}
    RES.mkdir(parents=True, exist_ok=True)
    p = RES / f"{name}.json"
    p.write_text(json.dumps(res))
    return res


def per_row_metrics(results: dict, sub: pd.DataFrame) -> pd.DataFrame:
    sys.path.insert(0, str(PP / "pinpoint-dataset"))
    from utils.metrics import calculate_metrics_at_k, calculate_neg_recall_at_k  # official definitions

    out = []
    for _, r in sub.iterrows():
        qid = re.sub(r"^query_", "", r.query_id).zfill(5)
        ret = results[qid]["retrieved_items"]
        rel, neg = list(r.positive_candidates), list(r.negative_candidates)
        m = calculate_metrics_at_k(ret, rel, 10)
        out.append({"query_id": qid, "qimg": r.query_image_signature, "cat": r.query_category, "AP10": m["ap"], "P10": m["precision"],
                    "R10": m["recall"], "any10": float(any(x in set(rel) for x in ret[:10])), "NegR10": calculate_neg_recall_at_k(ret, neg, 10)})
    return pd.DataFrame(out)


def cluster_bootstrap(a: pd.DataFrame, b: pd.DataFrame, col: str, n: int = 2000, seed: int = 0) -> dict:
    """Paired bootstrap of mean(b[col] - a[col]) resampling query-image clusters."""
    d = (b[col].values - a[col].values)
    groups = a.qimg.values
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    rng = np.random.default_rng(seed)
    obs = float(d.mean())
    bs = []
    for _ in range(n):
        gs = rng.choice(ug, len(ug), replace=True)
        ii = np.concatenate([idx[g] for g in gs])
        bs.append(d[ii].mean())
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"diff": obs, "ci95": [float(lo), float(hi)], "p_b_gt_a": float(np.mean(np.array(bs) > 0)), "n_rows": int(len(d)), "n_clusters": int(len(ug))}


@torch.no_grad()
def stage2() -> None:
    cfg = load_config()
    sub = subset()
    st = torch.load(A / "stage1_pools.pt")
    rows = st["rows"]
    sigs = json.loads((A / "index_signatures.json").read_text())
    pos = {s: i for i, s in enumerate(sigs)}
    G = F.normalize(torch.from_numpy(np.load(A / "clip_g.npy").astype(np.float32)), dim=-1)
    D = F.normalize(torch.from_numpy(np.load(A / "dino_cls.npy").astype(np.float32)), dim=-1)
    FG = torch.from_numpy(np.load(A / "fg.npy").astype(np.float32))
    LAB = torch.from_numpy(np.load(A / "lab.npy"))
    dense = np.load(A / "dense.npy", mmap_mode="r")
    dpos = json.loads((A / "dense_index.json").read_text())
    clip = ClipEncoder(EncoderConfig(**cfg["encoders"]), "cuda")
    pool, s1 = st["pools"]["stage1_v2"]["pool"], st["pools"]["stage1_v2"]["score"]
    r2 = json.loads((PROJECT_ROOT / "configs" / "r2_systems_frozen.json").read_text())["systems"]
    v3 = json.loads((PROJECT_ROOT / "configs" / "prism_v3_frozen.json").read_text())
    icfg = IntentConfig(**v3["intent_config"])
    systems = {"stage1_v2": {"s1": 1.0},
               "B1_prism_v2": r2["R7a +edit +attr-edit +DINO +attr-selective"]["weights"],
               "B2_simplified_v2_uniform": r2["R7u +edit +attr-edit +DINO +attr-uniform"]["weights"],
               "B3_v2_without_agreement": r2["R7 +edit +attr-edit +DINO"]["weights"],
               "v3_final": v3["weights"]}
    from prism.attributes.intent import v3_prompts
    from prism.attributes.ontology import prompts as v2_prompts

    tcache: dict = {}

    def text_sets(gw: str):
        if gw not in tcache:
            fake = {"dress": "dress"}  # prompts() takes a category; build directly with the garment word
            v2T, v3T = {}, {}
            for f in FAMILY_NAMES:
                tmpl = FAMILIES[f]["template"]
                p2 = [tmpl.format(value=v, garment=gw) for v in FAMILIES[f]["values"]]
                from prism.attributes.intent import V3_PROMPT_OVERRIDES
                p3 = [V3_PROMPT_OVERRIDES.get((f, v), tmpl.replace("{value}", v)).format(garment=gw) for v in FAMILIES[f]["values"]]
                v2T[f] = clip.encode_text(p2).float().cpu()
                v3T[f] = clip.encode_text(p3).float().cpu()
            sc = {n: clip.encode_text([a.format(garment=gw), b.format(garment=gw)]).float().cpu() for n, (a, b) in SCALARS.items()}
            tcache[gw] = (v2T, v3T, sc)
            del fake
        return tcache[gw]

    comps = {k: [] for k in ("s1", "e_loc", "s_dino", "e_attr", "attr_selective", "attr_uniform")}
    v3c: dict = {}
    for i, r in enumerate(rows):
        ins = r["instruction"]
        ref = pos[r["qimg"]]
        P = pool[i]
        loc = torch.cat([torch.tensor([ref]), P])  # local index: 0 = reference, 1..K = pool
        gw = garment_word(ins)
        v2T, v3T, sc = text_sets(gw)
        Gl = G[loc]
        dist2 = {f: (100 * Gl @ v2T[f].T).softmax(-1) for f in FAMILY_NAMES}
        dist3 = {f: (100 * Gl @ v3T[f].T).softmax(-1) for f in FAMILY_NAMES}
        # --- v2 components (v2 parser, v2 prompts) ---
        parts = []
        for f, d in requested(ins).items():
            pc = dist2[f][1:]
            if d["values"]:
                parts.append(normalize(torch.log(pc[:, d["values"]].sum(-1) + 1e-6)[None])[0])
            if d["direction"]:
                V = pc.shape[1]
                parts.append(normalize((d["direction"] * (pc * torch.arange(V) / (V - 1)).sum(-1))[None])[0])
        comps["e_attr"].append(torch.stack(parts).mean(0) if parts else torch.zeros(len(P)))
        bc2 = torch.stack([bhattacharyya(dist2[f][0][None], dist2[f][1:]) for f in FAMILY_NAMES], -1)
        mods = modified_families(ins)
        keep = torch.tensor([0.0 if f in mods else 1.0 for f in FAMILY_NAMES])
        comps["attr_selective"].append((bc2 * keep).sum(-1) / keep.sum().clamp_min(1e-6))
        comps["attr_uniform"].append(bc2.mean(-1))
        # --- shared components ---
        comps["s1"].append(s1[i])
        comps["s_dino"].append(D[P] @ D[ref])
        ps = list(dict.fromkeys(split_phrases(ins)))[:6] or [ins]
        Tp = clip.encode_text(ps).float()
        dc = torch.from_numpy(np.stack([dense[dpos[sigs[int(k)]]] for k in P]).astype(np.float32)).cuda()
        e = phrase_evidence(dc[None], FG[P].cuda()[None], Tp[None], torch.ones(1, len(ps), dtype=torch.bool, device="cuda"))
        comps["e_loc"].append(e[0].cpu())
        # --- v3 components (v3 parser, v3 prompts, Lab measurements) ---
        tab = AttrTable.__new__(AttrTable)
        tab.dist = dist3
        tab.scalar = {n: (100 * Gl @ sc[n].T).softmax(-1)[:, 0] for n in sc}
        lab = LAB[loc].clone()
        med = torch.nanmedian(LAB, 0).values if i == 0 or "lab_med" not in tcache else tcache["lab_med"]
        tcache["lab_med"] = med
        tab.lab = torch.where(torch.isnan(lab), med.expand_as(lab), lab)
        tab.device = "cpu"
        qc = query_components(tab, torch.arange(1, len(loc)), 0, parse_intent(ins), icfg)
        for k, v in qc.items():
            if v.dim() == 1:
                v3c.setdefault(k, []).append(v)
        if (i + 1) % 200 == 0:
            log.info(f"{i + 1}/{len(rows)}")
    T = {k: torch.stack(v) for k, v in comps.items()}
    T.update({k: torch.stack(v) for k, v in v3c.items()})
    T["id_pen"] = -(torch.stack([G[pool[i]] @ G[pos[r['qimg']]] for i, r in enumerate(rows)]) >= 0.95).float()
    metrics, perrow = {}, {}
    for name, w in systems.items():
        fused = fuse({k: T[k] for k in w}, w)
        order = torch.sort(fused, dim=1, descending=True, stable=True).indices
        lists = torch.gather(pool, 1, order)
        res = write_results(name, rows, lists, sigs)
        perrow[name] = per_row_metrics(res, sub)
        # query image removed (diagnostic)
        qrm = [[k for k in lst.tolist() if k != pos[r["qimg"]]] for lst, r in zip(lists, rows)]
        res_rm = write_results(name + "__query_image_removed", rows, qrm, sigs)
        perrow[name + "__query_image_removed"] = per_row_metrics(res_rm, sub)
    # S0 Stage I (for C1-analog)
    s0 = st["pools"]["S0"]["pool"]
    perrow["S0"] = per_row_metrics(write_results("S0", rows, s0, sigs), sub)
    for name, df in perrow.items():
        metrics[name] = {"mAP@10": df.AP10.mean(), "NegRecall@10": df.NegR10.mean(), "anyR@10": df.any10.mean(),
                         "mAP@10_Negation": df[df.cat == "Negation"].AP10.mean(), "NegRecall@10_Negation": df[df.cat == "Negation"].NegR10.mean()}
        log.info(f"{name:40s} " + " ".join(f"{k}={v:.4f}" for k, v in metrics[name].items()))
    save_json({"metrics": metrics, "garment_words": {r["query_id"]: garment_word(r["instruction"]) for r in rows}}, RES / "pinpoint_metrics.json")
    for name, df in perrow.items():
        df.to_csv(RES / f"perrow_{name}.csv", index=False)
    # official evaluate.py on the subset ground truth
    gt = RES / "subset_ground_truth.parquet"
    sub.to_parquet(gt)
    off = subprocess.run([sys.executable, str(PP / "pinpoint-dataset" / "evaluate.py"), "--results_dir", str(RES), "--ground_truth", str(gt),
                          "--output", str(RES / "official_metrics.csv")], cwd=PP / "pinpoint-dataset", capture_output=True, text=True)
    (RES / "official_evaluate.log").write_text(off.stdout + off.stderr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["stage1", "stage2"], required=True)
    args = ap.parse_args()
    if args.stage == "stage1":
        stage1()
    else:
        stage2()


if __name__ == "__main__":
    main()

"""Online PRISM pipelines (v1 and v2) for single queries — used by the demo and the latency benchmark.

Offline, per gallery (one category): CLIP global (normalised + unnormalised norm), dense ClearCLIP
features (host memory), DINOv2 CLS + patches (patches read from the feature store on demand),
foreground grids, zero-shot attribute distributions, textual-inversion base queries.
Online: text encoding → Stage I → top-K → Stage II verification → fused ranking + evidence.
Uploaded reference images are encoded on the fly with the same preprocessing.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from prism.attributes.ontology import FAMILIES, FAMILY_NAMES, modified_families, requested
from prism.attributes.selective import AttributeSpace
from prism.datasets.fashioniq import FashionIQ, join_captions
from prism.encoders.models import ClipEncoder, DinoEncoder, EncoderConfig
from prism.encoders.preprocess import CLIP_MEAN, CLIP_STD, IMAGENET_MEAN, IMAGENET_STD, PreprocessConfig, foreground_grid, geometric, load_rgb, to_tensor
from prism.evaluation.harness import load_config, open_store
from prism.localization.instruction import split_phrases
from prism.localization.masks import phrase_relevance, soft_mask_from_relevance
from prism.reranking.fusion import normalize
from prism.retrieval.textual_inversion import composed_queries, load_phi, pdv_f, ref_unnormalised
from prism.utils import PROJECT_ROOT
from prism.verification.edit import phrase_evidence
from prism.verification.preserve import grid_distance, match_scores, patch_sim, preservation

V3_FROZEN = PROJECT_ROOT / "configs" / "prism_v3_frozen.json"


def _canon(k: str) -> str:
    """Frozen weight keys carry the hinge tag of the evidence term ('e_A3rel@0.0/0.5'); online the
    components are computed at the frozen hinge, so the tag is dropped."""
    return k.split("@")[0]


@dataclass
class QueryResult:
    stage1: list[int]
    v1: list[int] | None
    v2: list[int] | None
    timings_ms: dict
    v3: list[int] | None = None
    evidence: dict = field(default_factory=dict)


class Models:
    def __init__(self, device: str):
        cfg = load_config()
        enc = EncoderConfig(**cfg["encoders"])
        self.cfg, self.device = cfg, device
        self.clip = ClipEncoder(enc, device)
        self.dino = DinoEncoder(enc, device)
        self.phi = load_phi("lincir", device)
        self.pre = PreprocessConfig(**cfg["preprocess"])


class Gallery:
    """One category's official val gallery, ready for online queries."""

    def __init__(self, models: Models, category: str, split: str = "val"):
        self.m = models
        dev = models.device
        cfg = models.cfg
        self.fiq = FashionIQ(PROJECT_ROOT / cfg["data"]["fashioniq_root"])
        self.category = category
        self.asins = self.fiq.image_split(category, split)
        self.store = open_store(cfg)
        sidx = self.store.index()
        self.rows = np.array([sidx[a] for a in self.asins])
        o = np.argsort(self.rows)

        def take(name):
            arr = self.store.array(name)
            x = np.empty((len(self.rows), *arr.shape[1:]), dtype=arr.dtype)
            x[o] = arr[self.rows[o]]
            return x

        self.clip_g = torch.from_numpy(take("clip_global")).float().to(dev)
        self.dino_g = torch.from_numpy(take("dino_cls")).float().to(dev)
        self.fg = torch.from_numpy(take("fg")).float().to(dev)
        lastin = self.store.array("clip_lastin")
        self.dense = torch.empty(len(self.rows), 256, 768, dtype=torch.float16)  # host memory
        ref_u = []
        for i in range(0, len(self.rows), 32):
            r = self.rows[i : i + 32]
            oo = np.argsort(r)
            x = np.empty((len(r), 257, 1024), dtype=np.float16)
            x[oo] = lastin[r[oo]]
            xt = torch.from_numpy(x).to(dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=dev.startswith("cuda")):
                self.dense[i : i + 32] = models.clip.dense_from_lastin(xt, "clearclip").half().cpu()
            ref_u.append(ref_unnormalised(models.clip.model, xt))
        self.ref_u = torch.cat(ref_u)
        self.space = AttributeSpace(models.clip.encode_text, category, dev)
        dist = self.space.distributions(self.clip_g)
        self.dist_all = torch.cat([dist[f] for f in FAMILY_NAMES], 1)
        self.dist = dist
        self.seg = torch.cat([torch.full((dist[f].shape[1],), j, device=dev) for j, f in enumerate(FAMILY_NAMES)])
        self.base = torch.cat([composed_queries(models.clip, models.phi, self.ref_u[i : i + 256], [("x", "y")] * len(self.ref_u[i : i + 256]))[1] for i in range(0, len(self.ref_u), 256)])
        self.dist_grid = grid_distance(dev)
        self.v1_cfg = json.loads((PROJECT_ROOT / "configs" / "prism_frozen.json").read_text())
        self.s1_v2 = json.loads((PROJECT_ROOT / "configs" / "stage1_v2.json").read_text())["stage1"]
        self.w2 = json.loads((PROJECT_ROOT / "configs" / "prism_v2_frozen.json").read_text())["stage2_weights"]
        # PRISM v3 (frozen config + per-image attribute tables with affirmative prompts and CIELAB measurements)
        self.v3 = json.loads(V3_FROZEN.read_text()) if V3_FROZEN.exists() else None
        if self.v3:
            from prism.attributes.intent import SCALARS, v3_prompts
            from prism.attributes.ontology import GARMENT_WORD
            from prism.reranking.intent_scoring import AttrTable, IntentConfig

            # v3 scoring is ~1 ms of tiny tensor ops: run it on CPU (as the offline evaluation does) to avoid
            # GPU kernel-launch latency on a shared GPU
            self.v3tab = AttrTable(split, category, "cpu")
            assert list(self.v3tab.asins) == list(self.asins), "v3 table order != gallery order"
            self.v3cfg = IntentConfig(**self.v3["intent_config"])
            self.v3T = {f: models.clip.encode_text(v3_prompts(f, category)).cpu().float() for f in FAMILY_NAMES}
            gw = GARMENT_WORD[category]
            self.v3S = {n: models.clip.encode_text([a.format(garment=gw), b.format(garment=gw)]).cpu().float() for n, (a, b) in SCALARS.items()}

    def path(self, i: int):
        return self.fiq.image_path(self.asins[i])

    def dino_patches(self, idx) -> torch.Tensor:
        r = self.rows[np.asarray(idx)]
        o = np.argsort(r)
        x = np.empty((len(r), 256, 768), dtype=np.float16)
        x[o] = self.store.array("dino_patch")[r[o]]
        return torch.from_numpy(x).to(self.m.device)

    # ------------------------------------------------------------------ reference encoding
    @torch.no_grad()
    def encode_upload(self, pil) -> dict:
        m = self.m
        im = geometric(pil.convert("RGB"), m.pre)
        xc = to_tensor(im, CLIP_MEAN, CLIP_STD)[None].to(m.device)
        xd = to_tensor(im, IMAGENET_MEAN, IMAGENET_STD)[None].to(m.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=m.device.startswith("cuda")):
            g, lastin = m.clip.encode_image(xc, return_lastin=True)
            dense = m.clip.dense_from_lastin(lastin, "clearclip").half()
            c, p = m.dino.encode_image(xd)
        ref_u = ref_unnormalised(m.clip.model, lastin)
        base = composed_queries(m.clip, m.phi, ref_u, [("x", "y")])[1]
        fg = torch.from_numpy(foreground_grid(im, m.pre)).to(m.device)
        dist = self.space.distributions(g.float())
        out = {"g": g.float()[0], "dense": dense[0], "dino_g": c.float()[0], "dino_p": p.half()[0], "fg": fg, "ref_u": ref_u, "base": base,
               "dist_all": torch.cat([dist[f] for f in FAMILY_NAMES], 1)[0], "gallery_index": None}
        if self.v3:
            from prism.attributes.measure import lab_stats_image

            gf = g.float().cpu()
            out["v3_dist"] = {f: (100 * gf @ self.v3T[f].T).softmax(-1)[0] for f in FAMILY_NAMES}
            out["v3_scalar"] = {n: (100 * gf @ T.T).softmax(-1)[0, 0] for n, T in self.v3S.items()}
            lab = torch.from_numpy(lab_stats_image(pil, m.pre))
            med = torch.nanmedian(self.v3tab.lab, 0).values
            out["v3_lab"] = torch.where(torch.isnan(lab), med, lab)
        return out

    def gallery_ref(self, i: int) -> dict:
        return {"g": self.clip_g[i], "dense": self.dense[i].to(self.m.device), "dino_g": self.dino_g[i], "dino_p": self.dino_patches([i])[0],
                "fg": self.fg[i], "ref_u": self.ref_u[i][None], "base": self.base[i][None], "dist_all": self.dist_all[i], "gallery_index": i}

    # ------------------------------------------------------------------ query
    @torch.no_grad()
    def query(self, ref: dict, captions: tuple[str, str], K: int = 100, run_v1: bool = True, run_v2: bool = True, run_v3: bool = True) -> QueryResult:
        m, dev = self.m, self.m.device
        T: dict[str, float] = {}

        def tick(name, t0):
            if dev.startswith("cuda"):
                torch.cuda.synchronize()
            T[name] = (time.perf_counter() - t0) * 1000
            return time.perf_counter()

        t0 = time.perf_counter()
        ins = join_captions(captions)
        ps = list(dict.fromkeys(split_phrases(ins)))[:6]
        E = m.clip.encode_text([ins] + ps)
        t_ins, Tp = E[0], E[1:][None]
        comp, base = composed_queries(m.clip, m.phi, ref["ref_u"], [tuple(captions)], base=ref["base"])
        t0 = tick("text_ms", t0)
        q2 = pdv_f(base, comp, ref["g"][None], self.s1_v2["a_i"], self.s1_v2["a_t"], self.s1_v2["beta"])[0]
        s_v2 = q2 @ self.clip_g.T
        s_v1 = 0.3 * (ref["g"] @ self.clip_g.T) + 0.7 * (t_ins @ self.clip_g.T)
        t0 = tick("stage1_ms", t0)
        ev: dict = {"instruction": ins, "phrases": ps, "modified_families": sorted(modified_families(ins)),
                    "requested": {f: [FAMILIES[f]["values"][v] for v in d["values"]] + ([{1: "longer", -1: "shorter"}[d["direction"]]] if d["direction"] else []) for f, d in requested(ins).items()}}
        res = QueryResult(stage1=s_v2.topk(K).indices.tolist(), v1=None, v2=None, timings_ms=T, evidence=ev)
        ok = torch.ones(1, Tp.shape[1], dtype=torch.bool, device=dev)
        fgr = ref["fg"][None]
        if run_v1:
            s1, pool = s_v1.topk(K)
            fgc = self.fg[pool][None]
            Dc = self.dense[pool.cpu()].to(dev)[None]
            e = phrase_evidence(Dc, fgc, Tp, ok)
            zr = phrase_relevance(ref["dense"][None], fgr, Tp[0])
            zc = phrase_relevance(Dc, fgc, Tp[0])
            mk = self.v1_cfg["prism"]["mask"]
            mr = soft_mask_from_relevance(zr, fgr, mk["gamma"], mk["tau"])
            mc = soft_mask_from_relevance(zc, fgc, mk["gamma"], mk["tau"])
            S = patch_sim(ref["dino_p"][None], self.dino_patches(pool.cpu().numpy())[None])
            a, b = match_scores(S, fgr, fgc, "mnn", self.dist_grid)
            pres, _ = preservation(a, b, fgr, fgc, mr, mc, True, 0.3)
            lam = self.v1_cfg["prism"]
            f = normalize(s1[None]) + lam["lam_e"] * normalize(e) + lam["lam_p"] * normalize(pres)
            order = f[0].argsort(descending=True)
            res.v1 = pool[order].tolist()
            ev["v1_change_mask"] = mr[0].view(16, 16).cpu().numpy()
            ev["v1_scores"] = {"s1": s1[order].tolist(), "edit_local": e[0][order].tolist(), "preserve_masked": pres[0][order].tolist()}
            t0 = tick("stage2_v1_ms", t0)
        if run_v2:
            s1, pool = s_v2.topk(K)
            Dc = self.dense[pool.cpu()].to(dev)[None]
            e = phrase_evidence(Dc, self.fg[pool][None], Tp, ok)
            mods = modified_families(ins)
            keep = torch.tensor([0.0 if f in mods else 1.0 for f in FAMILY_NAMES], device=dev)
            prod = (ref["dist_all"][None] * self.dist_all[pool]).clamp_min(0).sqrt()
            bc = torch.zeros(K, len(FAMILY_NAMES), device=dev).index_add_(1, self.seg, prod)
            ap = (bc * keep).sum(-1) / keep.sum().clamp_min(1e-6)
            parts = []
            for fam, d in requested(ins).items():
                pc = self.dist[fam][pool]
                if d["values"]:
                    parts.append(normalize(torch.log(pc[:, d["values"]].sum(-1) + 1e-6)[None])[0])
                if d["direction"]:
                    ordv = torch.arange(pc.shape[1], device=dev, dtype=torch.float32) / (pc.shape[1] - 1)
                    parts.append(normalize((d["direction"] * (pc * ordv).sum(-1))[None])[0])
            ea = torch.stack(parts).mean(0) if parts else torch.zeros(K, device=dev)
            sd = ref["dino_g"] @ self.dino_g[pool].T
            w = self.w2
            comps = {"s1": s1, "edit_local": e[0], "edit_attribute": ea, "dino_global": sd, "attr_preserve": ap}
            f = (normalize(s1[None]) + w["e_loc"] * normalize(e) + w["e_attr"] * normalize(ea[None]) + w["s_dino"] * normalize(sd[None]) + w["attr_selective"] * normalize(ap[None]))[0]
            order = f.argsort(descending=True)
            res.v2 = pool[order].tolist()
            ev["v2_scores"] = {k: v[order].tolist() for k, v in comps.items()}
            ev["v2_family_agreement_top"] = {FAMILY_NAMES[j]: bc[order[:10], j].tolist() for j in range(len(FAMILY_NAMES))}
            t0 = tick("stage2_v2_ms", t0)
        if run_v3 and self.v3:
            from prism.attributes.intent import parse_intent
            from prism.reranking.intent_scoring import AttrTable, query_components

            s1, pool = s_v2.topk(K)
            if not run_v2:
                Dc = self.dense[pool.cpu()].to(dev)[None]
                e = phrase_evidence(Dc, self.fg[pool][None], Tp, ok)
                sd = ref["dino_g"] @ self.dino_g[pool].T
            it = parse_intent(ins)
            tab = self.v3tab
            pc = pool.cpu()
            if ref["gallery_index"] is not None:
                P, ri = pc, int(ref["gallery_index"])
            else:  # uploaded reference: local table with the reference at position 0
                tab = AttrTable.__new__(AttrTable)
                tab.device = "cpu"
                tab.dist = {f: torch.cat([ref["v3_dist"][f][None], self.v3tab.dist[f][pc]]) for f in FAMILY_NAMES}
                tab.scalar = {n: torch.cat([ref["v3_scalar"][n][None], self.v3tab.scalar[n][pc]]) for n in self.v3tab.scalar}
                tab.lab = torch.cat([ref["v3_lab"][None], self.v3tab.lab[pc]])
                P, ri = torch.arange(1, K + 1), 0
            qc = query_components(tab, P, ri, it, self.v3cfg)
            comps3 = {"s1": s1.cpu(), "e_loc": e[0].cpu(), "s_dino": sd.cpu(), **{k: v for k, v in qc.items() if v.dim() == 1}}
            w3 = {_canon(k): v for k, v in self.v3["weights"].items()}
            f3 = sum(v * normalize(comps3[k][None].float())[0] for k, v in w3.items() if v)
            order3 = f3.argsort(descending=True)
            res.v3 = pc[order3].tolist()
            ev["v3_intent"] = {"required": [a.key() for a in it.required], "prohibited": [a.key() for a in it.prohibited],
                               "comparative": [a.key() for a in it.comparatives], "explicitly_preserved": sorted(it.preserved),
                               "unspecified_families": [f for f in FAMILY_NAMES if f not in it.mentioned and f not in it.preserved],
                               "conflicts": it.conflicts}
            ev["v3_scores"] = {k: comps3[k][order3].tolist() for k in w3}
            ev["v3_sat"] = qc["sat"][order3].tolist()
            t0 = tick("stage2_v3_ms", t0)
        return res

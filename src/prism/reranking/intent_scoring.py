"""Round III intent-aware verification from cached per-image attribute tables.

Per query (reference r, pool candidates c, parsed `Intent`) the module returns [Q,K] components:

  e_req      mean over REQUIRED value atoms of z(log p_c(V))             (v2's e_attr, positives only)
  e_proh     mean over PROHIBITED value atoms of z(log(1 - p_c(V)))      (avoidance of what was excluded)
  e_cmp_abs  mean over COMPARATIVE atoms of z(d * m_c)                   (absolute: "is dark")
  e_cmp_rel  mean over COMPARATIVE atoms of sigmoid((Δ - δ) / τ),  Δ = d * (m_c - m_r) / sd_pool(m)
             (reference-relative with a margin: the reference and unchanged near-duplicates have Δ ≈ 0
             and score sigmoid(-δ/τ); candidates beyond the margin saturate.) NOTE: the linear relative
             score d*(m_c - m_r) is rank-equivalent to e_cmp_abs after per-query z-normalisation; only the
             hinge (δ > 0, finite τ) makes it a different function — verified in tests.
  sat        mean satisfaction probability over all atoms: p_c(V) | 1 - p_c(V) | sigmoid((Δ - δ)/τ)
  p_uni      v2-style uniform attribute agreement: mean Bhattacharyya over ALL families
  p_unspec   mean agreement over families the instruction does not mention (v2 "selective", v3 parser)
  p_conf     agreement over unmentioned families weighted by the reference's confidence
             (1 - normalised entropy of p_r): uncertain reference attributes constrain less
  p_explicit agreement over explicitly preserved families only (0 where none)
  *_gated    preservation multiplied by `sat` (edit-conditioned preservation) — only meaningful when
             the query has atoms; otherwise identical to the ungated term.
m (measurements): ordinal families (sleeve, length) = expected value index; scalar pseudo-attributes =
CLIP prompt-pair probability, or measured CIELAB (lightness = L* mean, colorfulness = chroma mean) when
`lab=True`; value comparatives ("more striped") = p_c(value).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from prism.attributes.intent import Intent, parse_intent
from prism.attributes.ontology import FAMILY_NAMES
from prism.attributes.selective import bhattacharyya
from prism.reranking.fusion import normalize
from prism.utils import PROJECT_ROOT

TABLES = PROJECT_ROOT / "artifacts" / "attributes" / "r3_tables"


@dataclass
class IntentConfig:
    delta: float = 0.5  # margin in pool-sd units
    tau: float = 0.5  # hinge temperature in pool-sd units
    lab_lightness: bool = False
    lab_colorfulness: bool = False


class AttrTable:
    def __init__(self, split: str, cat: str, device: str = "cpu"):
        d = torch.load(TABLES / f"{split}_{cat}.pt")
        self.asins = d["asins"]
        self.dist = {f: d["dist"][f].float().to(device) for f in FAMILY_NAMES}
        self.scalar = {k: v.float().to(device) for k, v in d["scalar"].items()}
        lab = d["lab"].float()
        # images with too few foreground pixels: fill with the gallery median
        med = torch.nanmedian(lab, 0).values
        lab = torch.where(torch.isnan(lab), med.expand_as(lab), lab)
        self.lab = lab.to(device)
        self.device = device

    def measure(self, atom, idx: torch.Tensor, cfg: IntentConfig) -> torch.Tensor:
        if atom.kind == "ordinal":
            p = self.dist[atom.family][idx]
            V = p.shape[-1]
            return (p * torch.arange(V, device=p.device, dtype=torch.float32) / (V - 1)).sum(-1)
        if atom.kind == "scalar":
            if atom.family == "lightness" and cfg.lab_lightness:
                return self.lab[idx, 0]
            if atom.family == "colorfulness" and cfg.lab_colorfulness:
                return self.lab[idx, 2]
            return self.scalar[atom.family][idx]
        return self.dist[atom.family][idx][..., list(atom.values)].sum(-1)  # value comparative

    def confidence(self, idx: torch.Tensor) -> torch.Tensor:
        """[..., F] 1 - normalised entropy of each family distribution."""
        out = []
        for f in FAMILY_NAMES:
            p = self.dist[f][idx].clamp_min(1e-8)
            H = -(p * p.log()).sum(-1) / torch.log(torch.tensor(float(p.shape[-1])))
            out.append(1 - H)
        return torch.stack(out, -1)


def _z(x: torch.Tensor) -> torch.Tensor:
    if x.numel() < 2:  # a single candidate carries no within-pool contrast
        return torch.zeros_like(x, dtype=torch.float32)
    return normalize(x[None].float())[0]


def query_components(table: AttrTable, pool: torch.Tensor, ref: int, it: Intent, cfg: IntentConfig) -> dict[str, torch.Tensor]:
    K = pool.shape[0]
    dev = table.device
    zeros = torch.zeros(K, device=dev)
    req, proh, cabs, crel, sat = [], [], [], [], []
    ordabs, cabs_z, crel_z = [], [], []
    for a in it.atoms:
        if a.kind == "value" and not a.comparative:
            p = table.dist[a.family][pool][:, list(a.values)].sum(-1).clamp(1e-6, 1 - 1e-6)
            if a.polarity > 0:
                req.append(_z(torch.log(p)))
                sat.append(p)
            else:
                proh.append(_z(torch.log(1 - p)))
                sat.append(1 - p)
        else:
            d = a.direction
            mc = table.measure(a, pool, cfg)
            mr = table.measure(a, torch.tensor([ref], device=dev), cfg)[0]
            sd = (mc.std() if mc.numel() > 1 else torch.zeros((), device=mc.device)) + 1e-6
            delta = d * (mc - mr) / sd
            za = _z(d * mc)
            cabs.append(za)
            s = torch.sigmoid((delta - cfg.delta) / cfg.tau)
            crel.append(s)
            sat.append(s)
            cabs_z.append(za)
            crel_z.append(_z(s))
            if a.kind == "ordinal":
                ordabs.append(za)

    def mean(lst):
        return torch.stack(lst).mean(0) if lst else zeros

    out = {
        "e_req": mean(req),
        "e_proh": mean(proh),
        "e_cmp_abs": mean(cabs),
        "e_cmp_rel": mean(crel),
        "sat": mean(sat),
        # nested evidence variants for the ablation matrix (each atom z-scored, then averaged, as in v2)
        "e_A1": mean(req + ordabs),  # v2-style evidence, v3 parser (required values + sleeve/length direction)
        "e_A2": mean(req + proh + ordabs),  # + prohibited values
        "e_A3abs": mean(req + proh + cabs_z),  # + every comparative, absolute
        "e_A3rel": mean(req + proh + crel_z),  # + every comparative, reference-relative margin
    }
    # preservation
    bc = torch.stack([bhattacharyya(table.dist[f][ref][None], table.dist[f][pool]) for f in FAMILY_NAMES], -1)  # [K,F]
    unspec = torch.tensor([0.0 if f in it.mentioned else 1.0 for f in FAMILY_NAMES], device=dev)
    expl = torch.tensor([1.0 if f in it.preserved else 0.0 for f in FAMILY_NAMES], device=dev)
    conf = table.confidence(torch.tensor([ref], device=dev))[0] * unspec

    def wmean(w):
        return (bc * w).sum(-1) / w.sum().clamp_min(1e-6) if w.sum() > 0 else zeros

    out["p_uni"] = bc.mean(-1)
    out["p_unspec"] = wmean(unspec)
    out["p_conf"] = wmean(conf)
    out["p_explicit"] = wmean(expl)
    out["bc"] = bc  # [K,F] per-family agreement (for controls)
    out["unspec_mask"] = unspec.expand(K, -1)  # [K,F] (constant over K; stacked to [Q,K,F])
    has = bool(sat)
    for k in ("p_uni", "p_unspec", "p_conf"):
        out[f"{k}_gated"] = out[k] * out["sat"] if has else out[k]
    return out


def intent_components(table: AttrTable, pool: torch.Tensor, ref_idx: torch.Tensor, instructions: list[str], cfg: IntentConfig,
                      intents: list[Intent] | None = None) -> dict[str, torch.Tensor]:
    """Stack `query_components` over queries -> dict of [Q,K]."""
    intents = intents or [parse_intent(t) for t in instructions]
    pool = pool.to(table.device)
    rows = [query_components(table, pool[i], int(ref_idx[i]), intents[i], cfg) for i in range(pool.shape[0])]
    return {k: torch.stack([r[k] for r in rows]) for k in rows[0]}

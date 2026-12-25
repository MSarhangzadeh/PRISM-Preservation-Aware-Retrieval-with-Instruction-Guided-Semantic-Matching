"""Attribute components for a ComponentCache (Round II, Gate 4).

Adds to `cache.extra`:
  attr_bc      [Q,K,F] fp16  Bhattacharyya agreement of zero-shot CLIP value distributions, per family
  attr_mod     [Q,F]   bool  families the instruction modifies (lexicon parse, machine labels)
  e_attr       [Q,K]         value/direction-specific attribute edit evidence (0 where nothing parsed)
  e_attr_has   [Q]     bool  whether any explicit value or ordinal direction was parsed
  s_img_nocolor[Q,K]         CLIP image similarity with an image-derived colour subspace projected out
                             (only meaningful as a control; see attr_mechanism_test)
Families: prism.attributes.ontology.FAMILY_NAMES (order defines the F axis).
"""
from __future__ import annotations

import torch

from prism.attributes.ontology import FAMILY_NAMES, modified_families, requested
from prism.attributes.selective import AttributeSpace, bhattacharyya, project_out
from prism.reranking.fusion import normalize


@torch.no_grad()
def attribute_components(bank, cc, space: AttributeSpace, color_U: torch.Tensor | None = None) -> dict:
    G = bank.clip_g
    dist = space.distributions(G)
    ref, pool = bank.ref_idx, cc.pool.to(G.device)
    Q, K = pool.shape
    fi = {f: i for i, f in enumerate(FAMILY_NAMES)}
    bc = torch.stack([bhattacharyya(dist[f][ref][:, None, :], dist[f][pool]) for f in FAMILY_NAMES], -1)
    mod = torch.zeros(Q, len(FAMILY_NAMES), dtype=torch.bool, device=G.device)
    e = torch.zeros(Q, K, device=G.device)
    has = torch.zeros(Q, dtype=torch.bool, device=G.device)
    for i, t in enumerate(cc.instructions):
        for f in modified_families(t):
            mod[i, fi[f]] = True
        parts = []
        for f, d in requested(t).items():
            pc = dist[f][pool[i]]  # [K,V]
            if d["values"]:
                parts.append(normalize(torch.log(pc[:, d["values"]].sum(-1) + 1e-6)[None])[0])
            if d["direction"]:
                V = pc.shape[1]
                ordv = torch.arange(V, device=G.device, dtype=torch.float32) / (V - 1)
                parts.append(normalize((d["direction"] * (pc * ordv).sum(-1))[None])[0])
        if parts:
            e[i] = torch.stack(parts).mean(0)
            has[i] = True
    out = {"attr_bc": bc.half(), "attr_mod": mod, "e_attr": e, "e_attr_has": has}
    if color_U is not None:
        Pg = project_out(G, color_U)
        out["s_img_nocolor"] = torch.einsum("qd,qkd->qk", Pg[ref], Pg[pool])
    return out


def attr_preservation(cc, weights: torch.Tensor) -> torch.Tensor:
    """Weighted mean family agreement [Q,K] given per-query family weights [Q,F] (rows may be 0)."""
    bc = cc.extra["attr_bc"].float()
    w = weights.float()[:, None, :]
    return (bc * w).sum(-1) / w.sum(-1).clamp_min(1e-6)

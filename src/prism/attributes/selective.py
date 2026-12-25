"""Attribute-selective preservation in frozen-CLIP space (Round II mechanism under test).

Idea (cf. ARTEMIS's implicit similarity, ADDE-M's attribute subspaces; here training-free and
with NAMED, text-defined subspaces): an instruction modifies particular attribute families. The
reference–candidate similarity used as preservation evidence should ignore exactly those families
and keep everything else.

Two instantiations, both on L2-normalised CLIP image embeddings:
  * projection : sim_q(r, c) = cos(P_q r, P_q c), P_q = I − U U^T where U is an orthonormal basis of
                 the union of the modified families' subspaces. A family subspace is spanned by the
                 CENTRED text embeddings of its value prompts (rank ≤ #values − 1), optionally
                 replaced by an image-derived subspace (see `image_subspace`).
  * distribution: sim_q(r, c) = mean over UNMODIFIED families of the Bhattacharyya coefficient
                 between zero-shot CLIP value distributions p_a(r), p_a(c).
Controls supported: random subspace of equal rank, shuffled family assignment, colour-only
suppression, query-independent suppression (see scripts).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from prism.attributes.ontology import FAMILY_NAMES, prompts


class AttributeSpace:
    def __init__(self, text_encode, category: str, device: str = "cuda", rank_frac: float = 1.0):
        """text_encode: callable list[str] -> [N, D] normalised text embeddings."""
        self.category = category
        self.device = device
        self.T: dict[str, torch.Tensor] = {}
        self.U: dict[str, torch.Tensor] = {}
        for f in FAMILY_NAMES:
            E = text_encode(prompts(f, category)).to(device).float()
            self.T[f] = E
            Ec = E - E.mean(0, keepdim=True)
            u, s, _ = torch.linalg.svd(Ec.T, full_matrices=False)  # [D, V]
            r = max(1, int(round(rank_frac * (E.shape[0] - 1))))
            self.U[f] = u[:, :r]

    # ------------------------------------------------------------------ subspaces
    def basis(self, families) -> torch.Tensor | None:
        fams = [f for f in FAMILY_NAMES if f in families]
        if not fams:
            return None
        M = torch.cat([self.U[f] for f in fams], 1)
        q, _ = torch.linalg.qr(M)
        return q  # orthonormal basis of the union

    def set_family_basis(self, family: str, U: torch.Tensor) -> None:
        self.U[family] = U.to(self.device).float()

    def principal_cosines(self, a: str, b: str) -> torch.Tensor:
        return torch.linalg.svdvals(self.U[a].T @ self.U[b])

    # ------------------------------------------------------------------ distributions
    def distributions(self, X: torch.Tensor, temp: float = 100.0) -> dict[str, torch.Tensor]:
        """Zero-shot value distributions per family for image embeddings X [N, D]."""
        return {f: (temp * X.float() @ self.T[f].T).softmax(-1) for f in FAMILY_NAMES}


def project_out(X: torch.Tensor, U: torch.Tensor | None) -> torch.Tensor:
    """Remove the span of U from X ([..., D]) and renormalise."""
    if U is None:
        return F.normalize(X.float(), dim=-1)
    Xf = X.float()
    return F.normalize(Xf - (Xf @ U) @ U.T, dim=-1)


def random_basis(D: int, r: int, gen: torch.Generator, device) -> torch.Tensor:
    q, _ = torch.linalg.qr(torch.randn(D, r, generator=gen).to(device))
    return q


def bhattacharyya(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return (p.clamp_min(0) * q.clamp_min(0)).sqrt().sum(-1)


def image_subspace(deltas: torch.Tensor, r: int) -> torch.Tensor:
    """Orthonormal basis of the top-r principal directions of embedding differences [N, D]
    produced by a controlled transformation (e.g. hue rotation) — an image-derived subspace."""
    u, s, _ = torch.linalg.svd((deltas - deltas.mean(0, keepdim=True)).T.float(), full_matrices=False)
    return u[:, :r]

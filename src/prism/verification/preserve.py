"""Module C — fine-grained preservation verification with DINOv2 patch correspondence.

Given reference patches R [P,D] and candidate patches C [K,P,D] (L2-normalised), foreground
weights and a reference-frame change mask m_r, the directional preservation score is

    pres(R -> C) = sum_p w_p * match_p / sum_p w_p,   w_p = fg_r(p) * (1 - m_r(p))

and the symmetric score averages R->C and C->R (the latter weighted by the candidate's own
foreground and change mask), which penalises candidates that add unexplained content and blocks
many-to-one inflation from a single well-matching candidate patch.

Correspondence strategies for match_p:
  * aligned   : S[p, p] (identical grid position; brittle to shifts — included as a control)
  * nn        : max_q S[p, q] over candidate foreground (unrestricted many-to-one)
  * local     : max_q S[p, q] over candidate foreground with grid distance <= radius
  * mnn       : S[p, q*] if p and q* are mutual nearest neighbours (within radius), else 0
                -> a patch that only matches many-to-one earns nothing
Background patches (fg < fg_min) never participate on either side.

Degenerate-mask guard: if the kept weight sum(w)/sum(fg_r) < keep_min, the masked score is
replaced by the unmasked score (and the event is counted), because a mask that removes almost
the whole garment leaves too little evidence and would otherwise inflate preservation.
"""
from __future__ import annotations

import torch

GRID = 16


def grid_distance(device: str | torch.device) -> torch.Tensor:
    ys, xs = torch.meshgrid(torch.arange(GRID), torch.arange(GRID), indexing="ij")
    pos = torch.stack([ys.flatten(), xs.flatten()], 1).float()
    return torch.cdist(pos, pos).to(device)  # [P, P]


def patch_sim(R: torch.Tensor, C: torch.Tensor) -> torch.Tensor:
    """R [B,P,D], C [B,K,P,D] -> S [B,K,P(ref),P(cand)] in fp16 matmul, returned float32."""
    return torch.einsum("bpd,bkqd->bkpq", R.half(), C.half()).float()


def match_scores(
    S: torch.Tensor,
    fg_r: torch.Tensor,
    fg_c: torch.Tensor,
    strategy: str,
    dist: torch.Tensor,
    radius: float = 3.0,
    fg_min: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-patch match quality in both directions.

    S [B,K,P,Q]; fg_r [B,P]; fg_c [B,K,Q]. Returns (ref->cand [B,K,P], cand->ref [B,K,Q]).
    """
    NEG = -4.0
    valid_c = (fg_c >= fg_min).unsqueeze(-2)  # [B,K,1,Q]
    valid_r = (fg_r >= fg_min)[:, None, :, None]  # [B,1,P,1]
    if strategy == "aligned":
        d = torch.diagonal(S, dim1=-2, dim2=-1)
        both = (fg_r[:, None, :] >= fg_min) & (fg_c >= fg_min)
        d = torch.where(both, d, torch.zeros_like(d))
        return d, d
    allowed = valid_c & valid_r
    if strategy in ("local", "mnn"):
        allowed = allowed & (dist <= radius)
    Sm = S.masked_fill(~allowed, NEG)
    r2c, r2c_idx = Sm.max(-1)  # [B,K,P]
    c2r, c2r_idx = Sm.max(-2)  # [B,K,Q]
    r2c = r2c.clamp_min(0)
    c2r = c2r.clamp_min(0)
    if strategy in ("nn", "local"):
        return r2c, c2r
    if strategy == "mnn":
        P = S.shape[-2]
        ar = torch.arange(P, device=S.device)
        back = torch.gather(c2r_idx, -1, r2c_idx)  # for each ref patch p: argmax_p' S[p', q*(p)]
        mutual_r = back == ar
        back_c = torch.gather(r2c_idx, -1, c2r_idx)
        mutual_c = back_c == torch.arange(S.shape[-1], device=S.device)
        return r2c * mutual_r, c2r * mutual_c
    raise ValueError(strategy)


def preservation(
    m_r2c: torch.Tensor,
    m_c2r: torch.Tensor,
    fg_r: torch.Tensor,
    fg_c: torch.Tensor,
    mask_r: torch.Tensor | None,
    mask_c: torch.Tensor | None,
    symmetric: bool = True,
    keep_min: float = 0.3,
    fg_min: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Weighted preservation score [B,K] and a boolean [B,K] 'degenerate mask' indicator."""
    wr = (fg_r * (fg_r >= fg_min))[:, None, :].expand_as(m_r2c)
    wc = fg_c * (fg_c >= fg_min)
    wr_m = wr * (1 - mask_r[:, None, :]) if mask_r is not None else wr
    wc_m = wc * (1 - mask_c) if mask_c is not None else wc
    keep_r = wr_m.sum(-1) / wr.sum(-1).clamp_min(1e-6)
    keep_c = wc_m.sum(-1) / wc.sum(-1).clamp_min(1e-6)
    degenerate = (keep_r < keep_min) | ((keep_c < keep_min) if symmetric else torch.zeros_like(keep_r, dtype=torch.bool))
    # degenerate masks fall back to unmasked weights
    wr_use = torch.where(degenerate[..., None], wr, wr_m)
    wc_use = torch.where(degenerate[..., None], wc, wc_m)
    s_r = (wr_use * m_r2c).sum(-1) / wr_use.sum(-1).clamp_min(1e-6)
    if not symmetric:
        return s_r, degenerate
    s_c = (wc_use * m_c2r).sum(-1) / wc_use.sum(-1).clamp_min(1e-6)
    return 0.5 * (s_r + s_c), degenerate

"""Module B — edit-satisfaction verification with frozen CLIP.

Variants (all [B,K], higher = better fulfilment):
  * global      : cos(t, c)                      — same signal as the text half of Stage I (redundancy test)
  * directional : cos(c - r, t)                  — does the image change point along the instruction?
  * local_abs   : mean_j topk-mean_{p in fg_c} <D_c[p], t_j>   (phrase evidence in the candidate)
  * local_rel   : local_abs(c) - local_abs(r)     (evidence gained relative to the reference: a
                  candidate does not satisfy "add a patterned collar" just because the reference
                  already had a pattern somewhere)
  * local_masked: phrase evidence measured only inside the candidate's own phrase region (top-k
                  over that phrase's relevance map) so a pattern elsewhere does not count for
                  "patterned collar" — the phrase localises, then the phrase is verified there.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def edit_global(t: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """t [B,D], c [B,K,D]."""
    return torch.einsum("bd,bkd->bk", t, c)


def edit_directional(t: torch.Tensor, r: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    d = F.normalize(c - r[:, None, :], dim=-1)
    return torch.einsum("bd,bkd->bk", t, d)


def phrase_evidence(dense: torch.Tensor, fg: torch.Tensor, Tp: torch.Tensor, Tmask: torch.Tensor, topk: int = 8, fg_min: float = 0.25) -> torch.Tensor:
    """Top-k mean phrase similarity over foreground patches, averaged over valid phrases.

    dense [B,K,P,D] (or [B,P,D] -> K=1), fg [B,K,P], Tp [B,J,D], Tmask [B,J] bool. Returns [B,K].
    """
    squeeze = dense.dim() == 3
    if squeeze:
        dense, fg = dense[:, None], fg[:, None]
    a = torch.einsum("bkpd,bjd->bkjp", dense.half(), Tp.half()).float()
    a = a.masked_fill((fg < fg_min)[:, :, None, :], -1.0)
    e = a.topk(topk, dim=-1).values.mean(-1)  # [B,K,J]
    w = Tmask[:, None, :].float()
    out = (e * w).sum(-1) / w.sum(-1).clamp_min(1)
    return out[:, 0] if squeeze else out

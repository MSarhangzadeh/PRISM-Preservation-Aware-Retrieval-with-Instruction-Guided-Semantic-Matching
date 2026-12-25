"""Module A — instruction-guided change localisation on the shared 16x16 patch grid.

Mechanisms (all produce a soft mask m in [0,1]^P, 1 = "expected to change"):
  * clip    : phrase relevance from training-free dense CLIP features (ClearCLIP/MaskCLIP style).
              For each phrase j: a_jp = <D_p, t_j>; standardise over the foreground (weighted by fg);
              m_jp = sigmoid(gamma * (z_jp - tau)) * fg_p; the mask is max_j m_jp over phrases
              (optionally only lexicon-localisable phrases).
  * prior   : rule-based garment-part priors from edit-type keywords (sleeve -> lateral bands,
              neckline -> top-centre, length -> bottom rows, strap -> top band, graphic -> chest),
              placed relative to the foreground bounding box. Instruction-conditioned but not visual.
  * random  : spatially smooth random blobs with coverage matched to a given mask (control).
  * none    : all zeros (no exclusion).

Confidence: we report (i) coverage = sum(m)/sum(fg) and (ii) peakedness = mean z of the top-10%
foreground patches for the best phrase. A mask is considered unreliable (-> fallback) when
coverage is outside [cov_lo, cov_hi] or peakedness < conf_min. Thresholds are tuned on devA only.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from prism.localization.instruction import edit_types, phrase_is_localizable

GRID = 16


def phrase_relevance(dense: torch.Tensor, fg: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
    """Foreground-standardised relevance z [..., J, P].

    dense [..., P, D] (normalised), fg [..., P], T [J, D] or [..., J, D] (normalised).
    """
    if T.dim() == 2:
        a = torch.einsum("...pd,jd->...jp", dense.float(), T.float())
    else:
        a = torch.einsum("...pd,...jd->...jp", dense.float(), T.float())
    w = fg.unsqueeze(-2).clamp_min(0)
    wsum = w.sum(-1, keepdim=True).clamp_min(1e-6)
    mu = (a * w).sum(-1, keepdim=True) / wsum
    var = ((a - mu) ** 2 * w).sum(-1, keepdim=True) / wsum
    return (a - mu) / (var.sqrt() + 1e-6)


def soft_mask_from_relevance(z: torch.Tensor, fg: torch.Tensor, gamma: float, tau: float, phrase_ok: torch.Tensor | None = None) -> torch.Tensor:
    """z [..., J, P] -> mask [..., P] (max over admissible phrases)."""
    m = torch.sigmoid(gamma * (z - tau)) * fg.unsqueeze(-2)
    if phrase_ok is not None:
        m = m * phrase_ok.unsqueeze(-1).to(m.dtype)
    return m.amax(-2)


def peakedness(z: torch.Tensor, fg: torch.Tensor, phrase_ok: torch.Tensor | None = None, top_frac: float = 0.1) -> torch.Tensor:
    """Mean z over the top-10% foreground patches, maxed over admissible phrases. [..., J, P] -> [...]"""
    zz = z.masked_fill(fg.unsqueeze(-2) < 0.25, -1e4)
    k = max(1, int(round(top_frac * z.shape[-1])))
    top = zz.topk(k, dim=-1).values.clamp_min(-10).mean(-1)
    if phrase_ok is not None:
        top = top.masked_fill(~phrase_ok, -10)
    return top.amax(-1)


def coverage(m: torch.Tensor, fg: torch.Tensor) -> torch.Tensor:
    return m.sum(-1) / fg.sum(-1).clamp_min(1e-6)


def binarize(m: torch.Tensor, thr: float = 0.5) -> torch.Tensor:
    return (m >= thr).to(m.dtype)


# ---------------------------------------------------------------- part priors
def _fg_bbox(fg: torch.Tensor, thr: float = 0.25) -> tuple[int, int, int, int]:
    g = fg.view(GRID, GRID) >= thr
    rows = torch.nonzero(g.any(1)).flatten()
    cols = torch.nonzero(g.any(0)).flatten()
    if len(rows) == 0:
        return 0, GRID - 1, 0, GRID - 1
    return int(rows[0]), int(rows[-1]), int(cols[0]), int(cols[-1])


def prior_mask(instruction_phrases: list[str], fg: torch.Tensor) -> torch.Tensor:
    """Rule-based part prior [P] for one image (fg [P])."""
    r0, r1, c0, c1 = _fg_bbox(fg)
    H, W = r1 - r0 + 1, c1 - c0 + 1
    m = torch.zeros(GRID, GRID, device=fg.device)

    def box(fr0, fr1, fc0, fc1):
        a, b = r0 + int(math.floor(fr0 * H)), r0 + int(math.ceil(fr1 * H))
        c, d = c0 + int(math.floor(fc0 * W)), c0 + int(math.ceil(fc1 * W))
        m[a:b, c:d] = 1.0

    types = set()
    for p in instruction_phrases:
        types |= edit_types(p)
    if "sleeve" in types:
        box(0.10, 0.65, 0.0, 0.25)
        box(0.10, 0.65, 0.75, 1.0)
    if "neckline" in types:
        box(0.0, 0.22, 0.25, 0.75)
    if "strap" in types:
        box(0.0, 0.18, 0.15, 0.85)
    if "length" in types:
        box(0.75, 1.0, 0.0, 1.0)
    if "graphic" in types:
        box(0.15, 0.55, 0.25, 0.75)
    return m.flatten() * fg


PRIOR_BOXES: dict[str, list[tuple[float, float, float, float]]] = {
    # (row_from, row_to, col_from, col_to) as fractions of the foreground bounding box
    "sleeve": [(0.10, 0.65, 0.0, 0.25), (0.10, 0.65, 0.75, 1.0)],
    "neckline": [(0.0, 0.22, 0.25, 0.75)],
    "strap": [(0.0, 0.18, 0.15, 0.85)],
    "length": [(0.75, 1.0, 0.0, 1.0)],
    "graphic": [(0.15, 0.55, 0.25, 0.75)],
}
PRIOR_TYPES = tuple(PRIOR_BOXES)


def prior_types_onehot(phrase_lists: list[list[str]], device) -> torch.Tensor:
    out = torch.zeros(len(phrase_lists), len(PRIOR_TYPES), device=device)
    for i, ps in enumerate(phrase_lists):
        ts = set()
        for p in ps:
            ts |= edit_types(p)
        for j, t in enumerate(PRIOR_TYPES):
            out[i, j] = float(t in ts)
    return out


def prior_masks_batch(types: torch.Tensor, fg: torch.Tensor, thr: float = 0.25) -> torch.Tensor:
    """Vectorised part priors. types [N,T] one-hot over PRIOR_TYPES, fg [N,P] -> masks [N,P]."""
    N = fg.shape[0]
    g = (fg.view(N, GRID, GRID) >= thr)
    ar = torch.arange(GRID, device=fg.device).float()
    rows_any, cols_any = g.any(2), g.any(1)
    big = 1e4
    r0 = torch.where(rows_any, ar, big).amin(1)
    r1 = torch.where(rows_any, ar, -big).amax(1)
    c0 = torch.where(cols_any, ar, big).amin(1)
    c1 = torch.where(cols_any, ar, -big).amax(1)
    empty = ~rows_any.any(1)
    r0, r1 = torch.where(empty, 0.0, r0), torch.where(empty, GRID - 1.0, r1)
    c0, c1 = torch.where(empty, 0.0, c0), torch.where(empty, GRID - 1.0, c1)
    H, W = (r1 - r0 + 1)[:, None], (c1 - c0 + 1)[:, None]
    R = ar[None, :]  # [1,16]
    m = torch.zeros(N, GRID, GRID, device=fg.device)
    for j, t in enumerate(PRIOR_TYPES):
        on = types[:, j] > 0
        if not on.any():
            continue
        for fr0, fr1, fc0, fc1 in PRIOR_BOXES[t]:
            ra = r0[:, None] + torch.floor(fr0 * H)
            rb = r0[:, None] + torch.ceil(fr1 * H)
            ca = c0[:, None] + torch.floor(fc0 * W)
            cb = c0[:, None] + torch.ceil(fc1 * W)
            rin = (R >= ra) & (R < rb)  # [N,16]
            cin = (R >= ca) & (R < cb)
            box = (rin[:, :, None] & cin[:, None, :]).float() * on[:, None, None].float()
            m = torch.maximum(m, box)
    return m.view(N, -1) * fg


# ------------------------------------------------------------- random control
def random_blob_mask(fg: torch.Tensor, target_cov: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Spatially smooth random masks with the same foreground coverage as the instruction mask.

    fg [N,P], target_cov [N]. Smooth noise -> per-image threshold chosen so that the binary mask
    covers ~target_cov of the foreground. Returns hard masks (the control is compared to hard masks
    and, via matched coverage, to soft ones).
    """
    N = fg.shape[0]
    noise = torch.rand(N, 1, GRID, GRID, generator=gen, device="cpu").to(fg.device)
    k = torch.ones(1, 1, 5, 5, device=fg.device) / 25
    sm = F.conv2d(F.pad(noise, (2, 2, 2, 2), mode="reflect"), k).view(N, -1)
    sm = sm.masked_fill(fg < 0.25, -1.0)
    nfg = (fg >= 0.25).sum(1)
    n_on = torch.round(target_cov.to(fg.device).float() * nfg.float()).long().clamp(0, fg.shape[1])
    srt = sm.sort(dim=1, descending=True).values
    thr = srt.gather(1, (n_on - 1).clamp_min(0)[:, None])  # value of the n_on-th largest
    out = ((sm >= thr) & (n_on[:, None] > 0) & (fg >= 0.25)).to(fg.dtype)
    return out * fg


def admissible_phrases(phrases: list[str], mode: str) -> list[bool]:
    """mode 'all': every phrase may localise; 'lexicon': only lexicon-localisable phrases."""
    if mode == "all":
        return [True] * len(phrases)
    if mode == "lexicon":
        return [phrase_is_localizable(p) for p in phrases]
    raise ValueError(mode)

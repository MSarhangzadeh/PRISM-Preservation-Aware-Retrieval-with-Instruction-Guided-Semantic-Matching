"""Module D — preservation-aware reranking and controlled reranking baselines.

S_PRISM = n(s_CLIP) + lambda_E * n(s_edit) + lambda_P * n(s_preserve), where n() normalises each
component per query over the candidate pool (z-score by default; min-max and rank available).

Reranking only permutes the first-stage top-K pool; items outside the pool keep their first-stage
order after it. Hence a target outside the pool keeps its first-stage rank (> K) and reranking can
never introduce a candidate that Stage I did not retrieve.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from prism.localization.masks import binarize, coverage, peakedness, random_blob_mask, soft_mask_from_relevance
from prism.reranking.components import ComponentCache
from prism.verification.preserve import preservation


def normalize(x: torch.Tensor, how: str = "zscore") -> torch.Tensor:
    if how == "zscore":
        return (x - x.mean(1, keepdim=True)) / (x.std(1, keepdim=True) + 1e-6)
    if how == "minmax":
        lo, hi = x.min(1, keepdim=True).values, x.max(1, keepdim=True).values
        return (x - lo) / (hi - lo + 1e-6)
    if how == "rank":
        r = x.argsort(1).argsort(1).float()
        return r / (x.shape[1] - 1)
    if how == "none":
        return x
    raise ValueError(how)


def fuse(components: dict[str, torch.Tensor], weights: dict[str, float], how: str = "zscore") -> torch.Tensor:
    out = None
    for name, w in weights.items():
        if w == 0:
            continue
        t = w * normalize(components[name].float(), how)
        out = t if out is None else out + t
    return out


def reranked_target_ranks(cache: ComponentCache, fused: torch.Tensor | None) -> torch.Tensor:
    """1-based target rank after reranking the pool by `fused` (None = keep first-stage order)."""
    if fused is None:
        return cache.rank1_full.float()
    order = torch.sort(fused, dim=1, descending=True, stable=True).indices
    reranked_pool = torch.gather(cache.pool, 1, order)
    hit = reranked_pool == cache.tgt_idx[:, None]
    pos = hit.float().argmax(1) + 1
    in_pool = hit.any(1)
    return torch.where(in_pool, pos.float(), cache.rank1_full.float())


# ---------------------------------------------------------------- masks / preservation
@dataclass
class MaskConfig:
    kind: str = "clip"  # clip | prior | random | none
    phrases: str = "lexicon"  # all | lexicon  (which phrases may localise)
    gamma: float = 4.0
    tau: float = 1.0
    hard: bool = False
    hard_thr: float = 0.5
    seed: int = 0


def change_masks(cache: ComponentCache, mc: MaskConfig, ref_cov_for_random: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference mask [Q,P] and candidate masks [Q,K,P]."""
    Q, K = cache.pool.shape
    if mc.kind == "none":
        return torch.zeros_like(cache.fg_r), torch.zeros(Q, K, cache.fg_r.shape[1], device=cache.fg_r.device)
    ok = cache.phrase_valid & (cache.phrase_lex if mc.phrases == "lexicon" else torch.ones_like(cache.phrase_lex))
    if mc.kind == "clip":
        mr = soft_mask_from_relevance(cache.z_r.float(), cache.fg_r, mc.gamma, mc.tau, ok)
        mcand = soft_mask_from_relevance(cache.z_c.float(), cache.fg_c.float(), mc.gamma, mc.tau, ok[:, None, :].expand(-1, K, -1))
    elif mc.kind == "prior":
        from prism.localization.masks import prior_masks_batch, prior_types_onehot

        adm = [[p for p, o in zip(ps, ok[i].tolist()) if o] for i, ps in enumerate(cache.phrases)]
        types = prior_types_onehot(adm, cache.fg_r.device)
        mr = prior_masks_batch(types, cache.fg_r)
        fgc = cache.fg_c.float().reshape(Q * K, -1)
        mcand = prior_masks_batch(types.repeat_interleave(K, 0), fgc).view(Q, K, -1)
    elif mc.kind == "random":
        assert ref_cov_for_random is not None, "random control needs the coverage of the mask it controls for"
        g = torch.Generator().manual_seed(mc.seed)
        mr = random_blob_mask(cache.fg_r, ref_cov_for_random, g)
        fgc = cache.fg_c.float().reshape(Q * K, -1)
        mcand = random_blob_mask(fgc, ref_cov_for_random.repeat_interleave(K), g).view(Q, K, -1)
    else:
        raise ValueError(mc.kind)
    if mc.hard and mc.kind != "random":
        mr, mcand = binarize(mr, mc.hard_thr) * cache.fg_r, binarize(mcand, mc.hard_thr) * cache.fg_c.float()
    return mr, mcand


def random_matched_masks(cache: ComponentCache, mc: MaskConfig, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """Random smooth hard masks whose coverage matches the instruction mask of each reference AND
    each candidate individually (coverage of soft masks = sum(m)/sum(fg))."""
    mr, mcand = change_masks(cache, mc)
    g = torch.Generator().manual_seed(seed)
    Q, K, P = mcand.shape
    rr = random_blob_mask(cache.fg_r, coverage(mr, cache.fg_r), g)
    fgc = cache.fg_c.float().reshape(Q * K, P)
    rc = random_blob_mask(fgc, coverage(mcand.reshape(Q * K, P), fgc), g).view(Q, K, P)
    return rr, rc


def mask_confidence(cache: ComponentCache, mc: MaskConfig) -> torch.Tensor:
    ok = cache.phrase_valid & (cache.phrase_lex if mc.phrases == "lexicon" else torch.ones_like(cache.phrase_lex))
    pk = peakedness(cache.z_r.float(), cache.fg_r, ok)
    return torch.where(ok.any(1), pk, torch.full_like(pk, -10.0))


def preserve_component(
    cache: ComponentCache,
    strategy: str,
    mask_r: torch.Tensor | None,
    mask_c: torch.Tensor | None,
    symmetric: bool = True,
    keep_min: float = 0.3,
) -> tuple[torch.Tensor, torch.Tensor]:
    a, b = cache.match[strategy]
    return preservation(a.float(), b.float(), cache.fg_r, cache.fg_c.float(), mask_r, mask_c, symmetric=symmetric, keep_min=keep_min)


@dataclass
class FallbackConfig:
    enabled: bool = True
    cov_lo: float = 0.02  # less than this -> nothing localised -> use unmasked dense
    cov_hi: float = 0.6  # more than this -> degenerate whole-garment mask -> use unmasked dense
    conf_min: float = 1.0  # peakedness threshold
    target: str = "dense"  # what to fall back to: "dense" (unmasked patch score) | "global" (DINO CLS)


def prism_preserve(
    cache: ComponentCache,
    strategy: str,
    mc: MaskConfig,
    fb: FallbackConfig,
    symmetric: bool = True,
    keep_min: float = 0.3,
    pres_unmasked: torch.Tensor | None = None,
    override_masks: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, dict]:
    """Masked preservation with confidence-aware fallback. Returns [Q,K] and diagnostics.

    `override_masks` replaces the instruction masks (e.g. by coverage-matched random masks) while
    the fallback decision is still taken from the instruction mask, so a control differs from
    PRISM only in WHERE the mask is placed.
    """
    mr, mcand = change_masks(cache, mc)
    if override_masks is not None:
        mr_used, mcand_used = override_masks
    else:
        mr_used, mcand_used = mr, mcand
    masked, degen = preserve_component(cache, strategy, mr_used, mcand_used, symmetric, keep_min)
    cov = coverage(mr, cache.fg_r)
    conf = mask_confidence(cache, mc)
    if pres_unmasked is None:
        pres_unmasked, _ = preserve_component(cache, strategy, None, None, symmetric, keep_min)
    use_mask = torch.ones_like(cov, dtype=torch.bool)
    if fb.enabled:
        use_mask = (cov >= fb.cov_lo) & (cov <= fb.cov_hi) & (conf >= fb.conf_min)
    fallback = pres_unmasked if fb.target == "dense" else cache.s_dino
    out = torch.where(use_mask[:, None], masked, fallback)
    diag = {
        "frac_queries_masked": float(use_mask.float().mean()),
        "mean_coverage": float(cov.mean()),
        "frac_degenerate_pairs": float(degen.float().mean()),
        "coverage": cov,
        "use_mask": use_mask,
        "mask_r": mr,
    }
    return out, diag

"""Stage I: full-gallery scoring with frozen CLIP / DINOv2 global features (and baselines B1–B6).

All functions return dense score matrices [Q, G] (higher = better) over the category gallery.
Note on composition: for a single query, ranking by cos(normalise(a*img + b*txt), g) is identical
to ranking by a*cos(img,g) + b*cos(txt,g), because the query norm is constant across the gallery.
"Embedding composition" and "raw score fusion" are therefore the same baseline (B3); we
additionally provide z-normalised score fusion, which is genuinely different.
"""
from __future__ import annotations

from pathlib import Path

import torch

from prism.retrieval.bank import SplitBank
from prism.utils import PROJECT_ROOT, stable_hash

CATEGORY_WORDS = {"dress": "dress", "shirt": "shirt", "toptee": "top"}


def format_texts(bank: SplitBank, template: str) -> list[str]:
    cat = CATEGORY_WORDS[bank.split.category]
    return [template.format(caption=t, category=cat) for t in bank.instructions]


class TextCache:
    """Disk cache of CLIP text embeddings keyed by (model, text)."""

    def __init__(self, clip_encoder, model_key: dict):
        self.enc = clip_encoder
        self.path = PROJECT_ROOT / "artifacts" / "text_cache" / f"{stable_hash(model_key)}.pt"
        self.mem: dict[str, torch.Tensor] = torch.load(self.path) if self.path.exists() else {}
        self.dirty = False

    def encode(self, texts: list[str], device: str = "cuda") -> torch.Tensor:
        new = sorted({t for t in texts if t not in self.mem})
        if new:
            if self.enc is None:
                raise RuntimeError(f"{len(new)} texts not cached and no encoder available")
            emb = self.enc.encode_text(new).cpu()
            for t, e in zip(new, emb):
                self.mem[t] = e
            self.dirty = True
        return torch.stack([self.mem[t] for t in texts]).to(device)

    def save(self) -> None:
        if self.dirty:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
            torch.save(self.mem, self.path)
            self.dirty = False


def zscore_rows(s: torch.Tensor) -> torch.Tensor:
    return (s - s.mean(1, keepdim=True)) / (s.std(1, keepdim=True) + 1e-8)


def ranks_from_scores(s: torch.Tensor) -> torch.Tensor:
    """0-based rank of every gallery item per query (0 = best)."""
    order = s.argsort(dim=1, descending=True)
    r = torch.empty_like(order)
    r.scatter_(1, order, torch.arange(s.shape[1], device=s.device).expand_as(order))
    return r


def image_scores(bank: SplitBank) -> torch.Tensor:
    return bank.clip_g[bank.ref_idx] @ bank.clip_g.T


def text_scores(bank: SplitBank, T: torch.Tensor) -> torch.Tensor:
    return T @ bank.clip_g.T


def dino_scores(bank: SplitBank) -> torch.Tensor:
    return bank.dino_g[bank.ref_idx] @ bank.dino_g.T


def clip_sum(bank: SplitBank, T: torch.Tensor, alpha: float) -> torch.Tensor:
    """B3: alpha*cos(img_ref, g) + (1-alpha)*cos(txt, g)."""
    return alpha * image_scores(bank) + (1 - alpha) * text_scores(bank, T)


def clip_zsum(bank: SplitBank, T: torch.Tensor, alpha: float) -> torch.Tensor:
    return alpha * zscore_rows(image_scores(bank)) + (1 - alpha) * zscore_rows(text_scores(bank, T))


def global_fusion(base: torch.Tensor, extra: torch.Tensor, beta: float) -> torch.Tensor:
    """B5: z(base) + beta * z(extra) over the full gallery."""
    return zscore_rows(base) + beta * zscore_rows(extra)


def rrf(score_list: list[torch.Tensor], k: float = 60.0, weights: list[float] | None = None) -> torch.Tensor:
    """B6: Reciprocal Rank Fusion, sum_i w_i / (k + rank_i), with 1-based ranks (Cormack et al. 2009)."""
    weights = weights or [1.0] * len(score_list)
    out = torch.zeros_like(score_list[0])
    for w, s in zip(weights, score_list):
        out += w / (k + ranks_from_scores(s).float() + 1)
    return out

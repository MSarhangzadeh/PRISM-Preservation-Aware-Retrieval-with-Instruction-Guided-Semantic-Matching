"""Per-split feature bank resident on GPU.

For one split (category-constrained gallery) we load the gallery rows of every cached array onto
the device. Galleries are at most ~6.3k images, so dense arrays fit comfortably in GPU memory
(dino_patch ≈ 2.5 GB, clip_lastin ≈ 3.3 GB in fp16 for the largest category), which removes disk
I/O from the reranking loop. All references are gallery members in every split we use.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from prism.datasets.fashioniq import Query, Split, evaluable, join_captions
from prism.indexing.feature_store import FeatureStore


@dataclass
class SplitBank:
    split: Split
    queries: list[Query]  # evaluable queries only (problem queries reported separately)
    problem_queries: list[Query]
    ref_idx: torch.Tensor  # [Q] gallery index of each reference
    tgt_idx: np.ndarray  # [Q] gallery index of each target
    instructions: list[str]
    clip_g: torch.Tensor  # [G, D]
    dino_g: torch.Tensor  # [G, D]
    fg: torch.Tensor  # [G, P]
    dino_patch: torch.Tensor | None  # [G, P, D] fp16
    clip_lastin: torch.Tensor | None  # [G, 1+P, W] fp16
    device: str

    @property
    def n_gallery(self) -> int:
        return self.clip_g.shape[0]


def load_bank(
    split: Split,
    store: FeatureStore,
    device: str = "cuda",
    dense: bool = True,
    caption_join: str = "and",
    dense_device: str | None = None,
) -> SplitBank:
    """`dense_device="cpu"` keeps the large dense arrays (dino_patch, clip_lastin) in host memory;
    consumers move only the rows they need to the GPU (identical results, lower GPU memory)."""
    sidx = store.index()
    # gallery images without features (missing downloads) are excluded from the gallery and
    # their count is recorded in split.report; queries touching them are "problem" queries.
    gallery = [a for a in split.gallery if a in sidx]
    split.report["n_gallery_without_features"] = len(split.gallery) - len(gallery)
    rows = np.array([sidx[a] for a in gallery])
    gpos = {a: i for i, a in enumerate(gallery)}
    ok, bad = evaluable(split)
    keep = [q for q in ok if q.reference in gpos and q.target in gpos]
    bad = bad + [q for q in ok if not (q.reference in gpos and q.target in gpos)]
    split.gallery = gallery

    def take(name: str, dtype=None, dev: str | None = None) -> torch.Tensor:
        arr = store.array(name)
        # sorted fancy indexing on a memmap is much faster than random access
        order = np.argsort(rows)
        x = np.empty((len(rows), *arr.shape[1:]), dtype=arr.dtype)
        x[order] = arr[rows[order]]
        t = torch.from_numpy(x).to(dev or device)
        return t if dtype is None else t.to(dtype)

    return SplitBank(
        split=split,
        queries=keep,
        problem_queries=bad,
        ref_idx=torch.tensor([gpos[q.reference] for q in keep], device=device),
        tgt_idx=np.array([gpos[q.target] for q in keep]),
        instructions=[join_captions(q.captions, caption_join) for q in keep],
        clip_g=take("clip_global", torch.float32),
        dino_g=take("dino_cls", torch.float32),
        fg=take("fg", torch.float32),
        dino_patch=take("dino_patch", dev=dense_device) if dense else None,
        clip_lastin=take("clip_lastin", dev=dense_device) if dense else None,
        device=device,
    )

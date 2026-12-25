"""Experiment harness: load configs, feature stores, per-category banks, and score/evaluate."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from prism.datasets.fashioniq import CATEGORIES
from prism.datasets.splits import build_all_splits
from prism.encoders.models import EncoderConfig
from prism.encoders.preprocess import PreprocessConfig
from prism.evaluation.metrics import macro, summarize, target_ranks
from prism.indexing.feature_store import FeatureStore
from prism.retrieval.bank import SplitBank, load_bank
from prism.retrieval.first_stage import TextCache
from prism.utils import PROJECT_ROOT, get_logger, load_yaml

log = get_logger("harness")


def merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: str | Path = "configs/default.yaml", overrides: dict | None = None) -> dict:
    cfg = load_yaml(PROJECT_ROOT / path if not Path(path).is_absolute() else path)
    return merge(cfg, overrides or {})


@dataclass
class Context:
    cfg: dict
    banks: dict[str, SplitBank]  # key e.g. "devA_dress"
    store: FeatureStore
    clip: object | None
    text_cache: TextCache
    extra: dict = field(default_factory=dict)

    def split_banks(self, split: str) -> dict[str, SplitBank]:
        return {c: self.banks[f"{split}_{c}"] for c in CATEGORIES if f"{split}_{c}" in self.banks}


def open_store(cfg: dict) -> FeatureStore:
    enc = {k: v for k, v in EncoderConfig(**cfg["encoders"]).as_dict().items() if k != "dense_variant"}
    pre = PreprocessConfig(**cfg["preprocess"]).as_dict()
    root = PROJECT_ROOT / "artifacts" / "features" / FeatureStore.key(enc, pre)
    import json

    meta = json.loads((root / "meta.json").read_text())
    st = FeatureStore(root, meta["asins"], meta)
    done = st.array("done")
    if not bool(np.all(done)):
        raise RuntimeError(f"feature store {root.name} incomplete: {int((~done).sum())} rows missing")
    return st


def build_context(
    cfg: dict,
    splits: tuple[str, ...] = ("devA",),
    dense: bool = True,
    with_clip: bool = True,
    device: str = "cuda",
    categories: tuple[str, ...] = CATEGORIES,
    dense_device: str | None = None,
) -> Context:
    all_splits, _ = build_all_splits(cfg, which=splits)
    store = open_store(cfg)
    banks = {
        k: load_bank(sp, store, device=device, dense=dense, caption_join=cfg["data"]["caption_join"], dense_device=dense_device)
        for k, sp in all_splits.items()
        if sp.category in categories
    }
    clip = None
    if with_clip:
        from prism.encoders.models import ClipEncoder

        clip = ClipEncoder(EncoderConfig(**cfg["encoders"]), device)
    tc = TextCache(clip, {"clip": cfg["encoders"]["clip_model"], "pre": cfg["encoders"]["clip_pretrained"]})
    for k, b in banks.items():
        if b.problem_queries:
            log.warning(f"{k}: {len(b.problem_queries)} problem queries excluded (see split.report)")
    return Context(cfg, banks, store, clip, tc)


def evaluate_scores(bank: SplitBank, scores: torch.Tensor) -> np.ndarray:
    return target_ranks(scores.float().cpu().numpy(), bank.tgt_idx)


def report(ranks: dict[str, np.ndarray]) -> dict:
    per = {c: summarize(r) for c, r in ranks.items()}
    return {"per_category": per, "macro": macro(per)}


def fmt_row(name: str, rep: dict) -> str:
    p, m = rep["per_category"], rep["macro"]
    cells = []
    for c in CATEGORIES:
        if c in p:
            cells += [f"{p[c]['R@10']:.2f}", f"{p[c]['R@50']:.2f}"]
    cells += [f"{m['R@10']:.2f}", f"{m['R@50']:.2f}", f"{m['Avg']:.2f}"]
    return f"| {name} | " + " | ".join(cells) + " |"


TABLE_HEADER = (
    "| Method | dress R@10 | dress R@50 | shirt R@10 | shirt R@50 | toptee R@10 | toptee R@50 | R@10 | R@50 | Avg |\n"
    "|---|---|---|---|---|---|---|---|---|---|"
)

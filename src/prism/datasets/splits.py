"""Build every split used in the project from the config, deterministically.

  val_<cat>   official FashionIQ validation split (FINAL evaluation only; never used for tuning)
  devA_<cat>  development split for tuning   (train triplets, val-sized gallery)
  devB_<cat>  held-out development split for confirming tuned configs before touching val
              (train triplets disjoint from devA)
  devC_<cat>  Round II UNTOUCHED confirmation split: ALL remaining train triplets (disjoint from
              devA and devB), created and frozen 2026-11-30 before any Round II development.
              Gallery built exactly like devA/devB (refs ∪ targets + filler to val size, seed 33).
"""
from __future__ import annotations

from prism.datasets.fashioniq import CATEGORIES, FashionIQ, Split


def build_all_splits(cfg: dict, which: tuple[str, ...] = ("val", "devA", "devB")) -> tuple[dict[str, Split], FashionIQ]:
    """devC is never built unless explicitly requested in `which`."""
    fiq = FashionIQ(cfg["data"]["fashioniq_root"])
    out: dict[str, Split] = {}
    dcfg = cfg["dev"]
    for cat in CATEGORIES:
        if "val" in which:
            out[f"val_{cat}"] = fiq.official_split(cat, "val")
        if any(w in which for w in ("devA", "devB", "devC")):
            a = fiq.dev_split(cat, dcfg["n_queries"], dcfg["seed_a"], f"devA_{cat}")
            excl = {q.qid for q in a.queries}
            b = fiq.dev_split(cat, dcfg["n_queries"], dcfg["seed_b"], f"devB_{cat}", exclude_qids=excl)
            if "devA" in which:
                out[f"devA_{cat}"] = a
            if "devB" in which:
                out[f"devB_{cat}"] = b
            if "devC" in which:
                excl_ab = excl | {q.qid for q in b.queries}
                n_rest = len(fiq.captions(cat, "train")) - len(excl_ab)
                out[f"devC_{cat}"] = fiq.dev_split(cat, n_rest, dcfg.get("seed_c", 33), f"devC_{cat}", exclude_qids=excl_ab)
    return out, fiq

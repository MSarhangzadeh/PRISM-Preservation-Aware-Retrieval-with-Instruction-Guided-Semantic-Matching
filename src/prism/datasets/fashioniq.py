"""FashionIQ loading, validation and development-protocol construction.

Official sources:
  * captions / image_splits: github.com/XiaoxiaoGuo/fashion-iq
  * image urls: github.com/hongwang600/fashion-iq-metadata (linked from the official README)

Protocol (standard, as in CLIP4Cir / Pic2Word / SEARLE evaluation code):
  * one query per caption-pair triplet (reference="candidate" field, target="target" field)
  * category-constrained gallery = images listed in split.<cat>.<split>.json
  * the reference image is NOT removed from the FashionIQ gallery (CIRR differs)
  * Recall@K per category, then the arithmetic mean over the three categories
"""
from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass, field
from pathlib import Path

CATEGORIES = ("dress", "shirt", "toptee")


@dataclass(frozen=True)
class Query:
    qid: str
    category: str
    reference: str
    target: str
    captions: tuple[str, ...]


@dataclass
class Split:
    """A set of queries plus its category-constrained gallery."""

    name: str
    category: str
    queries: list[Query]
    gallery: list[str]
    report: dict = field(default_factory=dict)

    def gallery_index(self) -> dict[str, int]:
        return {a: i for i, a in enumerate(self.gallery)}


def join_captions(caps: tuple[str, ...] | list[str], style: str = "and") -> str:
    """Combine the two FashionIQ relative captions into one instruction.

    style="and": "<c1> and <c2>" with trailing punctuation stripped (CLIP4Cir / Pic2Word /
    SEARLE convention). style="first": c1 only (diagnostic).
    """
    cs = [c.strip().strip(".?, ").strip() for c in caps]
    cs = [c for c in cs if c]
    if style == "first":
        return cs[0] if cs else ""
    if style == "and":
        return " and ".join(cs)
    raise ValueError(style)


class FashionIQ:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.img_dir = self.root / "images"
        self._missing: set[str] | None = None

    # ------------------------------------------------------------------ io
    def captions(self, category: str, split: str) -> list[dict]:
        return json.loads((self.root / "captions" / f"cap.{category}.{split}.json").read_text())

    def image_split(self, category: str, split: str) -> list[str]:
        return json.loads((self.root / "image_splits" / f"split.{category}.{split}.json").read_text())

    def image_path(self, asin: str) -> Path:
        """Official download if present, else the mirror fill (see DECISIONS.md D1)."""
        p = self.img_dir / f"{asin}.jpg"
        if p.exists() and asin not in self.placeholders():
            return p
        for ext in (".png", ".jpg"):
            m = self.root / "images_mirror" / f"{asin}{ext}"
            if m.exists():
                return m
        return m

    def source(self, asin: str) -> str | None:
        p = self.img_dir / f"{asin}.jpg"
        if p.exists() and p.stat().st_size > 0 and asin not in self.placeholders():
            return "official"
        for ext in (".png", ".jpg"):
            m = self.root / "images_mirror" / f"{asin}{ext}"
            if m.exists() and m.stat().st_size > 0:
                return "mirror"
        return None

    def placeholders(self) -> set[str]:
        """ASINs whose official download is a known Amazon placeholder image."""
        if self._missing is None:
            ph: set[str] = set()
            man = self.root / "download_manifest.csv"
            if man.exists():
                with open(man) as fh:
                    for row in csv.DictReader(fh):
                        if "placeholder" in row["status"]:
                            ph.add(row["asin"])
            self._missing = ph
        return self._missing

    def is_available(self, asin: str) -> bool:
        return self.source(asin) is not None

    # ------------------------------------------------------------ splits
    def official_split(self, category: str, split: str = "val") -> Split:
        caps = self.captions(category, split)
        gallery = self.image_split(category, split)
        queries = [
            Query(f"{category}-{split}-{i}", category, c["candidate"], c["target"], tuple(c["captions"]))
            for i, c in enumerate(caps)
        ]
        return self._validate(Split(f"{split}", category, queries, gallery))

    def dev_split(
        self,
        category: str,
        n_queries: int,
        seed: int,
        name: str,
        exclude_qids: set[str] | None = None,
        gallery_size: int | None = None,
    ) -> Split:
        """Development split built from the official TRAIN split only.

        Queries: `n_queries` train triplets sampled with `seed` (disjoint from exclude_qids).
        Gallery: references ∪ targets of those queries, topped up with random other train-split
        images until it has the size of the official val gallery of the same category (so that
        candidate-recall statistics are comparable to the final evaluation setting).
        """
        caps = self.captions(category, "train")
        all_q = [
            Query(f"{category}-train-{i}", category, c["candidate"], c["target"], tuple(c["captions"]))
            for i, c in enumerate(caps)
        ]
        excl = exclude_qids or set()
        pool = [q for q in all_q if q.qid not in excl]
        rng = random.Random(seed)
        queries = sorted(rng.sample(pool, n_queries), key=lambda q: int(q.qid.rsplit("-", 1)[1]))
        need = {q.reference for q in queries} | {q.target for q in queries}
        if gallery_size is None:
            gallery_size = len(self.image_split(category, "val"))
        train_imgs = [a for a in self.image_split(category, "train") if a not in need]
        rng.shuffle(train_imgs)
        n_fill = max(0, gallery_size - len(need))
        gallery = sorted(need) + sorted(train_imgs[:n_fill])
        return self._validate(Split(name, category, queries, gallery))

    # -------------------------------------------------------- validation
    def _validate(self, sp: Split) -> Split:
        gset = set(sp.gallery)
        avail = {a: self.is_available(a) for a in gset | {q.reference for q in sp.queries}}
        missing_gallery = sorted(a for a in gset if not avail[a])
        bad_q = []
        for q in sp.queries:
            reasons = []
            if q.target not in gset:
                reasons.append("target_not_in_gallery")
            if not avail.get(q.reference, False):
                reasons.append("reference_image_missing")
            if not avail.get(q.target, False):
                reasons.append("target_image_missing")
            if q.reference == q.target:
                reasons.append("reference_equals_target")
            if reasons:
                bad_q.append({"qid": q.qid, "reasons": reasons})
        sp.report = {
            "n_queries": len(sp.queries),
            "n_gallery": len(sp.gallery),
            "n_gallery_missing_images": len(missing_gallery),
            "missing_gallery_images": missing_gallery,
            "n_problem_queries": len(bad_q),
            "problem_queries": bad_q,
        }
        return sp


def evaluable(sp: Split) -> tuple[list[Query], list[Query]]:
    """Split queries into (evaluable, problematic). Problematic queries are reported, never silently dropped."""
    bad = {b["qid"] for b in sp.report.get("problem_queries", [])}
    return [q for q in sp.queries if q.qid not in bad], [q for q in sp.queries if q.qid in bad]

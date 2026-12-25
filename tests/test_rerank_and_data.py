import json
from pathlib import Path

import pytest
import torch

from prism.datasets.fashioniq import FashionIQ, join_captions
from prism.localization.instruction import edit_types, primary_edit_class, split_phrases
from prism.reranking.fusion import normalize, reranked_target_ranks

ROOT = Path(__file__).resolve().parents[1]
FIQ = ROOT / "data" / "fashioniq"


class _Cache:  # minimal stand-in exposing the attributes reranked_target_ranks uses
    def __init__(self, pool, tgt, rank1):
        self.pool, self.tgt_idx, self.rank1_full = pool, tgt, rank1


def test_rerank_never_leaves_pool():
    pool = torch.tensor([[7, 3, 9, 1], [2, 4, 6, 8]])
    tgt = torch.tensor([9, 5])  # q0 target in pool, q1 target outside the pool
    rank1 = torch.tensor([3, 42])
    c = _Cache(pool, tgt, rank1)
    fused = torch.tensor([[0.0, 0.0, 10.0, 0.0], [5.0, 4.0, 3.0, 2.0]])
    r = reranked_target_ranks(c, fused)
    assert r.tolist() == [1.0, 42.0]
    assert reranked_target_ranks(c, None).tolist() == [3.0, 42.0]


def test_rerank_is_permutation_consistent():
    torch.manual_seed(0)
    pool = torch.stack([torch.randperm(1000)[:50] for _ in range(20)])
    tgt = pool[:, 17].clone()
    c = _Cache(pool, tgt, torch.full((20,), 18))
    fused = torch.randn(20, 50)
    r = reranked_target_ranks(c, fused)
    assert ((r >= 1) & (r <= 50)).all()
    # brute-force check
    for i in range(20):
        order = torch.sort(fused[i], descending=True, stable=True).indices
        assert int((pool[i][order] == tgt[i]).nonzero()[0]) + 1 == int(r[i])


def test_normalizers():
    x = torch.tensor([[1.0, 2.0, 3.0]])
    assert torch.allclose(normalize(x, "minmax"), torch.tensor([[0.0, 0.5, 1.0]]), atol=1e-5)
    z = normalize(x, "zscore")
    assert abs(float(z.mean())) < 1e-6
    assert normalize(x, "rank").tolist() == [[0.0, 0.5, 1.0]]


def test_join_captions():
    assert join_captions(["is red.", "has long sleeves?"]) == "is red and has long sleeves"
    assert join_captions(["is red", ""]) == "is red"


def test_phrases_and_types():
    assert split_phrases("is shiny and silver with shorter sleeves") == ["shiny", "silver", "shorter sleeves"]
    assert {"color", "sleeve"} <= edit_types("is darker with long sleeves")
    assert primary_edit_class("has longer sleeves") == "localized-only"
    assert primary_edit_class("is blue") == "global-only"


@pytest.mark.skipif(not (FIQ / "captions").exists(), reason="FashionIQ annotations not present")
def test_official_val_structure():
    fiq = FashionIQ(FIQ)
    for cat, nq, ng in [("dress", 2017, 3817), ("shirt", 2038, 6346), ("toptee", 1961, 5373)]:
        sp = fiq.official_split(cat, "val")
        assert len(sp.queries) == nq and len(sp.gallery) == ng
        g = set(sp.gallery)
        assert all(q.target in g and q.reference in g for q in sp.queries)
        assert all(q.reference != q.target for q in sp.queries)


@pytest.mark.skipif(not (FIQ / "captions").exists(), reason="FashionIQ annotations not present")
def test_dev_split_disjoint_and_sized():
    fiq = FashionIQ(FIQ)
    a = fiq.dev_split("dress", 500, 11, "devA")
    b = fiq.dev_split("dress", 500, 22, "devB", exclude_qids={q.qid for q in a.queries})
    assert not ({q.qid for q in a.queries} & {q.qid for q in b.queries})
    assert len(a.gallery) == len(json.loads((FIQ / "image_splits" / "split.dress.val.json").read_text()))
    g = set(a.gallery)
    assert all(q.target in g and q.reference in g for q in a.queries)
    train = set(fiq.image_split("dress", "train"))
    assert g <= train  # development never touches validation images

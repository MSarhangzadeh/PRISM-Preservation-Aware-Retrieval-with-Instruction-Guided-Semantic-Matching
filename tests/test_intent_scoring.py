"""Synthetic, deterministic tests of the Round III scoring (src/prism/reranking/intent_scoring.py)."""
import torch

from prism.attributes.intent import Atom, Intent, parse_intent
from prism.attributes.ontology import FAMILIES, FAMILY_NAMES
from prism.reranking.fusion import normalize
from prism.reranking.intent_scoring import AttrTable, IntentConfig, query_components


def make_table(N: int, seed: int = 0) -> AttrTable:
    g = torch.Generator().manual_seed(seed)
    t = AttrTable.__new__(AttrTable)
    t.device = "cpu"
    t.dist = {f: torch.rand(N, len(FAMILIES[f]["values"]), generator=g).softmax(-1) for f in FAMILY_NAMES}
    t.scalar = {n: torch.rand(N, generator=g) for n in ("lightness", "colorfulness", "tightness", "exposure", "formality")}
    t.lab = torch.rand(N, 4, generator=g) * 100
    return t


def set_value(t: AttrTable, i: int, fam: str, value: str, p: float = 0.95):
    V = len(FAMILIES[fam]["values"])
    row = torch.full((V,), (1 - p) / (V - 1))
    row[FAMILIES[fam]["values"].index(value)] = p
    t.dist[fam][i] = row


def test_linear_relative_equals_absolute_but_hinge_does_not():
    t = make_table(21)
    pool, ref = torch.arange(1, 21), 0
    m = t.scalar["lightness"][pool]
    lin_abs = normalize((-m)[None])[0]
    lin_rel = normalize((-(m - t.scalar["lightness"][ref]))[None])[0]
    assert torch.allclose(lin_abs, lin_rel, atol=1e-5)  # subtracting a per-query constant is a no-op after z-scoring
    it = Intent(text="darker and more formal", atoms=[Atom("scalar", "lightness", comparative=True, direction=-1),
                                                       Atom("scalar", "formality", comparative=True, direction=1)])
    a = query_components(t, pool, ref, it, IntentConfig(delta=1.0, tau=0.25))
    assert not torch.equal(a["e_A3abs"].argsort(), a["e_A3rel"].argsort())  # the margin makes it a different function


def test_prohibited_value_lowers_evidence():
    t = make_table(5)
    set_value(t, 1, "color", "purple")
    set_value(t, 2, "color", "blue")
    it = parse_intent("is blue and not purple")
    c = query_components(t, torch.tensor([1, 2, 3, 4]), 0, it, IntentConfig())
    assert c["e_proh"][1] > c["e_proh"][0]  # the blue candidate avoids purple
    assert c["e_A2"][1] > c["e_A2"][0]
    assert c["sat"][1] > c["sat"][0]


def test_unchanged_reference_has_low_satisfaction():
    t = make_table(4)
    set_value(t, 0, "color", "black")
    set_value(t, 1, "color", "black")  # identical to the reference
    set_value(t, 2, "color", "red")
    t.lab[0, 0] = 50.0
    t.lab[1, 0] = 50.0
    t.lab[2, 0] = 70.0
    it = parse_intent("is red and lighter")
    c = query_components(t, torch.tensor([1, 2, 3]), 0, it, IntentConfig(delta=0.5, tau=0.5, lab_lightness=True))
    assert c["sat"][1] > c["sat"][0]


def test_no_requirements_contribute_nothing():
    t = make_table(6)
    c = query_components(t, torch.arange(1, 6), 0, parse_intent("is more feminine"), IntentConfig())
    for k in ("e_A1", "e_A2", "e_A3abs", "e_A3rel", "e_req", "e_proh", "sat"):
        assert torch.count_nonzero(c[k]) == 0
    assert torch.equal(c["p_uni_gated"], c["p_uni"])  # no gate without requirements


def test_preservation_variants():
    t = make_table(6)
    it = parse_intent("is red and keep the neckline")
    c = query_components(t, torch.arange(1, 6), 0, it, IntentConfig())
    assert it.preserved == {"neckline"}
    assert c["p_explicit"].abs().sum() > 0
    it2 = parse_intent("is red")
    c2 = query_components(t, torch.arange(1, 6), 0, it2, IntentConfig())
    assert torch.count_nonzero(c2["p_explicit"]) == 0  # no explicit preservation requested
    assert not torch.allclose(c2["p_unspec"], c2["p_uni"])  # colour is excluded from unspecified agreement


def test_degenerate_single_candidate_pool_is_finite():
    t = make_table(2)
    c = query_components(t, torch.tensor([1]), 0, parse_intent("is darker and not purple"), IntentConfig())
    for v in c.values():
        assert torch.isfinite(v).all()

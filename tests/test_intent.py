"""Deterministic tests of the Round III intent parser (src/prism/attributes/intent.py)."""
from prism.attributes.intent import parse_intent, v2_keys


def K(s):
    return parse_intent(s).keys()


def test_negated_colour_is_prohibited_not_requested():
    k = K("has blue stripes and not purple and is darker")
    assert "+color:blue" in k and "-color:purple" in k
    assert "+color:blue|purple" not in k
    assert "cmp:lightness:-1" in k
    # documents the v2 bug this parser fixes
    assert "+color:blue|purple" in v2_keys("has blue stripes and not purple and is darker")


def test_no_graphic_requests_absence():
    assert K("is more feminine and no graphic") == {"+graphic:without any graphic"}
    assert "+graphic:with a large graphic print" in v2_keys("is more feminine and no graphic")


def test_without_and_no_sleeves():
    assert "+sleeve:no sleeves" in K("is red without sleeves")
    assert "+sleeve:no sleeves" in K("has no sleeves")


def test_negated_specific_values():
    k = K("has a darker color and no print and is black and less casual")
    assert {"+color:black", "+pattern:solid plain", "cmp:lightness:-1", "cmp:formality:+1"} <= k
    assert "-graphic:with a small logo" in K("is red and has no logo markings")
    assert "-neckline:a collar" in K("is black with no collar")


def test_instead_of_and_rather_than():
    k = K("is gray instead of white")
    assert "+color:grey" in k and "-color:white" in k
    k = K("yellow rather than blue")
    assert "+color:yellow" in k and "-color:blue" in k


def test_conflicting_captions_are_dropped():
    it = parse_intent("is blue and very similar but yellow rather than blue")
    assert "+color:yellow" in it.keys()
    assert not any("blue" in k for k in it.keys())
    assert it.conflicts and it.generic_preserve


def test_comparatives():
    assert "cmp:sleeve:+1" in K("has longer sleeves")
    assert "cmp:length:+1" in K("is longer")
    assert "cmp:length:-1" in K("is shorter in length")
    assert "cmp:tightness:+1" in K("is tighter")
    assert "cmp:tightness:-1" in K("is looser")
    assert "cmp:tightness:-1" in K("is not as tight")
    assert "cmp:exposure:+1" in K("is red and more revealing")
    assert "cmp:exposure:-1" in K("is less revealing")
    assert "cmp:formality:-1" in K("not as formal")
    assert "cmp:lightness:+1" in K("is lighter")
    assert "cmp:colorfulness:+1" in K("is more colorful")
    assert "cmp:pattern:striped:-1" in K("has less stripes")
    assert "cmp:pattern:solid plain:+1" in K("has less print")


def test_explicit_preservation():
    it = parse_intent("longer sleeves but keep the neckline")
    assert it.preserved == {"neckline"} and "cmp:sleeve:+1" in it.keys()
    it = parse_intent("same color but has a v-neck")
    assert "color" in it.preserved and "+neckline:a v-neck" in it.keys()
    assert parse_intent("is the same shirt but in navy").generic_preserve


def test_lexicon_false_positives_fixed():
    assert not any("tie-dye" in k for k in K("has a bow tie"))
    assert "+pattern:tie-dye" in K("is tie dye")
    assert not any("neckline" in k for k in K("has a v shape print"))
    assert "+neckline:a v-neck" in K("has a v neck")
    assert "+neckline:a crew neck" in K("has a round neck")
    assert not any("crew" in k for k in K("is round and loose"))


def test_or_merge_and_typos():
    assert "+color:black|white" in K("is white with black polka dots")
    assert "+pattern:striped" in K("stripped tank")
    assert "+sleeve:no sleeves" in K("has no sleaves")


def test_degenerate_inputs():
    for s in ["", "   ", "and and", "is more feminine", "is nicer"]:
        it = parse_intent(s)
        assert it.atoms == [] and it.conflicts == []

"""Compact fashion attribute ontology for attribute-selective preservation (Round II).

Eight families following Agent C's recommendation (docs/round2/agentC_attributes.md). Values are
taken mostly from the Fashionpedia attribute taxonomy (sleeve length, garment length, neckline,
silhouette/fit, textile pattern, material); colour values follow DARN/Shopping100k-style colour
lists because Fashionpedia has no colour attributes.

`LEXICON_TO_FAMILIES` maps the Round I edit-type lexicon (prism.localization.instruction) to the
families an instruction modifies. It is deliberately conservative: an ambiguous tag suppresses
every family it could refer to (e.g. "strap" -> neckline and sleeve).
"""
from __future__ import annotations

from prism.localization.instruction import edit_types

GARMENT_WORD = {"dress": "dress", "shirt": "shirt", "toptee": "top"}

FAMILIES: dict[str, dict] = {
    "color": {
        "template": "a photo of a {value} {garment}",
        "values": ["black", "white", "grey", "red", "pink", "orange", "yellow", "green", "blue", "navy blue",
                   "purple", "brown", "beige", "maroon", "teal"],
    },
    "pattern": {
        "template": "a photo of a {value} {garment}",
        "values": ["solid plain", "striped", "plaid", "polka dot", "floral print", "animal print", "geometric print",
                   "paisley", "camouflage", "tie-dye"],
    },
    "graphic": {
        "template": "a photo of a {garment} {value}",
        "values": ["with a large graphic print", "with text on it", "with a small logo", "with a cartoon character",
                   "with a photo print", "without any graphic"],
    },
    "material": {
        "template": "a photo of a {value} {garment}",
        "values": ["cotton", "denim", "leather", "lace", "satin", "sequined", "knit", "sheer", "velvet", "chiffon"],
    },
    "sleeve": {
        "template": "a photo of a {garment} with {value}",
        "values": ["no sleeves", "short sleeves", "elbow-length sleeves", "three-quarter sleeves", "long sleeves"],
    },
    "length": {
        "template": "a photo of a {value} {garment}",
        "values": ["cropped", "mini", "above-the-knee", "knee-length", "midi", "maxi", "floor-length"],
    },
    "neckline": {
        "template": "a photo of a {garment} with {value}",
        "values": ["a v-neck", "a crew neck", "a scoop neck", "a square neckline", "a boat neck", "a halter neck",
                   "an off-the-shoulder neckline", "a turtleneck", "a collar", "a hood"],
    },
    "fit": {
        "template": "a photo of a {value} {garment}",
        "values": ["tight-fitting", "loose-fitting", "a-line", "fit and flare", "bodycon", "oversized", "straight-cut"],
    },
}
FAMILY_NAMES = tuple(FAMILIES)

LEXICON_TO_FAMILIES: dict[str, tuple[str, ...]] = {
    "color": ("color",),
    "pattern": ("pattern",),
    "graphic": ("graphic",),
    "material": ("material",),
    "sleeve": ("sleeve",),
    "neckline": ("neckline",),
    "strap": ("neckline", "sleeve"),
    "length": ("length",),
    "fit": ("fit",),
    "style": (),
}


def modified_families(instruction: str) -> set[str]:
    """Families the instruction asks to change (machine parse via the transparent lexicon)."""
    fams: set[str] = set()
    for t in edit_types(instruction):
        fams |= set(LEXICON_TO_FAMILIES.get(t, ()))
    return fams


def prompts(family: str, category: str) -> list[str]:
    f = FAMILIES[family]
    g = GARMENT_WORD[category]
    return [f["template"].format(value=v, garment=g) for v in f["values"]]


# ---------------------------------------------------------------------------- value parsing
# keyword -> (family, value index). Only explicit, unambiguous mentions; anything else is left to
# the holistic edit score. Ordinal families get a direction from comparatives (see `requested`).
_VALUE_KEYWORDS: dict[str, list[tuple[str, tuple[str, ...]]]] = {
    "color": [
        ("black", ("black",)), ("white", ("white",)), ("grey", ("grey", "gray")), ("red", ("red",)),
        ("pink", ("pink",)), ("orange", ("orange",)), ("yellow", ("yellow",)), ("green", ("green", "olive")),
        ("blue", ("blue", "turquoise", "aqua")), ("navy blue", ("navy",)), ("purple", ("purple", "violet", "lavender")),
        ("brown", ("brown", "tan", "khaki")), ("beige", ("beige", "cream", "nude", "ivory")),
        ("maroon", ("maroon", "burgundy")), ("teal", ("teal",)),
    ],
    "pattern": [
        ("solid plain", ("solid", "plain")), ("striped", ("stripe", "stripes", "striped")), ("plaid", ("plaid", "checkered", "checked")),
        ("polka dot", ("polka", "dots", "dotted")), ("floral print", ("floral", "flower", "flowers", "flowery")),
        ("animal print", ("leopard", "zebra", "animal", "cheetah", "snake")), ("geometric print", ("geometric",)),
        ("paisley", ("paisley",)), ("camouflage", ("camo", "camouflage")), ("tie-dye", ("tie-dye", "tie")),
    ],
    "graphic": [
        ("with a large graphic print", ("graphic", "graphics")), ("with text on it", ("text", "words", "writing", "letters", "lettering")),
        ("with a small logo", ("logo",)), ("with a cartoon character", ("cartoon", "character")),
        ("with a photo print", ("photo", "picture", "image")), ("without any graphic", ("plain",)),
    ],
    "material": [
        ("cotton", ("cotton",)), ("denim", ("denim", "jean", "jeans")), ("leather", ("leather",)), ("lace", ("lace", "lacy")),
        ("satin", ("satin", "silk", "silky", "shiny")), ("sequined", ("sequin", "sequins", "sequined", "sparkly", "glitter")),
        ("knit", ("knit", "knitted", "sweater")), ("sheer", ("sheer", "see-through", "transparent", "mesh")),
        ("velvet", ("velvet",)), ("chiffon", ("chiffon", "flowy")),
    ],
    "sleeve": [
        ("no sleeves", ("sleeveless", "tank", "strapless")), ("short sleeves", ()), ("elbow-length sleeves", ("elbow",)),
        ("three-quarter sleeves", ("three-quarter", "3/4")), ("long sleeves", ("long-sleeved", "long-sleeve")),
    ],
    "length": [
        ("cropped", ("crop", "cropped")), ("mini", ("mini",)), ("above-the-knee", ()), ("knee-length", ("knee",)),
        ("midi", ("midi",)), ("maxi", ("maxi",)), ("floor-length", ("floor", "gown")),
    ],
    "neckline": [
        ("a v-neck", ("v-neck", "vneck", "v")), ("a crew neck", ("crew", "round")), ("a scoop neck", ("scoop",)),
        ("a square neckline", ("square",)), ("a boat neck", ("boat",)), ("a halter neck", ("halter",)),
        ("an off-the-shoulder neckline", ("off-the-shoulder", "off-shoulder", "shoulders")), ("a turtleneck", ("turtleneck", "turtle")),
        ("a collar", ("collar", "collared", "button-down")), ("a hood", ("hood", "hooded", "hoodie")),
    ],
    "fit": [
        ("tight-fitting", ("tight", "tighter", "fitted", "form-fitting")), ("loose-fitting", ("loose", "looser", "baggy", "flowy")),
        ("a-line", ("a-line",)), ("fit and flare", ("flare", "flared")), ("bodycon", ("bodycon",)), ("oversized", ("oversized",)),
        ("straight-cut", ("straight",)),
    ],
}
ORDINAL = {"sleeve": ("longer", "shorter"), "length": ("longer", "shorter")}


def requested(instruction: str) -> dict[str, dict]:
    """Structured edit request per family: {"values": [value indices], "direction": +1/-1/0}.

    Explicit values come from keyword matches; for ordinal families (sleeve, length) comparatives
    give a direction ("longer" = +1 toward the last value). Sleeve vs garment length for
    comparatives is disambiguated by whether "sleeve" occurs in the same instruction.
    """
    import re

    text = instruction.lower()
    toks = re.findall(r"[a-z0-9/]+(?:-[a-z]+)*", text)
    tokset = set(toks)
    out: dict[str, dict] = {}
    for fam, entries in _VALUE_KEYWORDS.items():
        vals = []
        for i, (_, kws) in enumerate(entries):
            if any(k in tokset for k in kws):
                vals.append(i)
        if fam == "sleeve":
            if re.search(r"\bshort[- ]sleeve", text):
                vals.append(1)
            if re.search(r"\blong[- ]sleeve", text):
                vals.append(4)
        if fam == "neckline" and "v" in tokset and "v-neck" not in tokset and not re.search(r"\bv[- ]?neck", text):
            vals = [v for v in vals if v != 0]
        if vals:
            out.setdefault(fam, {"values": sorted(set(vals)), "direction": 0})
    has_sleeve = any(t.startswith("sleev") for t in toks)
    for word, sign in (("longer", 1), ("shorter", -1)):
        if word in tokset:
            fam = "sleeve" if has_sleeve and re.search(rf"{word}\s+sleev|sleeves?\s+(?:are|is)?\s*{word}", text) else "length"
            out.setdefault(fam, {"values": [], "direction": 0})["direction"] = sign
    return out

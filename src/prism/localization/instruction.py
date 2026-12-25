"""Instruction analysis: phrase splitting and rule-based edit-type tagging.

The edit-type tags are produced by a transparent keyword lexicon. They are MACHINE labels used
for (i) per-type result breakdowns (RQ2) and (ii) an optional lexicon-gated localisation prior.
They are never presented as human annotations.

Localisable types have a plausible garment-part region (sleeves, neckline, hem/length, straps,
waist, chest graphic). Global types (colour, pattern, material, style) change the whole garment,
so a spatial change mask is not meaningful for them -> confidence-aware fallback.
"""
from __future__ import annotations

import re

EDIT_LEXICON: dict[str, tuple[str, ...]] = {
    "color": (
        "color", "colour", "colored", "coloured", "darker", "lighter", "brighter", "black", "white", "red", "blue",
        "green", "yellow", "pink", "purple", "orange", "brown", "grey", "gray", "beige", "navy", "maroon",
        "silver", "gold", "golden", "tan", "teal", "turquoise", "cream", "khaki", "burgundy", "olive",
        "neon", "pastel", "multicolor", "multicolored", "multi-colored", "monochrome", "violet", "lavender",
        "coral", "mint", "peach", "magenta", "ivory", "nude", "aqua", "charcoal", "dark", "light", "bright",
    ),
    "pattern": (
        "pattern", "patterned", "print", "printed", "floral", "flower", "flowers", "stripe", "stripes",
        "striped", "plaid", "polka", "dots", "dotted", "checkered", "checked", "animal", "leopard", "zebra",
        "camo", "camouflage", "paisley", "tie-dye", "geometric", "solid", "plain",
    ),
    "graphic": (
        "graphic", "logo", "text", "words", "writing", "letters", "lettering", "picture", "image", "design",
        "character", "cartoon", "slogan", "skull", "face", "photo", "emblem", "number", "numbers",
    ),
    "material": (
        "shiny", "sheer", "lace", "lacy", "leather", "denim", "silk", "satin", "cotton", "velvet", "sequin",
        "sequins", "sequined", "sparkly", "glitter", "metallic", "mesh", "knit", "knitted", "chiffon",
        "fabric", "material", "texture", "fuzzy", "fur", "wool", "transparent", "see-through", "ruffle",
        "ruffles", "ruffled", "pleated", "pleats",
    ),
    "sleeve": ("sleeve", "sleeves", "sleeved", "sleeveless", "arms", "arm", "cap-sleeve", "long-sleeved", "short-sleeved"),
    "neckline": (
        "neck", "neckline", "collar", "collared", "collarless", "v-neck", "vneck", "crew", "scoop", "turtleneck",
        "halter", "neckline", "hood", "hooded", "hoodie", "button-down", "buttons", "buttoned", "zipper", "zip",
        "strapless", "off-shoulder", "shoulder", "shoulders", "cowl",
    ),
    "strap": ("strap", "straps", "strappy", "spaghetti", "tank", "racerback", "one-shoulder"),
    "length": ("longer", "shorter", "length", "long", "short", "mini", "maxi", "midi", "knee", "ankle", "floor", "cropped", "crop", "hem"),
    "fit": (
        "tighter", "looser", "loose", "tight", "fitted", "flowy", "flowing", "baggy", "slim", "fit", "flare",
        "flared", "bodycon", "a-line", "wider", "fuller", "form-fitting", "oversized", "waist", "belt", "belted",
    ),
    "style": (
        "casual", "formal", "elegant", "sexy", "sexier", "dressy", "fancy", "simple", "simpler", "modern",
        "vintage", "retro", "sporty", "cute", "feminine", "masculine", "style", "styled",
        "revealing", "conservative", "professional", "party", "summer", "summery", "winter", "minimalist",
        "classy", "trendy", "girly", "edgy", "boho", "bohemian", "hawaiian", "western", "preppy",
    ),
}
# Prefix stems catch inflections and common misspellings in crowd-sourced captions
# (e.g. "colourfull", "patern", "shinier", "sleve"). Applied in addition to exact words.
EDIT_STEMS: dict[str, tuple[str, ...]] = {
    "color": ("colo", "colou", "darke", "lighte", "bright"),
    "pattern": ("patter", "patern", "print", "flor", "stripe", "strip", "plaid", "polka", "check"),
    "graphic": ("graphic", "logo", "letter", "word", "pictur", "cartoon", "slogan"),
    "material": ("shin", "sheer", "lac", "leath", "sequin", "sparkl", "glitt", "metal", "ruffl", "pleat", "satin", "silk", "velv"),
    "sleeve": ("sleev", "slee", "sleve"),
    "neckline": ("neck", "collar", "hood", "button", "zip", "shoulder"),
    "strap": ("strap", "spaghett"),
    "length": ("longer", "shorter", "length", "lenght", "crop"),
    "fit": ("tight", "loose", "fitt", "flar", "flow", "bagg", "belt", "waist"),
    "style": ("casual", "formal", "eleg", "sex", "dressy", "fanc", "modern", "vintag", "retro", "sport", "cute", "femin"),
}
LOCALIZABLE_TYPES = ("sleeve", "neckline", "strap", "length", "graphic")
GLOBAL_TYPES = ("color", "pattern", "material", "style", "fit")

_SPLIT = re.compile(r"\s*(?:,|;|\band\b|\bbut\b|\bwith\b|\balso\b|\bplus\b)\s*")
_STOP_PREFIX = re.compile(r"^(?:is|are|has|have|it|it's|its|be|a|an|the|more|less|much|very|and|with|in|of|to|make|made)\s+", re.I)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z]+(?:-[a-z]+)*", text.lower())


def split_phrases(instruction: str, min_len: int = 2) -> list[str]:
    """Split a relative caption into short attribute phrases (used as localisation queries)."""
    parts = [p.strip(" .?!") for p in _SPLIT.split(instruction.lower()) if p and p.strip(" .?!")]
    out = []
    for p in parts:
        q = p
        for _ in range(3):
            q2 = _STOP_PREFIX.sub("", q)
            if q2 == q:
                break
            q = q2
        if len(q) >= min_len:
            out.append(q)
    return out or [instruction.lower().strip()]


def edit_types(text: str) -> set[str]:
    toks = set(tokenize(text))
    out = {t for t, words in EDIT_LEXICON.items() if toks & set(words)}
    for t, stems in EDIT_STEMS.items():
        if t not in out and any(tok.startswith(st) for tok in toks for st in stems):
            out.add(t)
    return out


def primary_edit_class(text: str) -> str:
    """Coarse class for per-type analysis: 'localized-only', 'global-only', 'mixed', 'other'."""
    ts = edit_types(text)
    loc = bool(ts & set(LOCALIZABLE_TYPES))
    glo = bool(ts & set(GLOBAL_TYPES) - {"style"}) or ("style" in ts and not loc and len(ts) == 1)
    if loc and not glo:
        return "localized-only"
    if glo and not loc:
        return "global-only"
    if loc and glo:
        return "mixed"
    return "other"


def phrase_is_localizable(phrase: str) -> bool:
    return bool(edit_types(phrase) & set(LOCALIZABLE_TYPES))

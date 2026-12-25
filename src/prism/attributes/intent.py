"""Round III instruction parser: structured intent with required / prohibited / comparative /
explicitly preserved requirements (rule-based, deterministic, no LLM).

Why a new parser: the v2 parser (`ontology.requested`) treats every keyword hit as a POSITIVE request
("not purple" -> purple requested; "no graphic" -> large graphic requested; "bow tie" -> tie-dye) and
has no lightness/colourfulness/fit comparatives ("darker" was ignored). See EXPERIMENTS E-R3-2.

Representation (an `Intent`):
  atoms: list[Atom]
    kind="value":   family in ontology.FAMILIES, `values` = value indices (OR-alternatives),
                    polarity +1 (required) / -1 (prohibited); comparative=True for "more/less <value>"
                    (direction +1 / -1, p(value) should increase / decrease relative to the reference).
    kind="ordinal": family "sleeve" / "length", comparative direction +1 (longer) / -1 (shorter).
    kind="scalar":  pseudo-attribute in SCALARS (lightness, colorfulness, tightness, exposure, formality),
                    comparative direction +1 / -1 ("darker" = lightness -1).
  mentioned:  ontology families the instruction refers to (atoms + v2 edit-type lexicon)
  preserved:  families explicitly asked to stay ("same colour", "keep the neckline")
  generic_preserve: "same/similar ... but X" without a family
  conflicts:  atoms dropped because the two captions contradict each other ("is blue" + "not blue")
Scope rules: the instruction is split into clauses at , ; and but with also plus while. Inside a
clause a negation cue (not, no, without, n't, never, none, minus, free-of) negates every value mention
AFTER it; "X instead of / rather than / in place of Y" negates Y and keeps X; "not as X" / "less X" is a
negative comparative. This is deliberately simple and is evaluated on a labelled diagnostic set.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from prism.attributes.ontology import FAMILIES, FAMILY_NAMES, modified_families

FI = {f: {v: i for i, v in enumerate(FAMILIES[f]["values"])} for f in FAMILY_NAMES}

# Pseudo-attributes scored by a pair of CLIP prompts (positive pole first) or by image measurements.
SCALARS: dict[str, tuple[str, str]] = {
    "lightness": ("a photo of a light-colored {garment}", "a photo of a dark-colored {garment}"),
    "colorfulness": ("a photo of a colorful {garment}", "a photo of a {garment} in a single muted color"),
    "tightness": ("a photo of a tight-fitting {garment}", "a photo of a loose-fitting {garment}"),
    "exposure": ("a photo of a revealing {garment}", "a photo of a modest {garment} that covers the body"),
    "formality": ("a photo of a formal {garment}", "a photo of a casual {garment}"),
}
# Round III: value prompts that were themselves negated in the v2 ontology are rewritten affirmatively
# (CLIP does not represent negation: "a dress with no sleeves" retrieves sleeved dresses; devA check
# E-R3-3: target-vs-gallery AUC for "no sleeves" requests 0.681 -> 0.746). v2 caches keep the old prompts.
V3_PROMPT_OVERRIDES: dict[tuple[str, str], str] = {
    ("sleeve", "no sleeves"): "a photo of a sleeveless {garment}",
    ("graphic", "without any graphic"): "a photo of a plain {garment}",
}


def v3_prompts(family: str, category: str) -> list[str]:
    from prism.attributes.ontology import GARMENT_WORD, prompts

    out = prompts(family, category)
    for i, v in enumerate(FAMILIES[family]["values"]):
        if (family, v) in V3_PROMPT_OVERRIDES:
            out[i] = V3_PROMPT_OVERRIDES[(family, v)].format(garment=GARMENT_WORD[category])
    return out


SCALAR_FAMILY = {"lightness": "color", "colorfulness": "color", "tightness": "fit", "exposure": None, "formality": None}


@dataclass(frozen=True)
class Atom:
    kind: str  # "value" | "ordinal" | "scalar"
    family: str  # ontology family or scalar name
    values: tuple[int, ...] = ()
    polarity: int = 1  # value atoms: +1 required, -1 prohibited
    comparative: bool = False
    direction: int = 0  # comparative direction (+1 more / longer / lighter, -1 less / shorter / darker)
    conf: float = 1.0
    text: str = ""

    def key(self) -> str:
        """Canonical string used for evaluation against labelled atoms."""
        if self.kind == "value":
            vals = "|".join(sorted(FAMILIES[self.family]["values"][v] for v in self.values))
            if self.comparative:
                return f"cmp:{self.family}:{vals}:{self.direction:+d}"
            return f"{'+' if self.polarity > 0 else '-'}{self.family}:{vals}"
        return f"cmp:{self.family}:{self.direction:+d}"


@dataclass
class Intent:
    text: str
    atoms: list[Atom] = field(default_factory=list)
    mentioned: set[str] = field(default_factory=set)
    preserved: set[str] = field(default_factory=set)
    generic_preserve: bool = False
    conflicts: list[str] = field(default_factory=list)
    negation_cue: bool = False

    @property
    def required(self) -> list[Atom]:
        return [a for a in self.atoms if a.kind == "value" and not a.comparative and a.polarity > 0]

    @property
    def prohibited(self) -> list[Atom]:
        return [a for a in self.atoms if a.kind == "value" and not a.comparative and a.polarity < 0]

    @property
    def comparatives(self) -> list[Atom]:
        return [a for a in self.atoms if a.comparative or a.kind in ("ordinal", "scalar")]

    def keys(self) -> set[str]:
        return {a.key() for a in self.atoms} | {f"keep:{f}" for f in self.preserved}


# ---------------------------------------------------------------------------- lexicons
def _v(fam: str, *names: str) -> tuple[int, ...]:
    return tuple(FI[fam][n] for n in names)


# word (single token, after normalisation) -> (family, value indices). Multi-word patterns are in _PHRASES.
_WORDS: dict[str, tuple[str, tuple[int, ...]]] = {}
for _fam, _entries in {
    "color": {
        "black": ("black",), "white": ("white",), "grey": ("grey",), "gray": ("grey",), "red": ("red",), "pink": ("pink",),
        "orange": ("orange",), "yellow": ("yellow",), "green": ("green",), "olive": ("green",), "blue": ("blue",),
        "turquoise": ("blue", "teal"), "aqua": ("blue", "teal"), "navy": ("navy blue",), "purple": ("purple",), "violet": ("purple",),
        "lavender": ("purple",), "brown": ("brown",), "tan": ("brown", "beige"), "khaki": ("brown", "beige"), "beige": ("beige",),
        "cream": ("beige", "white"), "nude": ("beige",), "ivory": ("beige", "white"), "maroon": ("maroon",), "burgundy": ("maroon",),
        "teal": ("teal",), "magenta": ("pink", "purple"), "coral": ("orange", "pink"), "peach": ("orange", "pink"),
        "mint": ("green",), "charcoal": ("grey",),
    },
    "pattern": {
        "solid": ("solid plain",), "plain": ("solid plain",), "stripe": ("striped",), "stripes": ("striped",), "striped": ("striped",),
        "stripped": ("striped",), "stripy": ("striped",), "plaid": ("plaid",), "checkered": ("plaid",), "checked": ("plaid",),
        "tartan": ("plaid",), "gingham": ("plaid",), "polka": ("polka dot",), "dots": ("polka dot",), "dotted": ("polka dot",),
        "floral": ("floral print",), "flower": ("floral print",), "flowers": ("floral print",), "flowery": ("floral print",),
        "leopard": ("animal print",), "zebra": ("animal print",), "cheetah": ("animal print",), "snakeskin": ("animal print",),
        "geometric": ("geometric print",), "paisley": ("paisley",), "camo": ("camouflage",), "camouflage": ("camouflage",),
        "tie-dye": ("tie-dye",), "tie-dyed": ("tie-dye",),
    },
    "graphic": {
        "graphic": ("with a large graphic print",), "graphics": ("with a large graphic print",), "picture": ("with a large graphic print",),
        "image": ("with a large graphic print",), "photo": ("with a photo print",), "text": ("with text on it",),
        "words": ("with text on it",), "writing": ("with text on it",), "letters": ("with text on it",), "lettering": ("with text on it",),
        "slogan": ("with text on it",), "logo": ("with a small logo",), "logos": ("with a small logo",), "cartoon": ("with a cartoon character",),
        "character": ("with a cartoon character",), "characters": ("with a cartoon character",),
    },
    "material": {
        "cotton": ("cotton",), "denim": ("denim",), "jean": ("denim",), "jeans": ("denim",), "leather": ("leather",), "lace": ("lace",),
        "lacy": ("lace",), "satin": ("satin",), "silk": ("satin",), "silky": ("satin",), "shiny": ("satin", "sequined"),
        "sequin": ("sequined",), "sequins": ("sequined",), "sequined": ("sequined",), "sparkly": ("sequined",), "glitter": ("sequined",),
        "glittery": ("sequined",), "knit": ("knit",), "knitted": ("knit",), "sweater": ("knit",), "sheer": ("sheer",),
        "see-through": ("sheer",), "transparent": ("sheer",), "mesh": ("sheer",), "velvet": ("velvet",), "chiffon": ("chiffon",),
    },
    "sleeve": {
        "sleeveless": ("no sleeves",), "tank": ("no sleeves",), "strapless": ("no sleeves",), "strappy": ("no sleeves",),
        "spaghetti": ("no sleeves",), "elbow": ("elbow-length sleeves",),
        "three-quarter": ("three-quarter sleeves",), "3/4": ("three-quarter sleeves",), "long-sleeved": ("long sleeves",),
        "long-sleeve": ("long sleeves",), "short-sleeved": ("short sleeves",), "short-sleeve": ("short sleeves",),
    },
    "length": {
        "crop": ("cropped",), "cropped": ("cropped",), "mini": ("mini",), "knee-length": ("knee-length",), "midi": ("midi",),
        "maxi": ("maxi",), "floor-length": ("floor-length",), "gown": ("floor-length", "maxi"),
    },
    "neckline": {
        "v-neck": ("a v-neck",), "vneck": ("a v-neck",), "scoop": ("a scoop neck",), "halter": ("a halter neck",),
        "off-the-shoulder": ("an off-the-shoulder neckline",), "off-shoulder": ("an off-the-shoulder neckline",),
        "turtleneck": ("a turtleneck",), "collar": ("a collar",), "collared": ("a collar",), "button-down": ("a collar",),
        "hood": ("a hood",), "hooded": ("a hood",), "hoodie": ("a hood",), "crew": ("a crew neck",),
    },
    "fit": {
        "bodycon": ("bodycon",), "a-line": ("a-line",), "oversized": ("oversized",), "flared": ("fit and flare",),
        "fitted": ("tight-fitting",), "tight": ("tight-fitting",), "loose": ("loose-fitting",), "baggy": ("loose-fitting",),
        "flowy": ("loose-fitting",),
    },
}.items():
    for _w, _names in _entries.items():
        _WORDS[_w] = (_fam, _v(_fam, *_names))

# regex phrases on the normalised clause text -> (family, values)
_PHRASES: list[tuple[re.Pattern, str, tuple[int, ...]]] = [
    (re.compile(r"\bv[ -]?neck"), "neckline", _v("neckline", "a v-neck")),
    (re.compile(r"\bround(?:ed)?[ -]?(?:neck|neckline|collar)"), "neckline", _v("neckline", "a crew neck")),
    (re.compile(r"\bbutton[ -]?(?:down|up)"), "neckline", _v("neckline", "a collar")),
    (re.compile(r"\b(?:one|single|1) colou?r\b|\bsolid colou?r"), "pattern", _v("pattern", "solid plain")),
    (re.compile(r"\bnavy[ -]?blue\b"), "color", _v("color", "navy blue")),
    (re.compile(r"\b(?:dark|deep)(?:er)? blue\b"), "color", _v("color", "blue", "navy blue")),
    (re.compile(r"\b(?:says|saying|reads)\b"), "graphic", _v("graphic", "with text on it")),
    (re.compile(r"\bsquare[ -]?(?:neck|neckline)"), "neckline", _v("neckline", "a square neckline")),
    (re.compile(r"\bboat[ -]?(?:neck|neckline)"), "neckline", _v("neckline", "a boat neck")),
    (re.compile(r"\boff (?:the )?shoulders?\b"), "neckline", _v("neckline", "an off-the-shoulder neckline")),
    (re.compile(r"\bturtle[ -]?neck"), "neckline", _v("neckline", "a turtleneck")),
    (re.compile(r"\bpolka[ -]?dots?"), "pattern", _v("pattern", "polka dot")),
    (re.compile(r"\btie[ -]?dye"), "pattern", _v("pattern", "tie-dye")),
    (re.compile(r"\banimal print"), "pattern", _v("pattern", "animal print")),
    (re.compile(r"\bshort[ -]?sleeve"), "sleeve", _v("sleeve", "short sleeves")),
    (re.compile(r"\blong[ -]?sleeve"), "sleeve", _v("sleeve", "long sleeves")),
    (re.compile(r"\bcap[ -]?sleeve"), "sleeve", _v("sleeve", "short sleeves")),
    (re.compile(r"\bthree[ -]quarter"), "sleeve", _v("sleeve", "three-quarter sleeves")),
    (re.compile(r"\bknee[ -]?length|\bto the knee|\bknee high"), "length", _v("length", "knee-length")),
    (re.compile(r"\bfloor[ -]?length|\bankle[ -]?length"), "length", _v("length", "floor-length", "maxi")),
    (re.compile(r"\bform[ -]?fitting"), "fit", _v("fit", "tight-fitting")),
    (re.compile(r"\bfit and flare|\bfit-and-flare"), "fit", _v("fit", "fit and flare")),
]
# words that only make sense for a family but carry no value (used for generic negation and preservation)
_FAMILY_NOUNS: dict[str, str] = {
    "color": "color", "colors": "color", "colour": "color", "colours": "color", "colored": "color", "coloured": "color",
    "shade": "color", "hue": "color",
    "pattern": "pattern", "patterns": "pattern", "patterned": "pattern", "print": "pattern", "prints": "pattern", "printed": "pattern",
    "design": "graphic", "designs": "graphic", "graphic": "graphic", "graphics": "graphic", "logo": "graphic", "logos": "graphic",
    "embellishment": "graphic", "embellishments": "graphic", "decoration": "graphic", "decorations": "graphic",
    "material": "material", "fabric": "material", "texture": "material",
    "sleeve": "sleeve", "sleeves": "sleeve", "sleeved": "sleeve", "arms": "sleeve",
    "length": "length", "hem": "length", "hemline": "length",
    "neckline": "neckline", "neck": "neckline", "collar": "neckline", "collars": "neckline",
    "fit": "fit", "shape": "fit", "cut": "fit", "silhouette": "fit",
}
# negated generic family noun -> required "absence" value
_ABSENCE = {"pattern": ("pattern", _v("pattern", "solid plain")), "graphic": ("graphic", _v("graphic", "without any graphic")),
            "sleeve": ("sleeve", _v("sleeve", "no sleeves"))}

_SCALAR_WORDS: dict[str, tuple[str, int]] = {
    "darker": ("lightness", -1), "lighter": ("lightness", 1), "paler": ("lightness", 1), "deeper": ("lightness", -1),
    "brighter": ("colorfulness", 1), "colorful": ("colorfulness", 1), "colourful": ("colorful", 1), "colorfull": ("colorfulness", 1),
    "vibrant": ("colorfulness", 1), "bolder": ("colorfulness", 1), "multicolored": ("colorfulness", 1), "multicolor": ("colorfulness", 1),
    "multi-colored": ("colorfulness", 1), "duller": ("colorfulness", -1), "muted": ("colorfulness", -1),
    "tighter": ("tightness", 1), "slimmer": ("tightness", 1), "looser": ("tightness", -1), "baggier": ("tightness", -1),
    "flowier": ("tightness", -1), "sexier": ("exposure", 1), "skimpier": ("exposure", 1), "revealing": ("exposure", 1),
    "dressier": ("formality", 1), "fancier": ("formality", 1), "classier": ("formality", 1), "sportier": ("formality", -1),
}
_SCALAR_WORDS["colourful"] = ("colorfulness", 1)
# adjectives that take "more"/"less" ("more formal" = formality +1, "less formal" = -1)
_SCALAR_ADJ: dict[str, tuple[str, int]] = {
    "dark": ("lightness", -1), "light": ("lightness", 1), "bright": ("colorfulness", 1), "colorful": ("colorfulness", 1),
    "colourful": ("colorfulness", 1), "vibrant": ("colorfulness", 1), "bold": ("colorfulness", 1), "muted": ("colorfulness", -1),
    "tight": ("tightness", 1),
    "fitted": ("tightness", 1), "form-fitting": ("tightness", 1), "loose": ("tightness", -1), "flowy": ("tightness", -1),
    "revealing": ("exposure", 1), "sexy": ("exposure", 1), "skin": ("exposure", 1), "conservative": ("exposure", -1),
    "modest": ("exposure", -1), "covered": ("exposure", -1), "formal": ("formality", 1), "dressy": ("formality", 1),
    "elegant": ("formality", 1), "fancy": ("formality", 1), "professional": ("formality", 1), "classy": ("formality", 1),
    "casual": ("formality", -1), "sporty": ("formality", -1),
}
_COLOR_ER = {"redder": "red", "bluer": "blue", "greener": "green", "pinker": "pink", "whiter": "white", "blacker": "black",
             "yellower": "yellow", "grayer": "grey", "browner": "brown"}
_SIZE_ER = {"smaller": -1, "bigger": 1, "larger": 1, "fewer": -1}
_SCALAR_PHRASES: list[tuple[re.Pattern, str, int]] = [
    (re.compile(r"\b(?:higher|closed|more closed|high) (?:neck|neckline|cut)"), "exposure", -1),
    (re.compile(r"\b(?:lower|deeper|low|plunging) (?:neck|neckline|cut)|\blow[ -]cut\b"), "exposure", 1),
    (re.compile(r"\blight[ -]?colou?r(?:ed|s)?\b|\blight in colou?r"), "lightness", 1),
    (re.compile(r"\bdark[ -]?colou?r(?:ed|s)?\b|\bdark in colou?r"), "lightness", -1),
]
# accent colours: colour words that describe writing / a logo / trim, not the garment ("red writing")
_ACCENT = re.compile(r"\b((?:[a-z]+)(?:\s*(?:and|&|,)\s*[a-z]+)*)\s+(?:writing|text|words|letters|lettering|logo|logos|graphic|graphics|"
                     r"design|designs|image|images|belt|trim|buttons|button|font)\b")
_NEG_CUES = {"not", "no", "without", "never", "none", "minus", "lacks", "lacking", "isnt", "doesnt", "dont", "non", "nothing"}
_CLAUSE_SPLIT = re.compile(r"\s*(?:,|;|\.|\band\b|\bbut\b|\bwith\b(?!out)|\balso\b|\bplus\b|\bwhile\b|\bthough\b)\s*")
_SWAP = re.compile(r"\b(?:instead of|rather than|in place of|as opposed to)\b")
_PRESERVE = re.compile(r"\b(?:same|similar|keep|keeps|kept|retain|retains|maintain|maintains|unchanged|identical)\b")
_TYPO = {"sleaves": "sleeves", "sleves": "sleeves", "sleve": "sleeve", "colour": "color", "coloured": "colored",
         "lenght": "length", "patern": "pattern", "stripped": "striped", "isn't": "isnt", "doesn't": "doesnt", "don't": "dont",
         "t-shirt": "tshirt", "grey": "gray", "sleevs": "sleeves", "sleevless": "sleeveless", "lacey": "lacy",
         "neck line": "neckline", "colllar": "collar", "multi color": "multicolor", "multi colored": "multicolored",
         "multi colors": "multicolor", "multiple colors": "multicolor", "many colors": "multicolor"}


def _normalise(text: str) -> str:
    t = text.lower().replace("’", "'")
    t = re.sub(r"\bt[ -]shirt", "tshirt", t)
    t = re.sub(r"\bnon[- ]", "non ", t)
    for a, b in _TYPO.items():
        t = re.sub(rf"\b{re.escape(a)}\b", b, t)
    return t


def _tokens(clause: str) -> list[str]:
    return re.findall(r"[a-z0-9/]+(?:-[a-z0-9]+)*", clause)


def _clause_atoms(clause: str) -> tuple[list[Atom], set[str], bool]:
    """Atoms of one clause, the families mentioned generically, and whether a preservation cue applies."""
    atoms: list[Atom] = []
    fams: set[str] = set()
    if not clause:
        return atoms, fams, False
    # "X instead of Y": everything after the swap marker is negated
    m = _SWAP.search(clause)
    swap_at = m.start() if m else None
    toks = _tokens(clause)
    # character offsets of tokens to compare with the swap marker
    offs, pos = [], 0
    for tk in toks:
        j = clause.find(tk, pos)
        offs.append(j)
        pos = j + len(tk)
    neg_from, neg_to = None, len(toks)
    for i, tk in enumerate(toks):
        if tk in _NEG_CUES and neg_from is None:
            # "not as X" / "not so X" is a negative comparative, handled below
            if tk == "not" and i + 1 < len(toks) and toks[i + 1] in ("as", "so"):
                continue
            neg_from = i
            # the scope ends at a new predicate after at least one negated token (run-on captions)
            for j in range(i + 2, len(toks)):
                if toks[j] in ("is", "it", "its", "has", "are", "and"):
                    neg_to = j
                    break
    accent: set[int] = set()
    for mm in _ACCENT.finditer(clause):
        for k, o in enumerate(offs):
            if mm.start(1) <= o < mm.end(1) and _WORDS.get(toks[k], ("",))[0] == "color":
                accent.add(k)
    preserve = bool(_PRESERVE.search(clause))

    def polarity(i: int) -> int:
        if swap_at is not None and offs[i] > swap_at:
            return -1
        if neg_from is not None and neg_from < i < neg_to:
            return -1
        return 1

    used: set[int] = set()
    # comparatives: "more/less X", "not as X", "-er" words
    for i, tk in enumerate(toks):
        if i in used:
            continue
        if tk in ("more", "less", "fewer") or (tk in ("as", "so") and i > 0 and toks[i - 1] == "not"):
            sign = 1 if tk == "more" else -1
            if i + 1 < len(toks):
                nx = toks[i + 1]
                if nx in _SCALAR_ADJ:
                    s, d = _SCALAR_ADJ[nx]
                    atoms.append(Atom("scalar", s, comparative=True, direction=sign * d, text=f"{tk} {nx}"))
                    used.add(i + 1)
                elif nx in _WORDS:
                    fam, vals = _WORDS[nx]
                    atoms.append(Atom("value", fam, vals, comparative=True, direction=sign, text=f"{tk} {nx}"))
                    used.add(i + 1)
                elif _FAMILY_NOUNS.get(nx) in _ABSENCE:  # "less print" = more solid
                    fam, vals = _ABSENCE[_FAMILY_NOUNS[nx]]
                    atoms.append(Atom("value", fam, vals, comparative=True, direction=-sign, text=f"{tk} {nx}"))
                    used.add(i + 1)
                    fams.add(fam)
        elif tk in _SCALAR_WORDS:
            s, d = _SCALAR_WORDS[tk]
            pol = polarity(i)
            atoms.append(Atom("scalar", s, comparative=True, direction=d * pol, text=tk))
            used.add(i)
        elif tk in _COLOR_ER:
            atoms.append(Atom("value", "color", _v("color", _COLOR_ER[tk]), comparative=True, direction=polarity(i), text=tk))
            used.add(i)
        elif tk in _SIZE_ER and i + 1 < len(toks) and toks[i + 1] in _WORDS and _WORDS[toks[i + 1]][0] == "graphic":
            fam, vals = _WORDS[toks[i + 1]]
            atoms.append(Atom("value", fam, vals, comparative=True, direction=_SIZE_ER[tk], text=f"{tk} {toks[i + 1]}"))
            used.update((i, i + 1))
        elif tk in ("longer", "shorter"):
            d = 1 if tk == "longer" else -1
            fam = "sleeve" if any(t.startswith("sleeve") or t == "arms" for t in toks) else "length"
            atoms.append(Atom("ordinal", fam, comparative=True, direction=d * polarity(i), text=tk))
            used.add(i)
    for rx, sc, d in _SCALAR_PHRASES:
        for mm in rx.finditer(clause):
            ti = next((k for k, o in enumerate(offs) if o >= mm.start()), len(toks) - 1)
            atoms.append(Atom("scalar", sc, comparative=True, direction=d * polarity(ti), text=mm.group(0)))
            for k, o in enumerate(offs):
                if mm.start() <= o < mm.end():
                    used.add(k)
    # multi-word phrases
    for rx, fam, vals in _PHRASES:
        for mm in rx.finditer(clause):
            ti = next((k for k, o in enumerate(offs) if o >= mm.start()), len(toks) - 1)
            atoms.append(Atom("value", fam, vals, polarity=polarity(ti), text=mm.group(0)))
            for k, o in enumerate(offs):
                if mm.start() <= o < mm.end():
                    used.add(k)
    # single value words
    for i, tk in enumerate(toks):
        if i in used or i in accent:
            continue
        if tk in _WORDS:
            fam, vals = _WORDS[tk]
            if fam == "graphic" and tk in ("picture", "image", "photo") and polarity(i) < 0:
                fam, vals = _ABSENCE["graphic"]
                atoms.append(Atom("value", fam, vals, polarity=1, text=f"no {tk}"))
                continue
            p = polarity(i)
            if p < 0 and fam in ("graphic",) and tk in ("graphic", "graphics"):
                fam, vals = _ABSENCE["graphic"]
                atoms.append(Atom("value", fam, vals, polarity=1, text=f"no {tk}"))
                continue
            if p < 0 and fam == "pattern" and tk in ("solid", "plain"):
                continue  # "not plain" is too vague to turn into a value
            atoms.append(Atom("value", fam, vals, polarity=p, text=tk))
        elif tk in _FAMILY_NOUNS:
            fam = _FAMILY_NOUNS[tk]
            fams.add(fam)
            if polarity(i) < 0 and fam in _ABSENCE and not any(a.family == fam for a in atoms):
                f2, vals = _ABSENCE[fam]
                atoms.append(Atom("value", f2, vals, polarity=1, text=f"no {tk}"))
    return atoms, fams, preserve


def parse_intent(instruction: str) -> Intent:
    text = _normalise(instruction)
    it = Intent(text=instruction)
    it.negation_cue = bool(re.search(r"\b(?:not|no|without|never|none|isnt|doesnt|dont|non)\b|instead of|rather than", text))
    # accent colours are removed before clause splitting ("white and red writing" spans an "and")
    def _blank(mm):
        g = mm.group(1)
        g2 = " ".join("accent" if _WORDS.get(w, ("",))[0] == "color" else w for w in g.split(" "))
        return mm.group(0).replace(g, g2, 1)
    text = _ACCENT.sub(_blank, text)
    raw: list[Atom] = []
    for clause in _CLAUSE_SPLIT.split(text):
        atoms, fams, preserve = _clause_atoms(clause.strip())
        if preserve:
            keep = {a.family for a in atoms if a.kind == "value"} | {SCALAR_FAMILY.get(a.family) or a.family for a in atoms if a.kind != "value"}
            keep |= fams
            keep = {f for f in keep if f in FAMILIES}
            if keep:
                it.preserved |= keep
                continue  # "same colour", "same blue" -> preservation, not a change
            it.generic_preserve = True
            continue
        raw.extend(atoms)
        it.mentioned |= fams
    # resolve contradictions across clauses / captions: identical value with opposite polarity, or opposite comparatives
    final: list[Atom] = []
    for a in raw:
        clash = [b for b in raw if b is not a and b.kind == a.kind and b.family == a.family and (
            (a.kind == "value" and not a.comparative and not b.comparative and set(a.values) & set(b.values) and a.polarity != b.polarity)
            or (a.comparative and b.comparative and a.values == b.values and a.direction == -b.direction))]
        if clash:
            it.conflicts.append(a.key())
            continue
        if a.key() not in {b.key() for b in final}:
            final.append(a)
    # merge required values of one family into one OR-atom (two captions often name alternatives: "red", "burgundy")
    merged: list[Atom] = []
    req: dict[str, list[Atom]] = {}
    for a in final:
        if a.kind == "value" and not a.comparative and a.polarity > 0:
            req.setdefault(a.family, []).append(a)
        else:
            merged.append(a)
    for fam, lst in req.items():
        vals = tuple(sorted({v for a in lst for v in a.values}))
        merged.append(Atom("value", fam, vals, polarity=1, text=" / ".join(a.text for a in lst)))
    it.atoms = merged
    for a in it.atoms:
        if a.kind in ("value", "ordinal"):
            it.mentioned.add(a.family)
        elif SCALAR_FAMILY.get(a.family):
            it.mentioned.add(SCALAR_FAMILY[a.family])
    it.mentioned |= modified_families(instruction)
    it.preserved -= {a.family for a in it.atoms if a.kind != "scalar"}
    return it


def v2_keys(instruction: str) -> set[str]:
    """The Round II parser's output in the same atom vocabulary (all values positive)."""
    from prism.attributes.ontology import requested

    out = set()
    for f, d in requested(instruction).items():
        if d["values"]:
            out.add(f"+{f}:" + "|".join(sorted(FAMILIES[f]["values"][v] for v in d["values"])))
        if d["direction"]:
            out.add(f"cmp:{f}:{d['direction']:+d}")
    return out

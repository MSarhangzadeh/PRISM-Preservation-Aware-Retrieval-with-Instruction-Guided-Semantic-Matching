#!/usr/bin/env python
"""Real retrieval examples for the CS533 interim report (no new experiment; frozen systems, cached devC pools).

Recomputes, on the identical Stage I v2 top-100 pools of devC, the ranked lists of
  * global CLIP-DINOv2 fusion on the same pool   (Round II frozen weights: s1 + 0.2 z(DINOv2 CLS))
  * PRISM v2 (frozen)                            * PRISM v3 (frozen, configs/prism_v3_frozen.json)
for
  (a) the four qualitative examples, taken from the rule-based draw of scripts/qualitative_v3.py (seed 0; buckets
      negation_fix / v3_fix / v3_hurt), and
  (b) one architecture-figure example chosen by a fixed rule (seed 0). Rules are tried in order and the first with an
      eligible query is used (the manifest records which):
        R1 >=1 prohibited AND >=1 comparative requirement, PRISM v3 target rank <= 3, Stage I v2 rank > 10,
           reference not in PRISM v3's top 3;
        R2 >=1 prohibited OR comparative requirement and >=2 requirements in total, same rank conditions;
        R3 as R2 without the reference condition.
Writes square thumbnails to reports/interim/figures/{qual,arch}/ and a provenance manifest
outputs/results/interim_report_examples.json.  Usage: PRISM_DEVICE=cpu python scripts/report_interim_assets.py
"""
from __future__ import annotations

import json
import os
import random
import sys

os.environ.setdefault("PRISM_DEVICE", "cpu")
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from prism.attributes.ontology import FAMILY_NAMES  # noqa: E402
from prism.datasets.splits import build_all_splits  # noqa: E402
from prism.evaluation.harness import load_config  # noqa: E402
from prism.utils import PROJECT_ROOT, save_json  # noqa: E402

from r3_study import CATS, Method, build  # noqa: E402

SPLIT = "devC"
QUAL = [("shirt", 696, "negation"), ("toptee", 1191, "multiple requirements"), ("toptee", 1431, "comparative + negation"),
        ("dress", 1298, "failure")]
OUT = PROJECT_ROOT / "reports" / "interim" / "figures"
NAMES = {"lightness": ("lighter", "darker"), "colorfulness": ("more colourful", "less colourful"), "sleeve": ("longer sleeves", "shorter sleeves"),
         "length": ("longer", "shorter"), "tightness": ("tighter", "looser"), "exposure": ("more revealing", "more modest"),
         "formality": ("more formal", "more casual")}


def readable(it) -> dict:
    """Human-readable requirement lists from a parsed intent."""
    from prism.attributes.ontology import FAMILIES
    req, pro, cmp = [], [], []
    for a in it.atoms:
        if a.kind == "value" and not a.comparative:
            vals = " / ".join(FAMILIES[a.family]["values"][v] for v in a.values)
            (req if a.polarity > 0 else pro).append(vals)
        elif a.kind == "value":
            vals = " / ".join(FAMILIES[a.family]["values"][v] for v in a.values)
            cmp.append(("more " if a.direction > 0 else "less ") + vals)
        else:
            up, down = NAMES.get(a.family, (f"more {a.family}", f"less {a.family}"))
            cmp.append(up if a.direction > 0 else down)
    unspec = [f for f in FAMILY_NAMES if f not in it.mentioned and f not in it.preserved]
    return {"required": req, "prohibited": pro, "comparative": cmp, "unspecified": unspec}


def thumb(src, dst, size=320):
    im = Image.open(src).convert("RGB")
    im.thumbnail((size, size), Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), "white")
    canvas.paste(im, ((size - im.size[0]) // 2, (size - im.size[1]) // 2))
    dst.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dst, quality=90)


def main() -> None:
    cfg = load_config()
    splits, fiq = build_all_splits(cfg, which=(SPLIT,))
    v3 = json.loads((PROJECT_ROOT / "configs" / "prism_v3_frozen.json").read_text())
    r2 = json.loads((PROJECT_ROOT / "configs" / "r2_systems_frozen.json").read_text())["systems"]
    C, T = build(SPLIT, [(v3["intent_config"]["delta"], v3["intent_config"]["tau"])])
    meth = Method(T, C)
    W = {"Global fusion": r2["R2b +DINO-global only"]["weights"], "PRISM v2": r2["R7a +edit +attr-edit +DINO +attr-selective"]["weights"],
         "PRISM v3": v3["weights"]}
    lists, meta = {}, {}
    for cat in CATS:
        cc = C[cat]
        lists[cat] = {"Stage I v2": cc.pool.cpu().numpy()}
        for name, w in W.items():
            fused = meth(w)(cc)
            order = torch.sort(fused, dim=1, descending=True, stable=True).indices
            lists[cat][name] = torch.gather(cc.pool.cpu(), 1, order.cpu()).numpy()
        meta[cat] = (cc, splits[f"{SPLIT}_{cat}"], T[cat]["_meta"]["intents"])

    def rank(cat, name, qi, item):
        h = np.flatnonzero(lists[cat][name][qi] == item)
        return int(h[0]) + 1 if len(h) else None

    def record(cat, qi, tag, folder):
        cc, sp, its = meta[cat]
        q = sp.queries[qi]
        gal, gi = sp.gallery, sp.gallery_index()
        tgt, ref = gi[q.target], gi[q.reference]
        assert int(cc.tgt_idx[qi]) == tgt
        rec = {"category": cat, "query_index": qi, "qid": q.qid, "tag": tag, "instruction": cc.instructions[qi],
               "captions": list(q.captions), "intent": readable(its[qi]), "files": {}}
        stem = f"{cat}_{qi}"
        thumb(fiq.image_path(q.reference), OUT / folder / f"{stem}_ref.jpg")
        thumb(fiq.image_path(q.target), OUT / folder / f"{stem}_target.jpg")
        rec["files"]["reference"], rec["files"]["target"] = f"{folder}/{stem}_ref.jpg", f"{folder}/{stem}_target.jpg"
        for name in ("Stage I v2", "Global fusion", "PRISM v2", "PRISM v3"):
            top = [int(x) for x in lists[cat][name][qi][:5]]
            rec[name] = {"target_rank": rank(cat, name, qi, tgt), "reference_rank": rank(cat, name, qi, ref),
                         "top5": [{"asin": gal[x], "is_target": x == tgt, "is_reference": x == ref,
                                   "file": f"{folder}/{stem}_{name.replace(' ', '').lower()}_{j + 1}.jpg"} for j, x in enumerate(top)]}
            for j, x in enumerate(top):
                thumb(fiq.image_path(gal[x]), OUT / rec[name]["top5"][j]["file"])
        return rec

    manifest = {"split": SPLIT, "note": "devC is a development split exposed in earlier rounds (exploratory); ranks are "
                "real outputs of the frozen systems on identical Stage I v2 top-100 pools.", "qualitative": [], "architecture": None}
    for cat, qi, tag in QUAL:
        manifest["qualitative"].append(record(cat, qi, tag, "qual"))
    # architecture example: fixed rules tried in order, seed 0
    rules = {"R1": lambda it, rr: bool(it.prohibited and it.comparatives) and (rr is None or rr > 3),
             "R2": lambda it, rr: bool(it.prohibited or it.comparatives) and len(it.atoms) >= 2 and (rr is None or rr > 3),
             "R3": lambda it, rr: bool(it.prohibited or it.comparatives) and len(it.atoms) >= 2}
    counts, chosen = {}, None
    for rname, rule in rules.items():
        cands = []
        for cat in CATS:
            cc, sp, its = meta[cat]
            gi = sp.gallery_index()
            for qi, it in enumerate(its):
                t = int(cc.tgt_idx[qi])
                ref = gi[sp.queries[qi].reference]
                r3, r1, rr = rank(cat, "PRISM v3", qi, t), rank(cat, "Stage I v2", qi, t), rank(cat, "PRISM v3", qi, ref)
                if r3 is not None and r3 <= 3 and (r1 is None or r1 > 10) and rule(it, rr):
                    cands.append((cat, qi))
        counts[rname] = len(cands)
        if cands and chosen is None:
            cands.sort()
            chosen = (rname, *random.Random(0).choice(cands))
    manifest["architecture_rule"] = {"n_eligible": counts, "seed": 0, "rule_used": chosen[0] if chosen else None}
    if chosen:
        manifest["architecture"] = record(chosen[1], chosen[2], "architecture", "arch")
    save_json(manifest, PROJECT_ROOT / "outputs" / "results" / "interim_report_examples.json")
    for r in manifest["qualitative"] + ([manifest["architecture"]] if manifest["architecture"] else []):
        print(r["tag"], r["qid"], r["instruction"], {k: (r[k]["target_rank"], r[k]["reference_rank"]) for k in ("Stage I v2", "Global fusion", "PRISM v2", "PRISM v3")}, r["intent"])
    print("architecture rule:", manifest["architecture_rule"])


if __name__ == "__main__":
    main()

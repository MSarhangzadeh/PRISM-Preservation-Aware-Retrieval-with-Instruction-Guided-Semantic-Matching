#!/usr/bin/env python
"""Manual annotation tool for the PRISM diagnostic subset (to be used by the project AUTHORS).

For each sampled devA query the annotator sees the reference, the annotated target and the two
relative captions, and records:
  * which cells of the 16×16 grid of the REFERENCE (pad-to-square, as used by the models) contain the
    garment region the instruction asks to change (click cells to toggle; "global" if the edit
    applies to the whole garment, e.g. colour);
  * categorical edit labels (multi-select): colour, pattern, graphic, material, sleeve, neckline/collar,
    length, fit, other;
  * whether the annotated target actually satisfies the instruction (yes / partly / no) and whether
    it preserves the unmentioned attributes (yes / partly / no) — a blinded rubric (the annotator is
    not shown any system output);
  * (Round III) the ROLE of each attribute family in the instruction: requested change / comparative /
    prohibited / explicitly preserved / unspecified, and for unspecified families whether the target
    nevertheless differs from the reference (yes / no / unsure);
  * (Round III) which of six other gallery images ALSO satisfy the query. They are shown shuffled and
    unlabelled; their source (system top-k or random pool item) is in a separate key file the annotator
    never sees (data/annotations/diagnostic_alternatives_key.json).
Annotations are saved per annotator to data/annotations/<annotator>.jsonl. Nothing here is
pre-filled or machine-generated; see docs/annotation_protocol.md.

    PYTHONPATH=src python demo/annotate.py --annotator A1 [--port 7861]
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import gradio as gr
import numpy as np
from PIL import Image, ImageDraw

from prism.datasets.splits import build_all_splits
from prism.encoders.preprocess import PreprocessConfig, geometric, load_rgb
from prism.evaluation.harness import load_config
from prism.localization.instruction import primary_edit_class
from prism.datasets.fashioniq import join_captions
from prism.utils import PROJECT_ROOT

LABELS = ["colour", "pattern", "graphic", "material", "sleeve", "neckline/collar", "length", "fit", "other"]
FAMILIES = ["colour", "pattern", "graphic", "material", "sleeve", "length", "neckline", "fit"]
ROLES = ["unspecified", "requested change", "comparative (more/less/-er)", "prohibited (not/no/without)", "explicitly preserved"]
ALTS = PROJECT_ROOT / "data" / "annotations" / "diagnostic_alternatives.json"
SUBSET = PROJECT_ROOT / "data" / "annotations" / "diagnostic_subset.json"


def make_subset(n_per_class: int = 30, seed: int = 0) -> list[dict]:
    """Stratified by lexicon edit class (localized-only / mixed / global-only) and category; devA only."""
    cfg = load_config()
    splits, fiq = build_all_splits(cfg, which=("devA",))
    rng = random.Random(seed)
    items = []
    for cls in ("localized-only", "mixed", "global-only"):
        pool = [(k, q) for k, sp in splits.items() for q in sp.queries if primary_edit_class(join_captions(q.captions)) == cls]
        for k, q in rng.sample(pool, min(n_per_class + (10 if cls == "localized-only" else 0), len(pool))):
            items.append({"qid": q.qid, "category": q.category, "reference": q.reference, "target": q.target, "captions": list(q.captions), "lexicon_class": cls})
    rng.shuffle(items)
    SUBSET.parent.mkdir(parents=True, exist_ok=True)
    SUBSET.write_text(json.dumps(items, indent=1))
    return items


def grid_overlay(path, cells: set[int]) -> Image.Image:
    im = geometric(load_rgb(path), PreprocessConfig()).resize((448, 448))
    d = ImageDraw.Draw(im, "RGBA")
    s = 448 // 16
    for c in range(17):
        d.line([(c * s, 0), (c * s, 448)], fill=(0, 0, 0, 40))
        d.line([(0, c * s), (448, c * s)], fill=(0, 0, 0, 40))
    for c in cells:
        r, k = divmod(c, 16)
        d.rectangle([k * s, r * s, (k + 1) * s, (r + 1) * s], fill=(230, 60, 60, 110))
    return im


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotator", required=True)
    ap.add_argument("--port", type=int, default=7861)
    args = ap.parse_args()
    items = json.loads(SUBSET.read_text()) if SUBSET.exists() else make_subset()
    cfg = load_config()
    from prism.datasets.fashioniq import FashionIQ

    fiq = FashionIQ(PROJECT_ROOT / cfg["data"]["fashioniq_root"])
    out = PROJECT_ROOT / "data" / "annotations" / f"{args.annotator}.jsonl"
    done = {json.loads(l)["qid"] for l in out.read_text().splitlines()} if out.exists() else set()
    todo = [it for it in items if it["qid"] not in done]
    alts = json.loads(ALTS.read_text()) if ALTS.exists() else {}
    state = {"i": 0, "cells": set()}

    def show():
        if state["i"] >= len(todo):
            return None, None, "All items annotated — thank you.", gr.update(), []
        it = todo[state["i"]]
        ref = grid_overlay(fiq.image_path(it["reference"]), state["cells"])
        tgt = Image.open(fiq.image_path(it["target"])).convert("RGB")
        txt = f"**{len(done) + state['i'] + 1}/{len(items)}** · {it['category']}\n\n**Captions:** “{it['captions'][0]}” / “{it['captions'][1] if len(it['captions']) > 1 else ''}”"
        gal = [(str(fiq.image_path(a)), f"#{j + 1}") for j, a in enumerate(alts.get(it["qid"], []))]
        return ref, tgt, txt, gr.update(value=[]), gal

    def click(evt: gr.SelectData):
        x, y = evt.index
        c = (y * 16 // 448) * 16 + (x * 16 // 448)
        state["cells"] ^= {c}
        it = todo[state["i"]]
        return grid_overlay(fiq.image_path(it["reference"]), state["cells"])

    def save(labels, is_global, edit_ok, pres_ok, note, alt_ok, *fam):
        it = todo[state["i"]]
        roles = dict(zip(FAMILIES, fam[: len(FAMILIES)]))
        differs = dict(zip(FAMILIES, fam[len(FAMILIES):]))
        rec = {**it, "annotator": args.annotator, "time": time.time(), "cells": sorted(state["cells"]), "global_edit": bool(is_global),
               "labels": labels, "target_satisfies_edit": edit_ok, "target_preserves_rest": pres_ok, "note": note,
               "family_roles": roles, "unspecified_family_differs": {f: differs[f] for f in FAMILIES if roles[f] == "unspecified"},
               "alternatives_shown": alts.get(it["qid"], []), "alternatives_also_satisfy": [int(a.lstrip("#")) - 1 for a in (alt_ok or [])]}
        with open(out, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        state["i"] += 1
        state["cells"] = set()
        return show()

    with gr.Blocks(title="PRISM annotation") as demo:
        gr.Markdown(f"## PRISM diagnostic annotation — annotator **{args.annotator}**\nClick grid cells on the REFERENCE covering the region the instruction asks to change. "
                    "Tick *global* if the change applies to the whole garment (e.g. colour). Do not consult any system output.")
        with gr.Row():
            ref = gr.Image(label="Reference (click cells)", interactive=False, height=460)
            tgt = gr.Image(label="Annotated target", interactive=False, height=460)
        info = gr.Markdown()
        labels = gr.CheckboxGroup(LABELS, label="Edit types requested")
        is_global = gr.Checkbox(label="Global edit (whole garment)")
        edit_ok = gr.Radio(["yes", "partly", "no"], label="Does the target satisfy the requested change?")
        pres_ok = gr.Radio(["yes", "partly", "no"], label="Does the target preserve the attributes NOT mentioned?")
        gr.Markdown("### Attribute families: role in the instruction (and, if unspecified, does the target still differ from the reference?)")
        role_w, diff_w = [], []
        for f in FAMILIES:
            with gr.Row():
                role_w.append(gr.Radio(ROLES, value="unspecified", label=f"{f}: role"))
                diff_w.append(gr.Radio(["no", "yes", "unsure"], value="unsure", label=f"{f}: target differs from reference?"))
        gr.Markdown("### Other gallery images (order and source hidden). Tick every image that ALSO satisfies the query.")
        alt_gal = gr.Gallery(label="Alternatives", columns=6, height=220)
        alt_ok = gr.CheckboxGroup([f"#{j + 1}" for j in range(6)], label="These also satisfy the query")
        note = gr.Textbox(label="Note (optional)")
        btn = gr.Button("Save & next", variant="primary")
        ref.select(click, None, ref)
        btn.click(save, [labels, is_global, edit_ok, pres_ok, note, alt_ok, *role_w, *diff_w], [ref, tgt, info, labels, alt_gal])
        demo.load(show, None, [ref, tgt, info, labels, alt_gal])
    demo.launch(server_name="127.0.0.1", server_port=args.port)


if __name__ == "__main__":
    main()

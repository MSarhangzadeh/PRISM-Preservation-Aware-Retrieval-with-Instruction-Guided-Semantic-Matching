#!/usr/bin/env python
"""PRISM interactive retrieval demo (Gradio). Runs the REAL v1/v2 pipelines on the official FashionIQ
val gallery of the chosen category (cached features); uploaded references are encoded on the fly.

    PYTHONPATH=src:scripts python demo/app.py [--device cuda|cpu] [--port 7860]
"""
from __future__ import annotations

import argparse
import random

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from prism.datasets.fashioniq import CATEGORIES
from prism.pipeline import Gallery, Models

STATE: dict = {}


def gallery_for(cat: str) -> Gallery:
    if cat not in STATE["galleries"]:
        STATE["galleries"][cat] = Gallery(STATE["models"], cat)
    return STATE["galleries"][cat]


def items(g: Gallery, idx: list[int], target: int | None, ref: int | None, n: int = 10):
    out = []
    for r, i in enumerate(idx[:n]):
        tag = " ★ target" if target is not None and i == target else (" (= reference)" if ref is not None and i == ref else "")
        out.append((str(g.path(i)), f"#{r + 1} {g.asins[i]}{tag}"))
    return out


def mask_figure(g: Gallery, ref_img: Image.Image, mask: np.ndarray | None):
    fig, ax = plt.subplots(1, 1, figsize=(3.2, 3.2))
    sq = ref_img.convert("RGB")
    w, h = sq.size
    s = max(w, h)
    canvas = Image.new("RGB", (s, s), "white")
    canvas.paste(sq, ((s - w) // 2, (s - h) // 2))
    ax.imshow(canvas.resize((224, 224)))
    if mask is not None:
        ax.imshow(np.kron(mask, np.ones((14, 14))), cmap="magma", alpha=0.45, vmin=0, vmax=1)
    ax.set_title("v1 instruction-guided change mask (ClearCLIP)", fontsize=8)
    ax.axis("off")
    fig.tight_layout()
    return fig


def run(cat, ref_index, upload, cap1, cap2, K, show_target):
    g = gallery_for(cat)
    if upload is not None:
        ref = g.encode_upload(upload)
        ref_img = upload
        ref_i = None
    else:
        ref_i = int(ref_index) % len(g.asins)
        ref = g.gallery_ref(ref_i)
        ref_img = Image.open(g.path(ref_i))
    res = g.query(ref, (cap1 or "", cap2 or ""), K=int(K))
    target = None
    if show_target and ref_i is not None:
        caps = [c for c in g.fiq.captions(cat, "val") if c["candidate"] == g.asins[ref_i]]
        match = [c for c in caps if " and ".join(c["captions"]).lower().startswith((cap1 or "").lower()[:12])] or caps
        if match:
            target = g.asins.index(match[0]["target"]) if match[0]["target"] in g.asins else None
    ev = res.evidence
    attrs = f"**Instruction:** {ev['instruction']}\n\n**Changed attribute families:** {', '.join(ev['modified_families']) or '—'}  \n" \
            f"**Preserved families:** {', '.join(f for f in ['color','pattern','graphic','material','sleeve','length','neckline','fit'] if f not in ev['modified_families'])}  \n" \
            f"**Requested values:** {ev['requested'] or '—'}  \n**Phrases:** {ev['phrases']}"
    v3md, rows3 = "*(PRISM v3 config not found)*", []
    if res.v3 is not None:
        iv = ev["v3_intent"]
        v3md = (f"**PRISM v3 intent** (rule parser, no LLM) — required: {iv['required'] or '—'} · prohibited: {iv['prohibited'] or '—'} · "
                f"comparative: {iv['comparative'] or '—'} · explicitly preserved: {iv['explicitly_preserved'] or '—'} · "
                f"unspecified (weak agreement only): {', '.join(iv['unspecified_families']) or '—'}" + (f" · conflicting captions dropped: {iv['conflicts']}" if iv["conflicts"] else ""))
        sc3 = ev["v3_scores"]
        for r in range(min(10, len(res.v3))):
            rows3.append([r + 1, g.asins[res.v3[r]], *[round(sc3[k][r], 3) for k in sc3], round(ev["v3_sat"][r], 3)])
    rows = []
    if res.v2:
        sc = ev["v2_scores"]
        for r in range(min(10, len(res.v2))):
            rows.append([r + 1, g.asins[res.v2[r]], *[round(sc[k][r], 3) for k in ("s1", "edit_local", "edit_attribute", "dino_global", "attr_preserve")]])
    lat = " · ".join(f"{k} {v:.0f}" for k, v in res.timings_ms.items()) + f" · total {sum(res.timings_ms.values()):.0f} ms (shared GPU)"
    return (
        items(g, res.stage1, target, ref_i),
        items(g, res.v1 or [], target, ref_i),
        items(g, res.v2 or [], target, ref_i),
        items(g, res.v3 or [], target, ref_i),
        attrs,
        v3md,
        rows,
        rows3,
        mask_figure(g, ref_img, ev.get("v1_change_mask")),
        lat,
    )


def random_query(cat):
    g = gallery_for(cat)
    c = random.choice(g.fiq.captions(cat, "val"))
    return g.asins.index(c["candidate"]), c["captions"][0], c["captions"][1] if len(c["captions"]) > 1 else ""


def preview(cat, idx):
    g = gallery_for(cat)
    return str(g.path(int(idx) % len(g.asins)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    STATE["models"] = Models(args.device)
    STATE["galleries"] = {}
    with gr.Blocks(title="PRISM composed image retrieval") as demo:
        gr.Markdown("# PRISM — composed image retrieval on FashionIQ\nReference image + modification text → ranked gallery. "
                    "Compares Stage I (LinCIR + PDV-F), **PRISM v1** (spatial change–preserve), **PRISM v2** (attribute-level verification) and **PRISM v3** "
                    "(intent-aware: required / prohibited / comparative requirements + weak agreement on unspecified attributes). "
                    "All results come from the real pipelines over the official val gallery.")
        with gr.Row():
            with gr.Column(scale=1):
                cat = gr.Dropdown(list(CATEGORIES), value="dress", label="Category")
                ref_index = gr.Number(value=0, precision=0, label="Reference index in the val gallery")
                ref_prev = gr.Image(label="Reference (gallery)", height=220)
                upload = gr.Image(type="pil", label="…or upload a reference", height=160)
                cap1 = gr.Textbox(label="Modification (caption 1)", value="is red")
                cap2 = gr.Textbox(label="Modification (caption 2, optional)", value="has longer sleeves")
                K = gr.Slider(20, 500, value=100, step=10, label="Candidate pool size K")
                show_t = gr.Checkbox(value=True, label="Mark FashionIQ annotated target (gallery references only)")
                with gr.Row():
                    rnd = gr.Button("Random val query")
                    go = gr.Button("Search", variant="primary")
            with gr.Column(scale=3):
                lat = gr.Markdown()
                attrs = gr.Markdown()
                g1 = gr.Gallery(label="Stage I v2 (LinCIR + PDV-F) top-10", columns=10, height=190)
                g2 = gr.Gallery(label="PRISM v1 top-10 (own Stage I)", columns=10, height=190)
                g3 = gr.Gallery(label="PRISM v2 top-10", columns=10, height=190)
                g4 = gr.Gallery(label="PRISM v3 top-10 (intent-aware verification)", columns=10, height=190)
                v3md = gr.Markdown()
                table3 = gr.Dataframe(headers=["rank", "asin", "s1", "e_loc", "s_dino", "evidence (req/proh/cmp)", "unspecified agreement", "edit satisfaction"],
                                      label="PRISM v3 component scores (raw) — satisfaction is shown for inspection only (not used in the frozen score)")
                with gr.Row():
                    table = gr.Dataframe(headers=["rank", "asin", "s1", "edit_local", "edit_attribute", "dino_global", "attr_preserve"], label="PRISM v2 component scores (raw)")
                    maskfig = gr.Plot(label="v1 change mask")
        ref_index.change(preview, [cat, ref_index], ref_prev)
        cat.change(preview, [cat, ref_index], ref_prev)
        rnd.click(random_query, [cat], [ref_index, cap1, cap2])
        go.click(run, [cat, ref_index, upload, cap1, cap2, K, show_t], [g1, g2, g3, g4, attrs, v3md, table, table3, maskfig, lat])
    demo.launch(server_name="127.0.0.1", server_port=args.port)


if __name__ == "__main__":
    main()

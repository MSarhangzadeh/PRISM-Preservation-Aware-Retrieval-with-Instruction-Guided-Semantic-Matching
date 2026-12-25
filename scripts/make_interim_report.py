#!/usr/bin/env python
"""Tables, plots and a number audit for the CS533 interim report (reports/interim/), from saved results only.

No experiment is run. Inputs: outputs/results/*.json, *_ranks.npz, artifacts/literature/fashioniq_results.json,
outputs/results/interim_report_examples.json (scripts/report_interim_assets.py). Paired-bootstrap contrasts that were
not stored are recomputed from the saved per-query ranks with prism.evaluation.metrics.paired_bootstrap (2,000
replicates, resampled within category, seed 0) — the same routine and seed as the original studies; stored contrasts
are re-derived and checked for equality.

Outputs: reports/interim/tables/{main_results,ablation,literature}.tex,
         reports/interim/figures/{progression,generators,qualitative}.pdf,
         outputs/results/interim_report_numbers.json (every number in the report with its source).
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

from prism.evaluation.metrics import paired_bootstrap
from prism.utils import PROJECT_ROOT, save_json

R = PROJECT_ROOT / "outputs" / "results"
REP = PROJECT_ROOT / "reports" / "interim"
FIG, TAB = REP / "figures", REP / "tables"
CATS = ("dress", "shirt", "toptee")
AUDIT: dict = {}

# palette: reference categorical slots (blue / orange / aqua) + neutral greys; text stays in ink colours
BLUE, ORANGE, AQUA, GREY, INK, INK2, GREEN = "#257de0", "#e8692b", "#00a383", "#9a9a9a", "#1a1a1a", "#555555", "#1a8a4a"
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 7.5, "axes.labelsize": 7.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7.5, "axes.edgecolor": "#b5b5b5", "axes.linewidth": 0.6,
                     "xtick.color": INK2, "ytick.color": INK, "axes.labelcolor": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "xtick.major.width": 0.6, "ytick.major.width": 0})
COLW = 3.33  # inches, \columnwidth of the report layout


def jl(p):
    return json.loads((R / p).read_text())


def mac(res: dict) -> tuple[float, float, float]:
    m = res["macro"]
    return m["R@10"], m["R@50"], m["Avg"]


def pc(res: dict) -> list[float]:
    p = res["per_category"]
    return [p[c][k] for c in CATS for k in ("R@10", "R@50")]


def ranks(npz, name):
    return {c: npz[f"{name}||{c}"] for c in CATS}


def boot(npz_a, a, npz_b, b, key, stored=None):
    r = paired_bootstrap(ranks(npz_a, a), ranks(npz_b, b), "Avg")
    out = (r["diff"], r["ci95"][0], r["ci95"][1])
    if stored is not None:  # consistency with the value stored by the original study
        assert all(abs(x - y) < 1e-9 for x, y in zip(out, stored)), (key, out, stored)
    AUDIT.setdefault("contrasts", {})[key] = {"a": a, "b": b, "diff": out[0], "ci95": out[1:], "stored_match": stored is not None}
    return out


def fmt_d(d):
    return f"{d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]".replace("-", "$-$")


# ----------------------------------------------------------------------------------------------- tables
def main_table():
    ab = jl("val_ablations.json")["results"]
    san = jl("val_protocol_sanity.json")
    r3 = jl("val_r3_study.json")["results"]
    n1 = np.load(R / "val_ranks.npz")
    n2 = np.load(R / "val_r2_ranks.npz")
    n3 = np.load(R / "val_r3_ranks.npz")
    r2 = jl("val_r2_attr.json")["results"]
    A7 = "R3-A7 final candidate (absolute comparatives + unspecified agreement)"
    rows = [
        ("blk", "Frozen CLIP ViT-L/14 baselines, full gallery (no reranking)"),
        ("Image only (reference embedding)", san["image_only"], None, "sanity:image_only"),
        ("Text only (modification text)", san["text_only"], None, "sanity:text_only"),
        ("Image $+$ text, weighted sum$^\\ast$", ab["A1 Stage I only"], None, "r1:A1"),
        ("blk", "Reranking the top-100 image $+$ text candidates"),
        ("Global CLIP--DINOv2 fusion", ab["C-B5 s1+DINO-global"], ("A1 Stage I only", "C-B5 s1+DINO-global", "global fusion vs image+text"), "r1:C-B5"),
        ("Reciprocal rank fusion (CLIP, DINOv2)", ab["C-B6b RRF(s1,text,DINO)"], ("A1 Stage I only", "C-B6b RRF(s1,text,DINO)", "RRF vs image+text"), "r1:C-B6b"),
        ("Spatial verification (PRISM v1)", ab["A8 PRISM (full)"], ("A1 Stage I only", "A8 PRISM (full)", "v1 vs image+text"), "r1:A8"),
        ("blk", "Reranking the top-100 LinCIR $+$ PDV-F candidates"),
        ("Improved candidate generation$^\\ast$", r3["R3-B0 Stage I v2"], None, "r3:B0"),
        ("Global CLIP--DINOv2 fusion", r2["R2b +DINO-global only"], ("R3-B0 Stage I v2", "R2b +DINO-global only", "global fusion vs LinCIR+PDV-F candidates"), "r2:R2b"),
        ("Attribute-level verification (PRISM v2)", r3["R3-B1 PRISM v2 (frozen)"], ("R3-B0 Stage I v2", "R3-B1 PRISM v2 (frozen)", "v2 vs candidates"), "r3:B1"),
        ("Structured instruction verification (PRISM v3)", r3["R3-A7 final candidate (absolute comparatives + unspecified agreement)"],
         ("R3-B0 Stage I v2", "R3-A7 final candidate (absolute comparatives + unspecified agreement)", "v3 vs candidates"), "r3:A7"),
    ]
    best = [max(pc(r[1])[i] for r in rows if r[0] != "blk") for i in range(6)] + [max(mac(r[1])[i] for r in rows if r[0] != "blk") for i in range(3)]
    L = ["% generated by scripts/make_interim_report.py from outputs/results (do not edit by hand)",
         "\\begin{tabular}{@{}l cc cc cc ccc c@{}}", "\\toprule",
         "& \\multicolumn{2}{c}{Dresses} & \\multicolumn{2}{c}{Shirts} & \\multicolumn{2}{c}{Tops \\& tees} & \\multicolumn{3}{c}{Macro average} & Reranking gain \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-10}\\cmidrule(l){11-11}",
         "Method & R@10 & R@50 & R@10 & R@50 & R@10 & R@50 & R@10 & R@50 & Avg & $\\Delta$Avg [95\\% CI] \\\\", "\\midrule"]
    for r in rows:
        if r[0] == "blk":
            L.append(f"\\multicolumn{{11}}{{@{{}}l}}{{\\textit{{{r[1]}}}}} \\\\")
            continue
        name, res, con, src = r
        vals = pc(res) + list(mac(res))
        cells = [f"\\textbf{{{v:.2f}}}" if abs(v - b) < 1e-9 else f"{v:.2f}" for v, b in zip(vals, best)]
        if con:
            na = n1 if src.startswith("r1") else n3
            nb = {"r1": n1, "r2": n2, "r3": n3}[src[:2]]
            d = boot(na, con[0], nb, con[1], con[2])
            dcell = fmt_d(d)
        else:
            dcell = "--"
        L.append(f"\\quad {name} & " + " & ".join(cells) + f" & {dcell} \\\\")
        AUDIT.setdefault("main_table", {})[name] = {"source": src, "per_category": vals[:6], "macro": vals[6:]}
    L += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "main_results.tex").write_text("\n".join(L) + "\n")
    # attribution check used in the text: v3 vs global fusion on the identical LinCIR+PDV-F candidates
    boot(n2, "R2b +DINO-global only", n3, A7, "v3 vs global fusion (LinCIR+PDV-F candidates)")


def ablation_table():
    r2 = jl("val_r2_attr.json")["results"]
    r3 = jl("val_r3_study.json")["results"]
    n2, n3 = np.load(R / "val_r2_ranks.npz"), np.load(R / "val_r3_ranks.npz")
    for a, b in (("R0 Stage I v2", "R3-B0 Stage I v2"), ("R7a +edit +attr-edit +DINO +attr-selective", "R3-B1 PRISM v2 (frozen)"),
                 ("R7u +edit +attr-edit +DINO +attr-uniform", "R3-B2 simplified v2 (uniform agreement)")):
        for c in CATS:  # Round II and Round III rows are the same systems on the same pools
            assert np.array_equal(n2[f"{a}||{c}"], n3[f"{b}||{c}"]), (a, b, c)
    sb2 = jl("val_r2_attr.json")["bootstrap"]
    sb3 = jl("val_r3_study.json")["bootstrap"]

    def st(d, k, flip=False):
        a = d[k]["Avg"] if "Avg" in d[k] else d[k]
        x = (a["diff"], a["ci95"][0], a["ci95"][1])
        return (-x[0], -x[2], -x[1]) if flip else x

    A7 = "R3-A7 final candidate (absolute comparatives + unspecified agreement)"
    rows = [  # (label, tag, results, contrast spec or None)
        ("grp", "Candidate generation"),
        ("LinCIR $+$ PDV-F top-100, no reranking", "a", r2["R0 Stage I v2"], None),
        ("grp", "Global evidence"),
        ("(a) $+$ global DINOv2 similarity (global fusion)", "b", r2["R2b +DINO-global only"], ("a", n2, "R0 Stage I v2", n2, "R2b +DINO-global only", None)),
        ("(a) $+$ localized phrase evidence $+$ global DINOv2", "c", r2["R2 +edit +DINO-global (v1-style global)"],
         ("a", n2, "R0 Stage I v2", n2, "R2 +edit +DINO-global (v1-style global)", None)),
        ("grp", "Spatial change--preserve verification"),
        ("(c) with unmasked dense DINOv2 correspondence", "d", r2["R3 +edit +dense unmasked"],
         ("c", n2, "R2 +edit +DINO-global (v1-style global)", n2, "R3 +edit +dense unmasked", st(sb2, "R3 +edit +dense unmasked  vs  R2 +edit +DINO-global (v1-style global)"))),
        ("(d) with instruction-guided change mask", "e", r2["R4 +edit +dense v1 spatial mask (PRISM v1 Stage II)"],
         ("d", n2, "R3 +edit +dense unmasked", n2, "R4 +edit +dense v1 spatial mask (PRISM v1 Stage II)",
          st(sb2, "R4 +edit +dense v1 spatial mask (PRISM v1 Stage II)  vs  R3 +edit +dense unmasked"))),
        ("\\quad control: random mask of equal coverage", "f", r2["R5 +edit +dense random mask"],
         ("e", n2, "R4 +edit +dense v1 spatial mask (PRISM v1 Stage II)", n2, "R5 +edit +dense random mask",
          st(sb2, "R4 +edit +dense v1 spatial mask (PRISM v1 Stage II)  vs  R5 +edit +dense random mask", flip=True))),
        ("grp", "Attribute-level verification"),
        ("(c) $+$ attribute edit evidence", "g", r2["R7 +edit +attr-edit +DINO"],
         ("c", n2, "R2 +edit +DINO-global (v1-style global)", n2, "R7 +edit +attr-edit +DINO", st(sb2, "R7 +edit +attr-edit +DINO  vs  R2 +edit +DINO-global (v1-style global)"))),
        ("(g) $+$ instruction-selective agreement (PRISM v2)", "h", r2["R7a +edit +attr-edit +DINO +attr-selective"],
         ("g", n2, "R7 +edit +attr-edit +DINO", n2, "R7a +edit +attr-edit +DINO +attr-selective", None)),
        ("\\quad control: uniform agreement over all families", "i", r2["R7u +edit +attr-edit +DINO +attr-uniform"],
         ("h", n2, "R7a +edit +attr-edit +DINO +attr-selective", n2, "R7u +edit +attr-edit +DINO +attr-uniform",
          st(sb2, "R7a +edit +attr-edit +DINO +attr-selective  vs  R7u +edit +attr-edit +DINO +attr-uniform", flip=True))),
        ("\\quad control: agreement weights of another query", "j", r2["R7s +edit +attr-edit +DINO +attr-shuffled"],
         ("h", n2, "R7a +edit +attr-edit +DINO +attr-selective", n2, "R7s +edit +attr-edit +DINO +attr-shuffled",
          st(sb2, "R7a +edit +attr-edit +DINO +attr-selective  vs  R7s +edit +attr-edit +DINO +attr-shuffled", flip=True))),
        ("grp", "Structured instruction verification"),
        ("(c) $+$ requirement evidence $+$ unspecified agreement (PRISM v3)", "k", r3[A7],
         ("h", n3, "R3-B1 PRISM v2 (frozen)", n3, A7, st(sb3, f"{A7} − R3-B1 PRISM v2 (frozen)"))),
        ("\\quad control: requirements of another query", "l", r3["R3-C1 shuffled requirements"], ("k", n3, A7, n3, "R3-C1 shuffled requirements", None)),
        ("\\quad control: random family suppression", "m", r3["R3-C2 random family suppression (matched budget)"],
         ("k", n3, A7, n3, "R3-C2 random family suppression (matched budget)", st(sb3, f"{A7} − R3-C2 random family suppression (matched budget)", flip=True))),
    ]
    L = ["% generated by scripts/make_interim_report.py from outputs/results (do not edit by hand)",
         "\\begin{tabular}{@{}cl ccc cl@{}}", "\\toprule",
         " & Configuration (all rerank the same candidates) & R@10 & R@50 & Avg & vs. & $\\Delta$Avg [95\\% CI] \\\\", "\\midrule"]
    avgs = [mac(r[2])[2] for r in rows if r[0] != "grp"]
    for r in rows:
        if r[0] == "grp":
            L.append(f" & \\textit{{{r[1]}}} & & & & & \\\\")
            continue
        label, tag, res, con = r
        r10, r50, avg = mac(res)
        avgc = f"\\textbf{{{avg:.2f}}}" if abs(avg - max(avgs)) < 1e-9 else f"{avg:.2f}"
        if con:
            ref, na, a, nb, b, stored = con
            d = boot(na, a, nb, b, f"abl:{tag}-{ref}", stored)
            L.append(f"({tag}) & {label} & {r10:.2f} & {r50:.2f} & {avgc} & ({ref}) & {fmt_d(d)} \\\\")
        else:
            L.append(f"({tag}) & {label} & {r10:.2f} & {r50:.2f} & {avgc} & & -- \\\\")
        AUDIT.setdefault("ablation", {})[tag] = {"label": label, "macro": [r10, r50, avg]}
    L += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "ablation.tex").write_text("\n".join(L) + "\n")


LIT = [  # (block, label, cite key, (method, config) in the verified database, venue, encoder, external model, dagger)
    ("Supervised on FashionIQ triplets", "CLIP4Cir", "baldrati2023clip4cir", ("CLIP4Cir", "TOMM 2023: CLIP RN50x4, both encoders fine-tuned + Combiner"),
     "TOMM 2023", "CLIP RN50x4 (fine-tuned)", "--", False),
    ("Supervised on FashionIQ triplets", "SPRC", "bai2024sprc", ("SPRC", "SPRC (sentence-level prompts), BLIP-2 - ICLR camera-ready"),
     "ICLR 2024", "BLIP-2 ViT-G (fine-tuned)", "--", False),
    ("Zero-shot, trained on external data", "Pic2Word", "saito2023pic2word", ("Pic2Word", "CLIP ViT-L/14"), "CVPR 2023", "CLIP ViT-L/14", "--", False),
    ("Zero-shot, trained on external data", "SEARLE-XL", "baldrati2023searle", ("SEARLE-XL", "CLIP ViT-L/14 (phi network)"), "ICCV 2023", "CLIP ViT-L/14", "--", False),
    ("Zero-shot, trained on external data", "LinCIR", "gu2024lincir", ("LinCIR", "CLIP ViT-L/14 (official checkpoint)"), "CVPR 2024", "CLIP ViT-L/14", "--", False),
    ("Zero-shot, trained on external data", "DiffComp", "zhang2026diffcomp", ("DiffComp", "CLIP ViT-L/14 (partially fine-tuned)"), "CVPR 2026",
     "CLIP ViT-L/14 (partially fine-tuned)", "--", False),
    ("Zero-shot, trained on external data", "BGE-VL-large", "zhou2025megapairs", ("MMRet-Large (BGE-VL-large)", "CLIP-L, fine-tuned on MegaPairs"), "ACL 2025",
     "CLIP ViT-L/14 (fine-tuned)", "--", False),
    ("Training-free, LLM/MLLM-assisted", "CIReVL $+$ SoFT", "jung2026soft", ("CIReVL + SoFT", "CLIP ViT-L/14; CIReVL (gpt-3.5) base + SoFT (GPT-4o), lambda=1.0"),
     "AAAI-W 2026", "CLIP ViT-L/14", "BLIP-2, GPT-3.5, GPT-4o", True),
    ("Training-free, LLM/MLLM-assisted", "CoTMR", "sun2025cotmr", ("CoTMR", "OpenCLIP ViT-L/14, Qwen2-VL-72B"), "ICCV 2025", "OpenCLIP ViT-L/14", "Qwen2-VL-72B", True),
    ("Training-free, LLM/MLLM-assisted", "LM-CIR", "zheng2026lmcir", ("LM-CIR", "Concise + Critic re-rank of top-20 (Qwen2.5-VL-32B), OpenCLIP ViT-L/14"),
     "CIKM 2026", "OpenCLIP ViT-L/14", "GPT-5.1, Qwen2.5-VL-32B", True),
]


def literature_table():
    db = json.loads((PROJECT_ROOT / "artifacts" / "literature" / "fashioniq_results.json").read_text())
    idx = {(r["method"], r["config"]): r for r in db}
    r1 = jl("val_ablations.json")["results"]["A8 PRISM (full)"]
    r3 = jl("val_r3_study.json")["results"]
    L = ["% generated by scripts/make_interim_report.py from artifacts/literature/fashioniq_results.json (do not edit by hand)",
         "\\begin{tabular}{@{}l l l l cc@{}}", "\\toprule",
         "Method & Venue & Image / text encoder & External LLM or MLLM & R@10 & R@50 \\\\", "\\midrule"]
    blk = None
    for b, lab, key, k, venue, enc, ext, dag in LIT:
        r = idx[k]
        assert r["verified"] in (True, "True"), k
        if b != blk:
            L.append(f"\\multicolumn{{6}}{{@{{}}l}}{{\\textit{{{b}}}}} \\\\")
            blk = b
        r10, r50 = float(r["macro_r10"]), float(r["macro_r50"])
        nd = 1 if lab in ("Pic2Word", "BGE-VL-large") else 2  # printed precision of the original papers
        dg = "$^\\dagger$" if dag else ""
        L.append(f"\\quad {lab}~\\cite{{{key}}}{dg} & {venue} & {enc} & {ext} & {r10:.{nd}f} & {r50:.{nd}f} \\\\")
        AUDIT.setdefault("literature", {})[lab] = {"db_key": list(k), "R@10": r10, "R@50": r50, "source": r["source"], "venue": r["venue"]}
    L.append("\\multicolumn{6}{@{}l}{\\textit{Ours: frozen encoders, fusion weights selected on FashionIQ training-split queries (validation results are exploratory)}} \\\\")
    for lab, res in (("PRISM v1 (spatial verification)", r1), ("LinCIR $+$ PDV-F candidates (our run)", r3["R3-B0 Stage I v2"]),
                     ("PRISM v3 (structured instruction verification)", r3["R3-A7 final candidate (absolute comparatives + unspecified agreement)"])):
        a, b, _ = mac(res)
        L.append(f"\\quad {lab} & this work & CLIP ViT-L/14, DINOv2 ViT-B/14 & -- & {a:.2f} & {b:.2f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "literature.tex").write_text("\n".join(L) + "\n")


# ----------------------------------------------------------------------------------------------- figures
def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG / f"{name}.png", dpi=220, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def progression_figure():
    ab = jl("val_ablations.json")["results"]
    r3 = jl("val_r3_study.json")["results"]
    s0, s2 = mac(ab["A1 Stage I only"])[2], mac(r3["R3-B0 Stage I v2"])[2]
    rows = [("Global CLIP–DINOv2 fusion", s0, mac(ab["C-B5 s1+DINO-global"])[2]),
            ("Spatial verification (v1)", s0, mac(ab["A8 PRISM (full)"])[2]),
            ("Attribute verification (v2)", s2, mac(r3["R3-B1 PRISM v2 (frozen)"])[2]),
            ("Instruction verification (v3)", s2, mac(r3["R3-A7 final candidate (absolute comparatives + unspecified agreement)"])[2])]
    AUDIT["progression_figure"] = rows
    fig, ax = plt.subplots(figsize=(COLW, 1.72))
    for x, lab in ((s0, "CLIP image+text\ncandidates"), (s2, "LinCIR+PDV-F\ncandidates")):
        ax.axvline(x, color="#d0d0d0", lw=0.7, ls=(0, (2, 2)), zorder=0)
    for i, (lab, a, b) in enumerate(rows[::-1]):
        ax.annotate("", xy=(b - 0.06, i), xytext=(a + 0.1, i), arrowprops=dict(arrowstyle="-|>", color="#a8a8a8", lw=0.9, mutation_scale=6), zorder=1)
        ax.plot([a], [i], "o", ms=5.2, mfc="white", mec=BLUE, mew=1.3, zorder=3, label="candidate generation only" if i == 0 else None)
        ax.plot([b], [i], "D", ms=5.0, color=ORANGE, mec="white", mew=0.8, zorder=4, label="with reranking" if i == 0 else None)
        ax.text(b + 0.22, i, f"{b:.2f}  ({b - a:+.2f})", va="center", fontsize=7, color=INK)
    for xv in (s0, s2):
        ax.text(xv, len(rows) - 0.42, f"{xv:.2f}", ha="center", va="bottom", fontsize=6.3, color=BLUE,
                bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none"))
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows[::-1]])
    ax.set_ylim(-0.55, len(rows) + 0.05)
    ax.set_xlim(35.6, 45.7)
    ax.set_xticks([36, 38, 40, 42, 44])
    ax.set_xlabel("FashionIQ val, macro Avg = (R@10 + R@50) / 2 (%)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.42, 1.06), ncol=2, frameon=False, fontsize=7, handletextpad=0.3, columnspacing=1.2)
    ax.grid(axis="x", color="#eeeeee", lw=0.6)
    ax.set_axisbelow(True)
    save(fig, "progression")


def generators_figure():
    g = jl("val_r3_generators.json")["generators"]
    lab = {"S0 CLIP alpha-sum (v1 Stage I)": "CLIP image + text", "LinCIR alone": "LinCIR", "SEARLE-XL alone": "SEARLE-XL",
           "PDV-F (SEARLE-XL)": "PDV-F (SEARLE-XL)", "PDV-F (LinCIR) = Stage I v2": "PDV-F (LinCIR)"}
    names = sorted(g, key=lambda k: g[k]["systems"]["alone"]["Avg"])
    fig, ax = plt.subplots(figsize=(COLW, 1.78))
    rec = {}
    for i, k in enumerate(names):
        s = g[k]["systems"]
        a, v2, v3 = s["alone"]["Avg"], s["+ PRISM v2 (R7a)"]["Avg"], s["+ PRISM v3"]["Avg"]
        b = g[k]["bootstrap"]["+ PRISM v3 − alone"]
        rec[lab[k]] = {"alone": a, "+v2": v2, "+v3": v3, "v3-alone": [b["diff"], *b["ci95"]], "cand_recall@100": g[k]["cand_recall@K"]}
        ax.plot([a, v3], [i, i], color="#d9d9d9", lw=1.6, solid_capstyle="round", zorder=1)
        ax.plot([a], [i], "o", ms=5.2, mfc="white", mec=BLUE, mew=1.3, zorder=3, label="generator alone" if i == 0 else None)
        ax.plot([v2], [i], "s", ms=4.6, color=AQUA, mec="white", mew=0.7, zorder=3, label="+ PRISM v2" if i == 0 else None)
        ax.plot([v3], [i], "D", ms=5.0, color=ORANGE, mec="white", mew=0.8, zorder=4, label="+ PRISM v3" if i == 0 else None)
        ax.text(v3 + 0.22, i, f"{v3:.2f}  ({b['diff']:+.2f})", va="center", fontsize=7, color=INK)
    AUDIT["generators_figure"] = rec
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([lab[k] for k in names])
    ax.set_xlim(35.0, 45.4)
    ax.set_ylim(-0.6, len(names) - 0.4)
    ax.set_xlabel("FashionIQ val, macro Avg (%); verification weights frozen, no retuning")
    ax.legend(loc="lower center", bbox_to_anchor=(0.42, 1.0), ncol=3, frameon=False, fontsize=7, handletextpad=0.25, columnspacing=1.0)
    ax.grid(axis="x", color="#eeeeee", lw=0.6)
    ax.set_axisbelow(True)
    save(fig, "generators")


def qualitative_figure():
    """Three examples (one per outcome category of the seed-0 draw: negation improvement, other improvement, degradation).

    Rows: global CLIP-DINOv2 fusion and PRISM v3 on the identical candidate list; the target's rank is printed at the end
    of each row. Real thumbnails and real ranks from outputs/results/interim_report_examples.json."""
    M = json.loads((R / "interim_report_examples.json").read_text())
    ex = {e["tag"]: e for e in M["qualitative"]}
    show = [("negation", "Negation"), ("multiple requirements", "Multiple requirements with a comparative"),
            ("failure", "Failure case: relative length")]
    catn = {"dress": "dresses", "shirt": "shirts", "toptee": "tops & tees"}
    RED = "#b03a2e"
    W = 7.0
    s, gap = 0.70, 0.04                # image side and gap (inches)
    lab_w, head_h, row_gap, blk_gap = 0.62, 0.24, 0.07, 0.17
    xs = s + 0.12 + lab_w             # first result column
    blk_h = head_h + 2 * s + row_gap
    H = len(show) * blk_h + (len(show) - 1) * blk_gap + 0.02
    fig = plt.figure(figsize=(W, H))

    def place(path, x, y_top, border=None, dashed=False, badge=None, tab=None, tab_col=None):
        ax = fig.add_axes([x / W, (y_top - s) / H, s / W, s / H])
        ax.imshow(Image.open(FIG / path), interpolation="lanczos")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        if border:
            ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, ec=border, lw=1.6, clip_on=False,
                                   ls=(0, (2.2, 1.4)) if dashed else "-"))
        if badge:
            ax.text(0.965, 0.035, badge, transform=ax.transAxes, ha="right", va="bottom", fontsize=6.6, color="white",
                    bbox=dict(boxstyle="round,pad=0.16", fc="#3d3d3d", ec="none", alpha=0.88))
        if tab:
            ax.text(0.04, 0.96, tab, transform=ax.transAxes, ha="left", va="top", fontsize=6.6, color="white",
                    bbox=dict(boxstyle="round,pad=0.18", fc=tab_col, ec="none", alpha=0.92))

    audit = []
    for k, (tag, title) in enumerate(show):
        e = ex[tag]
        y0 = H - 0.01 - k * (blk_h + blk_gap)
        tt = fig.text(0, (y0 - 0.02) / H, f"({chr(97 + k)}) {title} ({catn[e['category']]}):", fontsize=8.2, fontweight="bold",
                      va="top", ha="left", color=INK)
        tw = tt.get_window_extent(renderer=fig.canvas.get_renderer()).width / fig.dpi  # instruction follows the title
        fig.text((tw + 0.06) / W, (y0 - 0.02) / H, f"\u201c{e['instruction']}\u201d", fontsize=8.2, style="italic", va="top", ha="left", color=INK)
        top = y0 - head_h
        place(e["files"]["reference"], 0, top, border="#6f6f6f", dashed=True, tab="reference", tab_col="#5c5c5c")
        place(e["files"]["target"], 0, top - s - row_gap, border=GREEN, tab="target", tab_col=GREEN)
        ranks = {}
        for ri, (sysn, slab) in enumerate((("Global fusion", "Global\nfusion"), ("PRISM v3", "PRISM v3"))):
            yt = top - ri * (s + row_gap)
            fig.text((xs - 0.07) / W, (yt - s / 2) / H, slab, fontsize=7.8, ha="right", va="center", color=INK,
                     fontweight="bold" if ri == 1 else "normal", linespacing=1.05)
            r = e[sysn]
            for j, item in enumerate(r["top5"]):
                bc = GREEN if item["is_target"] else ("#6f6f6f" if item["is_reference"] else None)
                place(item["file"], xs + j * (s + gap), yt, border=bc, dashed=item["is_reference"] and not item["is_target"], badge=str(j + 1))
            ranks[sysn] = r["target_rank"]
            xr = xs + 5 * (s + gap) + 0.12
            fig.text(xr / W, (yt - s / 2 + 0.13) / H, "target rank", fontsize=6.8, ha="left", va="center", color=INK2)
            fig.text(xr / W, (yt - s / 2 - 0.08) / H, f"{r['target_rank']}", fontsize=13, ha="left", va="center", color=INK, fontweight="bold")
            if ri == 1:
                d = ranks["Global fusion"] - ranks["PRISM v3"]
                col, arrow = (GREEN, "\u2191") if d > 0 else (RED, "\u2193")
                fig.text((xr + 0.30) / W, (yt - s / 2 - 0.08) / H, f"{arrow}{abs(d)}", fontsize=9, ha="left", va="center", color=col, fontweight="bold")
        audit.append({"tag": tag, "qid": e["qid"], "instruction": e["instruction"], **{k2: e[k2]["target_rank"] for k2 in ("Stage I v2", "Global fusion", "PRISM v2", "PRISM v3")}})
    fig.savefig(FIG / "qualitative.pdf", dpi=300)
    fig.savefig(FIG / "qualitative.png", dpi=200)
    plt.close(fig)
    AUDIT["qualitative"] = audit


if __name__ == "__main__":
    for d in (FIG, TAB):
        d.mkdir(parents=True, exist_ok=True)
    main_table()
    ablation_table()
    literature_table()
    progression_figure()
    generators_figure()
    qualitative_figure()
    save_json(AUDIT, R / "interim_report_numbers.json")
    print("ok", sorted(p.name for p in TAB.glob("*.tex")), sorted(p.name for p in FIG.glob("*.pdf")))

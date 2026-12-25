#!/usr/bin/env python
"""Round III figures (vector PDF + PNG) and LaTeX-ready tables, from saved result JSON only (no recomputation).

F7 subgroup effects of PRISM v3 − PRISM v2 (Avg, 95 % paired-bootstrap CI) on devB / devC / val
F8 candidate-generator transfer on val: each generator alone, + PRISM v2, + PRISM v3 (frozen weights)
Tables (docs/tables/*.tex): R3 ablation on devB/devC/val, generator transfer, efficiency, literature excerpt.
Palette: reference categorical slots 1–3 (blue/orange/aqua; documented to pass all-pairs CVD checks) + grey for
baselines; values are direct-labelled (relief rule for the low-contrast slots) and every number is in a table.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from prism.utils import PROJECT_ROOT

R = PROJECT_ROOT / "outputs" / "results"
FIG = PROJECT_ROOT / "outputs" / "figures"
TAB = PROJECT_ROOT / "docs" / "tables"
BLUE, ORANGE, AQUA, GREY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#eeeeee", "grid.linewidth": 0.8,
                     "pdf.fonttype": 42})
A7 = "R3-A7 final candidate (absolute comparatives + unspecified agreement)"


def save(fig, name):
    fig.subplots_adjust(top=0.84)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def f7_subgroups():
    splits = [("devB", "devB (secondary dev)", BLUE, "o"), ("devC", "devC (exploratory)", ORANGE, "s"), ("val", "val (exploratory)", AQUA, "D")]
    D = {s: json.loads((R / f"{s}_r3_study.json").read_text()) for s, *_ in splits}
    groups = [("negation", "negation"), ("comparative", "comparative"), ("multiple_requirements", "≥ 2 requirements"),
              ("single_requirement", "1 requirement"), ("mixed_edit (lexicon)", "mixed edit (lexicon)"),
              ("global_only_edit (lexicon)", "global-only edit (lexicon)"), ("localized_only_edit (lexicon)", "localized-only edit (lexicon)")]
    groups = [g for g in groups if all(g[0] in D[s]["subgroups"] for s, *_ in splits)]
    fig, ax = plt.subplots(figsize=(7.4, 0.62 * len(groups) + 1.3))
    for gi, (g, lab) in enumerate(groups[::-1]):
        for si, (s, slab, c, m) in enumerate(splits):
            x = D[s]["subgroups"][g].get("A7_minus_B1_Avg")
            if x is None:
                continue
            y = gi + (si - 1) * 0.22
            ax.plot(x["ci95"], [y, y], color=c, lw=1.8, solid_capstyle="round")
            ax.plot([x["diff"]], [y], m, color=c, ms=6.5, mec="white", mew=1.2, label=slab if gi == 0 else None, zorder=3)
            if s == "val":
                ax.text(x["ci95"][1] + 0.12, y, f"{x['diff']:+.2f}", va="center", fontsize=7, color=INK)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([f"{lab}  (n≈{D['val']['subgroups'][g]['n']:,})" for g, lab in groups[::-1]], fontsize=8)
    ax.set_xlabel("PRISM v3 − PRISM v2, macro Avg (R@10+R@50)/2, percentage points (95 % paired bootstrap CI)")
    ax.legend(fontsize=7.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    ax.grid(axis="y", visible=False)
    fig.suptitle("Where the v3 gain comes from (identical Stage I v2 pools; n shown for val; labels = val estimates)", fontsize=9, x=0.02, ha="left", y=0.995)
    save(fig, "F7_v3_subgroups")


def f8_generators():
    d = json.loads((R / "val_r3_generators.json").read_text())["generators"]
    names = list(d)
    fig, ax = plt.subplots(figsize=(7.4, 0.55 * len(names) + 1.2))
    for i, g in enumerate(names[::-1]):
        s = d[g]["systems"]
        a, v2, v3 = s["alone"]["Avg"], s["+ PRISM v2 (R7a)"]["Avg"], s["+ PRISM v3"]["Avg"]
        ax.plot([a, v3], [i, i], color="#d6d6d6", lw=2.2, zorder=1)
        ax.plot([a], [i], "o", color=GREY, ms=7, mec="white", mew=1.2, label="generator alone" if i == 0 else None, zorder=3)
        ax.plot([v2], [i], "s", color=ORANGE, ms=6.5, mec="white", mew=1.2, label="+ PRISM v2 Stage II" if i == 0 else None, zorder=3)
        ax.plot([v3], [i], "D", color=BLUE, ms=6.5, mec="white", mew=1.2, label="+ PRISM v3 Stage II" if i == 0 else None, zorder=3)
        b = d[g]["bootstrap"]["+ PRISM v3 − alone"]
        ax.text(v3 + 0.25, i, f"{v3:.2f}  (+{b['diff']:.2f})", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([f"{g}  (cand. recall {d[g]['cand_recall@K']:.0f} %)" for g in names[::-1]], fontsize=8)
    ax.set_xlabel("FashionIQ val macro Avg (exploratory) — weights frozen on devA Stage I v2 pools, no retuning")
    lo = min(d[g]["systems"]["alone"]["Avg"] for g in names)
    ax.set_xlim(lo - 1.0, max(d[g]["systems"]["+ PRISM v3"]["Avg"] for g in names) + 3.2)
    ax.legend(fontsize=7.5, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    ax.grid(axis="y", visible=False)
    fig.suptitle("The same frozen verification improves five CLIP ViT-L/14 candidate generators", fontsize=9, x=0.02, ha="left", y=0.995)
    save(fig, "F8_generator_transfer")


def tex_tables():
    TAB.mkdir(parents=True, exist_ok=True)
    D = {s: json.loads((R / f"{s}_r3_study.json").read_text()) for s in ("devB", "devC", "val")}
    rows = [("R3-B0 Stage I v2", "Stage I v2 (LinCIR + PDV-F)"), ("R3-B1 PRISM v2 (frozen)", "PRISM v2 (frozen)"),
            ("R3-B2 simplified v2 (uniform agreement)", "simplified v2 (uniform agreement)"), ("R3-A1 v3 parser, v2-style evidence", "A1 v3 parser"),
            ("R3-A2 + prohibited values", "A2 + prohibited values"), ("R3-A3a + comparatives (absolute)", "A3a + comparatives (absolute)"),
            ("R3-A3 + comparatives (reference-relative)", "A3 + comparatives (reference-relative)"), ("R3-A5 unspecified, uniform", "A5 unspecified agreement"),
            ("R3-A6 edit-gated uniform preservation", "A6 edit-gated preservation"), ("R3-C1 shuffled requirements", "C1 shuffled requirements"),
            ("R3-C2 random family suppression (matched budget)", "C2 random family suppression"), ("R3-C3 B2 + fixed identity penalty", "C3 fixed identity penalty"),
            (A7, "\\textbf{PRISM v3 (A7, frozen)}")]
    L = ["% generated by scripts/make_r3_figures.py", "\\begin{tabular}{lccc}", "\\toprule",
         "System & devB (dev) & devC (expl.) & val (expl.) \\\\", "\\midrule"]
    for k, lab in rows:
        cells = []
        for s in ("devB", "devC", "val"):
            m = D[s]["results"][k]["macro"]
            cells.append(f"{m['R@10']:.2f} / {m['R@50']:.2f} / {m['Avg']:.2f}")
        L.append(f"{lab} & " + " & ".join(cells) + " \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "r3_ablation.tex").write_text("\n".join(L) + "\n")
    g = json.loads((R / "val_r3_generators.json").read_text())["generators"]
    L = ["% generated by scripts/make_r3_figures.py", "\\begin{tabular}{lccccc}", "\\toprule",
         "Generator & alone & + PRISM v2 & + PRISM v3 & v3 $-$ alone & v3 $-$ v2 \\\\", "\\midrule"]
    for name, v in g.items():
        s, b = v["systems"], v["bootstrap"]
        f = lambda x: f"{x['diff']:+.2f} [{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}]"
        esc = name.replace("&", "\\&")
        end = " \\\\"
        L.append(f"{esc} & {s['alone']['Avg']:.2f} & {s['+ PRISM v2 (R7a)']['Avg']:.2f} & {s['+ PRISM v3']['Avg']:.2f} & "
                 + f(b["+ PRISM v3 − alone"]) + " & " + f(b["+ PRISM v3 − + PRISM v2 (R7a)"]) + end)
    L += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "r3_generators.tex").write_text("\n".join(L) + "\n")
    lat = json.loads((PROJECT_ROOT / "outputs" / "benchmarks" / "latency_online_v3.json").read_text())
    mb = json.loads((PROJECT_ROOT / "outputs" / "benchmarks" / "v3_scoring_cpu_microbench.json").read_text())
    L = ["% generated by scripts/make_r3_figures.py — SHARED GPU (contended)", "\\begin{tabular}{lcc}", "\\toprule", "Path & median (ms) & p95 (ms) \\\\", "\\midrule"]
    for k, lab in (("stage1_v2_only", "Stage I v2 (text + scoring)"), ("prism_v2", "PRISM v2 end-to-end"), ("prism_v3", "PRISM v3 end-to-end (GPU path)")):
        x = lat["end_to_end"][k]
        L.append(f"{lab} & {x['median_ms']:.0f} & {x['p95_ms']:.0f} \\\\")
    L.append(f"v3 intent terms only (1 CPU thread) & {mb['parse_ms_median'] + mb['components_ms_median']:.1f} & {mb['parse_ms_p95'] + mb['components_ms_p95']:.1f} \\\\")
    L += ["\\bottomrule", "\\end{tabular}"]
    (TAB / "r3_efficiency.tex").write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    f7_subgroups()
    f8_generators()
    tex_tables()
    print(sorted(p.name for p in FIG.glob("F[78]_*")), sorted(p.name for p in TAB.glob("*.tex")))

#!/usr/bin/env python
"""Publication figures from saved result JSON (no recomputation). Colours: validated reference palette
(dataviz skill; categorical slots blue/orange/aqua), grey for baselines, single-hue sequential heatmap.

  F1 forest plot of pre-registered paired differences (devC) + same comparisons on devB
  F2 pool-size small multiples (v1 frozen, val): Avg vs K and candidate recall vs K (no dual axis)
  F3 mechanism test heatmap (normalised drop by signal × edit)
  F4 system comparison (Avg, dot plot — axis does not start at 0) on devC and val
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

from prism.utils import PROJECT_ROOT

R = PROJECT_ROOT / "outputs" / "results"
OUT = PROJECT_ROOT / "outputs" / "figures"
BLUE, ORANGE, AQUA, GREY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9a9a9a", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#eeeeee", "grid.linewidth": 0.8})


def load(name):
    p = R / name
    return json.loads(p.read_text()) if p.exists() else None


def f1_forest(split="devC"):
    h = load(f"{split}_r2_hypotheses.json")
    if h is None:
        print(f"F1 skipped (no {split} results yet)")
        return
    rows = []
    for hid, d in h["hypotheses"].items():
        m = "Avg" if "Avg" in d else "R@10"
        rows.append((f"{hid}: {d['text']}", d[m]["diff"], d[m]["ci95"], m))
    fig, ax = plt.subplots(figsize=(8.6, 0.42 * len(rows) + 1.0))
    for i, (lab, diff, ci, m) in enumerate(rows[::-1]):
        sig = ci[0] > 0 or ci[1] < 0
        c = BLUE if sig else GREY
        ax.plot(ci, [i, i], color=c, lw=2, solid_capstyle="round")
        ax.plot([diff], [i], "o", color=c, ms=7, mec="white", mew=1.5)
        ax.text(ci[1] + 0.08, i, f"{diff:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] ({m})", va="center", fontsize=8, color=INK)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=8)
    ax.set_xlabel("paired difference, percentage points (95% bootstrap CI)")
    tag = "the untouched devC split (confirmatory, evaluated once)" if split == "devC" else f"{split} (EXPLORATORY — inspected in Round I)"
    fig.suptitle(f"Pre-registered Round II hypotheses on {tag}\nblue = 95% CI excludes 0, grey = CI includes 0", fontsize=9, x=0.02, ha="left")
    xmax = max(r[2][1] for r in rows)
    ax.set_xlim(min(-0.6, min(r[2][0] for r in rows) - 0.2), xmax + 3.2)
    fig.tight_layout()
    fig.savefig(OUT / f"F1_{split}_hypotheses.png", dpi=200)
    plt.close(fig)


def f2_pool():
    d = load("val_pool_size_v1.json")
    if d is None:
        return
    Ks = [int(k) for k in d]
    fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.4))
    series = [("A1 Stage I only", "Stage I (v1)", GREY), ("C-B5 s1+DINO-global", "global CLIP–DINO fusion", ORANGE), ("A8 PRISM (full)", "PRISM v1", BLUE)]
    offsets = {"Stage I (v1)": -7, "global CLIP–DINO fusion": 7, "PRISM v1": 0}
    for key, lab, c in series:
        y = [d[str(k)][key]["Avg"] for k in Ks]
        axs[0].plot(Ks, y, "-o", color=c, lw=2, ms=6, mec="white", mew=1.2, label=lab)
        axs[0].annotate(lab, (Ks[-1], y[-1]), xytext=(6, offsets[lab]), textcoords="offset points", va="center", fontsize=7.5, color=INK)
    axs[0].set_xscale("log")
    axs[0].set_xticks(Ks)
    axs[0].set_xticklabels(Ks)
    axs[0].set_xlabel("candidate pool size K")
    axs[0].set_ylabel("macro Avg (R@10, R@50)")
    axs[0].set_title("Reranking accuracy (val, frozen v1)", fontsize=9, loc="left")
    axs[0].legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=3)
    lo = min(d[str(k)][s_[0]]["Avg"] for k in Ks for s_ in series)
    axs[0].set_ylim(lo - 0.15, None)
    axs[0].set_xlim(40, 1600)
    cr = [d[str(k)]["cand_recall"] for k in Ks]
    axs[1].plot(Ks, cr, "-o", color=BLUE, lw=2, ms=6, mec="white", mew=1.2)
    for k, v in zip(Ks, cr):
        axs[1].annotate(f"{v:.1f}%", (k, v), xytext=(0, 7), textcoords="offset points", ha="center", fontsize=7.5, color=INK)
    axs[1].set_xscale("log")
    axs[1].set_xticks(Ks)
    axs[1].set_xticklabels(Ks)
    axs[1].set_xlabel("candidate pool size K")
    axs[1].set_ylabel("target inside pool (%)")
    axs[1].set_title("Candidate recall ceiling (val, v1 Stage I)", fontsize=9, loc="left")
    for a in axs:
        a.xaxis.set_minor_formatter(NullFormatter())
    fig.tight_layout()
    fig.savefig(OUT / "F2_pool_size.png", dpi=200)
    plt.close(fig)


def f3_mechanism():
    d = load("attr_mechanism_synthetic.json")
    if d is None:
        return
    nd = d["normalised_drop"]
    rows = [("CLIP image (raw)", "clip_raw"), ("CLIP − text colour subspace", "clip_minus_color_text"), ("CLIP − random subspace (rank 14)", "clip_minus_random_rank14"),
            ("CLIP − image colour subspace (r16)", "clip_minus_color_image_r16"), ("DINOv2 CLS", "dino_cls"), ("attribute dist.: colour", "attrdist_color"),
            ("attribute dist.: pattern", "attrdist_pattern"), ("attribute dist.: sleeve", "attrdist_sleeve"), ("attribute dist.: neckline", "attrdist_neckline")]
    cols = [("hue change", "hue"), ("stripe pattern", "stripes"), ("10% shift/scale", "shift_scale")]
    M = np.array([[nd[k][c] for _, c in cols] for _, k in rows])
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    im = ax.imshow(np.clip(M, 0, 1.3), cmap="Blues", vmin=0, vmax=1.3, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=8, color="white" if M[i, j] > 0.75 else INK)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([c for c, _ in cols])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r for r, _ in rows])
    ax.grid(False)
    ax.set_title("Sensitivity to controlled edits\n(fraction of the identity→different-garment gap; 200 devA garments)", fontsize=8.5, loc="left")
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(OUT / "F3_mechanism_test.png", dpi=200)
    plt.close(fig)


def f4_systems():
    for split in ("devC", "val"):
        h = load(f"{split}_r2_hypotheses.json")
        if h is None:
            continue
        S = h["systems"]
        pick = [("s1:S0", "Stage I v1 (CLIP α-sum)", GREY), ("v1:A1 Stage I only", None, None), ("v1:C-B5 s1+DINO-global", "v1 pool: global CLIP–DINO fusion", GREY),
                ("v1:A8 PRISM (full)", "PRISM v1", ORANGE), ("s1:pdvf_lincir", "Stage I v2 (LinCIR + PDV-F)", GREY),
                ("r2:R2 +edit +DINO-global (v1-style global)", "v2 pool: edit + global DINO", GREY), ("r2:R4 +edit +dense v1 spatial mask (PRISM v1 Stage II)", "v2 pool: v1 spatial Stage II", GREY),
                ("r2:R7u +edit +attr-edit +DINO +attr-uniform", "v2 pool: attribute, uniform weights", GREY), ("r2:R7a +edit +attr-edit +DINO +attr-selective", "PRISM v2", BLUE)]
        pick = [p for p in pick if p[1] and p[0] in S]
        fig, ax = plt.subplots(figsize=(7.2, 0.36 * len(pick) + 0.9))
        for i, (k, lab, c) in enumerate(pick[::-1]):
            v = S[k]["Avg"]
            ax.plot([v], [i], "o", color=c, ms=8, mec="white", mew=1.5, zorder=3)
            ax.text(v + 0.25, i, f"{v:.2f}", va="center", fontsize=8, color=INK)
        ax.set_yticks(range(len(pick)))
        ax.set_yticklabels([p[1] for p in pick[::-1]], fontsize=8)
        lo = min(S[p[0]]["Avg"] for p in pick)
        ax.set_xlim(lo - 1.0, max(S[p[0]]["Avg"] for p in pick) + 1.5)
        ax.set_xlabel("macro Avg = (R@10 + R@50) / 2")
        tag = "untouched confirmation split" if split == "devC" else "exploratory (inspected in Round I)"
        ax.set_title(f"FashionIQ {split} — {tag}", fontsize=9, loc="left")
        ax.grid(axis="y", visible=True, color="#f3f3f3")
        ax.set_axisbelow(True)
        fig.tight_layout()
        fig.savefig(OUT / f"F4_systems_{split}.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    f1_forest("devC")
    f1_forest("val")
    f2_pool()
    f3_mechanism()
    f4_systems()
    print(sorted(p.name for p in OUT.glob("F*.png")))

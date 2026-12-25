#!/usr/bin/env python
"""Assemble the FashionIQ literature benchmark from the verified agent rows + PRISM's own measured rows.

Inputs : artifacts/literature/rows_zeroshot.json, rows_supervised.json (one object per method/config, schema in
         docs/round3/agentD_fiq_zeroshot.md / agentE_fiq_supervised.md); PRISM rows from outputs/results.
Outputs: artifacts/literature/fashioniq_results.{csv,json}; docs/fashioniq_literature_benchmark.md (tables per
         regime axis, provenance, conventions); outputs/figures/F5_literature_effectiveness.{png,pdf},
         F6_literature_efficiency.{png,pdf} (only rows that REPORT latency; hardware differs — labelled).
Published numbers are never mixed with ours without a label (`value_origin`).
"""
from __future__ import annotations

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from prism.utils import PROJECT_ROOT

L = PROJECT_ROOT / "artifacts" / "literature"
FIG = PROJECT_ROOT / "outputs" / "figures"
COLS = ["method", "config", "year", "venue", "paper_url", "repo_url", "visual_backbone", "text_encoder", "external_vlm_llm",
        "external_training_data", "fashioniq_training", "fashioniq_tuning", "training_free", "fiq_dev_calibration",
        "zero_shot_external_training", "fiq_supervised", "heavy_generative_or_mllm", "dress_r10", "dress_r50", "shirt_r10",
        "shirt_r50", "toptee_r10", "toptee_r50", "macro_r10", "macro_r50", "avg", "eval_split", "gallery_convention",
        "reference_exclusion", "latency", "source", "value_origin", "reproduction_status", "verified", "verified_from", "notes"]


def prism_rows() -> list[dict]:
    """PRISM's own numbers (measured by this repository on the official val split, EXPLORATORY for v2/v3)."""
    h = json.loads((PROJECT_ROOT / "outputs" / "results" / "val_r2_hypotheses.json").read_text())["systems"]
    per = json.loads((PROJECT_ROOT / "outputs" / "results" / "val_r2_attr.json").read_text())
    base = {"year": 2026, "venue": "this work (course project)", "paper_url": None, "repo_url": "local repository",
            "visual_backbone": "CLIP ViT-L/14 (OpenAI) + DINOv2 ViT-B/14-reg (frozen)", "text_encoder": "CLIP ViT-L/14 text (frozen)",
            "external_vlm_llm": None, "fashioniq_training": "none (no gradient updates)",
            "fashioniq_tuning": "fusion weights / hyper-parameters selected on FashionIQ TRAIN-split dev queries (devA)",
            "regime_axes": {"training_free": True, "fiq_dev_calibration": True, "zero_shot_external_training": False, "fiq_supervised": False,
                            "heavy_generative_or_mllm": False},
            "eval_split": "official val", "gallery_convention": "per-category val gallery (3,817 / 6,346 / 5,373), reference kept (CLIP4Cir/SEARLE/LinCIR code)",
            "reference_exclusion": "no", "value_origin": "measured by us", "reproduction_status": "ours", "verified": True,
            "verified_from": "outputs/results/val_r2_hypotheses.json", "source": "EXPERIMENTS.md E-R2-10"}
    out = []
    for key, name, cfg, extra in [
        ("v1:A8 PRISM (full)", "PRISM v1", "CLIP alpha-sum Stage I + spatial change-preserve Stage II (K=100)", {}),
        ("r2:R0 Stage I v2", "PRISM Stage I v2", "LinCIR (official ckpt) + PDV-F fusion", {"external_training_data": "LinCIR phi pre-trained on text-only corpora (official checkpoint)"}),
        ("r2:R7a +edit +attr-edit +DINO +attr-selective", "PRISM v2", "Stage I v2 + attribute-level verification (K=100)", {"external_training_data": "LinCIR phi (official checkpoint)"}),
    ]:
        s = h[key]
        src = json.loads((PROJECT_ROOT / "outputs" / "results" / ("val_ablations.json" if key.startswith("v1:") else "val_r2_attr.json")).read_text())["results"][key.split(":", 1)[1]]["per_category"]
        pcat = {f"{c}_{m.lower().replace('@', '')}": round(src[c][m], 2) for c in ("dress", "shirt", "toptee") for m in ("R@10", "R@50")}
        out.append({**base, **extra, **pcat, "method": name, "config": cfg, "macro_r10": round(s["R@10"], 2), "macro_r50": round(s["R@50"], 2), "avg": round(s["Avg"], 2),
                    "notes": "val was inspected in Round I; v2 numbers are exploratory (EXPERIMENTS E-R2-10)"})
    for r in out:
        r.setdefault("external_training_data", None)
    _ = per
    v3 = PROJECT_ROOT / "outputs" / "results" / "val_r3_study.json"
    if v3.exists():
        d = json.loads(v3.read_text())
        name = json.loads((PROJECT_ROOT / "configs" / "prism_v3_frozen.json").read_text())["system"]
        s = d["results"][name]["macro"]
        pc = d["results"][name]["per_category"]
        pcat = {f"{c}_{m.lower().replace('@', '')}": round(pc[c][m], 2) for c in ("dress", "shirt", "toptee") for m in ("R@10", "R@50")}
        out.append({**base, **pcat, "external_training_data": "LinCIR phi (official checkpoint)", "method": "PRISM v3", "config": "Stage I v2 + intent-aware verification (K=100)",
                    "macro_r10": round(s["R@10"], 2), "macro_r50": round(s["R@50"], 2), "avg": round(s["Avg"], 2),
                    "notes": "EXPLORATORY: val inspected in earlier rounds; v3 selected on devA/devB only"})
    return out


def flat(r: dict) -> dict:
    ax = r.get("regime_axes") or {}
    d = {k: r.get(k) for k in COLS}
    for k in ("training_free", "fiq_dev_calibration", "zero_shot_external_training", "fiq_supervised", "heavy_generative_or_mllm"):
        d[k] = ax.get(k)
    if d["avg"] is None and d["macro_r10"] is not None and d["macro_r50"] is not None:
        d["avg"] = round((d["macro_r10"] + d["macro_r50"]) / 2, 2)
    return d


def table(rows, title, cond) -> list[str]:
    sel = [r for r in rows if cond(r) and r["macro_r10"] is not None]
    sel.sort(key=lambda r: (r["avg"] or 0))
    lines = [f"### {title} ({len(sel)} rows)", "", "| Method | Config / backbone | Year · venue | Dress | Shirt | Toptee | R@10 | R@50 | Avg | LLM/VLM | FIQ tuning | Gallery / ref | Origin · source |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def pc(r, c):
        a, b = r.get(f"{c}_r10"), r.get(f"{c}_r50")
        return f"{a}/{b}" if a is not None else "—"

    for r in sel:
        lines.append(f"| {'**' if 'PRISM' in r['method'] else ''}{r['method']}{'**' if 'PRISM' in r['method'] else ''} | {str(r['config'])[:60]} | {r['year']} · {str(r['venue'])[:22]} | "
                     f"{pc(r, 'dress')} | {pc(r, 'shirt')} | {pc(r, 'toptee')} | {r['macro_r10']} | {r['macro_r50']} | {r['avg']} | {str(r['external_vlm_llm'] or '—')[:30]} | {str(r['fashioniq_tuning'] or '?')[:40]} | "
                     f"{str(r['gallery_convention'] or '?')[:40]}; ref excl.: {str(r['reference_exclusion'] or '?')[:12]} | {str(r['value_origin'] or '')[:28]} · {str(r['source'] or '')[:30]} |")
    return lines + [""]


def main() -> None:
    rows = []
    for f in ("rows_zeroshot.json", "rows_supervised.json", "rows_extra.json"):
        p = L / f
        if p.exists():
            rows += [flat(r) for r in json.loads(p.read_text())]
    rows += [flat(r) for r in prism_rows()]
    with open(L / "fashioniq_results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    (L / "fashioniq_results.json").write_text(json.dumps(rows, indent=1))
    orig = [r for r in rows if r["macro_r10"] is not None and (str(r["value_origin"]).startswith("original") or "PRISM" in r["method"])]
    md = ["# FashionIQ literature benchmark (Round III)", "",
          "Every published number was read from the original paper by a research agent (row fields `source`, `verified_from`);",
          "re-reports by later papers are listed separately (`value_origin`). PRISM rows are measured by this repository on",
          "official val, which was inspected in earlier rounds, so PRISM v2/v3 val numbers are **exploratory**. PRISM uses",
          "FashionIQ *train-split* development queries to choose fusion weights, so it is **not strictly zero-shot**.",
          "Gallery conventions differ (some papers remove the reference or shrink the gallery) and are listed per row.", ""]
    md += table(orig, "A. Training-free, no FashionIQ-specific tuning", lambda r: r["training_free"] and not r["fiq_dev_calibration"] and not r["heavy_generative_or_mllm"])
    md += table(orig, "B. Frozen models with FashionIQ development calibration", lambda r: r["fiq_dev_calibration"])
    md += table(orig, "C. Zero-shot transfer, trained on external data (no FashionIQ labels)", lambda r: r["zero_shot_external_training"] and not r["fiq_supervised"])
    md += table(orig, "D. FashionIQ-supervised", lambda r: r["fiq_supervised"])
    md += table(orig, "E. Heavyweight generative models or external multimodal reasoning (LLM/MLLM/diffusion)", lambda r: r["heavy_generative_or_mllm"])
    md += ["### F. Secondary re-reports and reproductions (not used for ranking)", ""]
    md += [f"- {r['method']} ({r['config']}): {r['macro_r10']}/{r['macro_r50']} — {r['value_origin']} — {r['source']}" for r in rows
           if r["macro_r10"] is not None and not (str(r["value_origin"]).startswith("original") or "PRISM" in r["method"])]
    (PROJECT_ROOT / "docs" / "fashioniq_literature_benchmark.md").write_text("\n".join(md) + "\n")
    # effectiveness plot: R@10 vs R@50, one marker per regime
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    style = [("FashionIQ-supervised", lambda r: r["fiq_supervised"], "#9a9a9a", "s"),
             ("heavy generative / LLM / MLLM", lambda r: r["heavy_generative_or_mllm"] and not r["fiq_supervised"], "#f47230", "^"),
             ("zero-shot, external training", lambda r: r["zero_shot_external_training"] and not r["fiq_supervised"] and not r["heavy_generative_or_mllm"], "#00b894", "o"),
             ("training-free", lambda r: r["training_free"] and "PRISM" not in r["method"] and not r["heavy_generative_or_mllm"], "#7f63b8", "D"),
             ("PRISM (ours, val exploratory)", lambda r: "PRISM" in r["method"], "#257de0", "*")]
    for lab, cond, c, m in style:
        pts = [r for r in orig if cond(r)]
        ax.scatter([r["macro_r10"] for r in pts], [r["macro_r50"] for r in pts], c=c, marker=m, s=90 if m == "*" else 36, label=f"{lab} (n={len(pts)})", edgecolors="white", linewidths=0.6, zorder=3)
        if "PRISM" in lab:
            for r in pts:
                ax.annotate(r["method"].replace("PRISM ", ""), (r["macro_r10"], r["macro_r50"]), xytext=(5, -3), textcoords="offset points", fontsize=7.5)
    ax.set_xlabel("macro Recall@10 (FashionIQ val)")
    ax.set_ylabel("macro Recall@50")
    ax.set_title("Published FashionIQ results (original papers) vs PRISM — gallery conventions differ per row", fontsize=8.5, loc="left")
    ax.grid(color="#eeeeee")
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"F5_literature_effectiveness.{ext}", dpi=200)
    plt.close(fig)
    print(f"{len(rows)} rows ({len(orig)} original-paper or PRISM rows)")


if __name__ == "__main__":
    main()

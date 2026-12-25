#!/usr/bin/env python
"""Stage I tuning and full-gallery baselines B1–B6 on a DEVELOPMENT split (default devA).

Tunes: text template, alpha (image/text balance), sum vs z-normalised sum, B5 fusion weight beta,
B6 RRF constant k. Reports candidate-set recall (target within top-K) for K in 50..1000.
Writes outputs/results/<split>_first_stage.json and .md.

Usage: python scripts/run_first_stage.py [--split devA]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from prism.evaluation.harness import TABLE_HEADER, build_context, evaluate_scores, fmt_row, load_config, report
from prism.retrieval.first_stage import (
    clip_sum,
    clip_zsum,
    dino_scores,
    format_texts,
    global_fusion,
    image_scores,
    rrf,
    text_scores,
    zscore_rows,
)
from prism.utils import PROJECT_ROOT, get_logger, save_json, set_seed

log = get_logger("first_stage")
TEMPLATES = ["{caption}", "a photo of a {category} that {caption}", "a {category} that {caption}"]
ALPHAS = [round(a, 2) for a in np.arange(0.0, 1.01, 0.05)]
CAND_KS = [50, 100, 200, 500, 1000]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="devA")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    assert not args.split.startswith("val"), "Stage I tuning must not use the validation split"
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    ctx = build_context(cfg, splits=(args.split,), dense=False)
    banks = ctx.split_banks(args.split)
    res: dict = {"split": args.split, "sweeps": {}, "baselines": {}}

    T = {tpl: {c: ctx.text_cache.encode(format_texts(b, tpl)) for c, b in banks.items()} for tpl in TEMPLATES}
    ctx.text_cache.save()

    def run(fn) -> dict:
        return report({c: evaluate_scores(b, fn(c, b)) for c, b in banks.items()})

    # B1 image only
    res["baselines"]["B1_clip_image"] = run(lambda c, b: image_scores(b))
    # B2 text only, per template
    for tpl in TEMPLATES:
        res["sweeps"][f"B2_text|{tpl}"] = run(lambda c, b, tpl=tpl: text_scores(b, T[tpl][c]))
    # B3 sum / zsum sweeps
    for tpl in TEMPLATES:
        for a in ALPHAS:
            res["sweeps"][f"sum|{tpl}|{a}"] = run(lambda c, b, tpl=tpl, a=a: clip_sum(b, T[tpl][c], a))
            res["sweeps"][f"zsum|{tpl}|{a}"] = run(lambda c, b, tpl=tpl, a=a: clip_zsum(b, T[tpl][c], a))
    best = max((k for k in res["sweeps"] if k.startswith(("sum|", "zsum|"))), key=lambda k: res["sweeps"][k]["macro"]["Avg"])
    kind, tpl, a = best.split("|")
    a = float(a)
    best_txt = max((k for k in res["sweeps"] if k.startswith("B2_text")), key=lambda k: res["sweeps"][k]["macro"]["Avg"])
    res["baselines"]["B2_clip_text"] = res["sweeps"][best_txt] | {"config": best_txt}
    res["baselines"]["B3_clip_compose"] = res["sweeps"][best] | {"config": best}
    # also report plain alpha=0.5 sum with the chosen template (untuned reference)
    res["baselines"]["B3_clip_compose_untuned"] = res["sweeps"][f"sum|{tpl}|0.5"] | {"config": f"sum|{tpl}|0.5"}
    fs = clip_zsum if kind == "zsum" else clip_sum
    S1 = {c: fs(b, T[tpl][c], a) for c, b in banks.items()}
    # B4 DINO global
    res["baselines"]["B4_dino_global"] = run(lambda c, b: dino_scores(b))
    # B5 fusion of composed CLIP with DINO global (beta tuned)
    for beta in [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0]:
        res["sweeps"][f"B5|{beta}"] = run(lambda c, b, beta=beta: global_fusion(S1[c], dino_scores(b), beta))
    # B5b: 3-way z-fusion of CLIP image, CLIP text, DINO (weights tuned) — the strongest global fusion
    Z = {c: (zscore_rows(image_scores(b)), zscore_rows(text_scores(b, T[tpl][c])), zscore_rows(dino_scores(b))) for c, b in banks.items()}
    for wi in [0.2, 0.4, 0.6, 0.8, 1.0]:
        for wd in [0.0, 0.1, 0.2, 0.4, 0.6]:
            res["sweeps"][f"B5b|{wi}|{wd}"] = run(lambda c, b, wi=wi, wd=wd: wi * Z[c][0] + Z[c][1] + wd * Z[c][2])
    b5 = max((k for k in res["sweeps"] if k.startswith("B5|")), key=lambda k: res["sweeps"][k]["macro"]["Avg"])
    b5b = max((k for k in res["sweeps"] if k.startswith("B5b|")), key=lambda k: res["sweeps"][k]["macro"]["Avg"])
    res["baselines"]["B5_fusion_clip_dino"] = res["sweeps"][b5] | {"config": b5}
    res["baselines"]["B5b_fusion_img_txt_dino"] = res["sweeps"][b5b] | {"config": b5b}
    # B6 RRF
    for k in [1, 10, 30, 60, 100]:
        res["sweeps"][f"B6|clip+dino|{k}"] = run(lambda c, b, k=k: rrf([S1[c], dino_scores(b)], k=k))
        res["sweeps"][f"B6|img+txt+dino|{k}"] = run(lambda c, b, k=k: rrf([image_scores(b), text_scores(b, T[tpl][c]), dino_scores(b)], k=k))
        res["sweeps"][f"B6|img+txt|{k}"] = run(lambda c, b, k=k: rrf([image_scores(b), text_scores(b, T[tpl][c])], k=k))
    b6 = max((k for k in res["sweeps"] if k.startswith("B6|")), key=lambda k: res["sweeps"][k]["macro"]["Avg"])
    res["baselines"]["B6_rrf"] = res["sweeps"][b6] | {"config": b6}

    # candidate-set recall of the chosen Stage I
    cand = {}
    for c, b in banks.items():
        r = evaluate_scores(b, S1[c])
        cand[c] = {str(k): float(np.mean(r <= k) * 100) for k in CAND_KS}
    cand["macro"] = {str(k): float(np.mean([cand[c][str(k)] for c in banks])) for k in CAND_KS}
    res["candidate_recall"] = cand
    res["chosen_stage1"] = {"method": kind, "text_template": tpl, "alpha": a}

    out = PROJECT_ROOT / "outputs" / "results" / f"{args.split}_first_stage.json"
    save_json(res, out)
    lines = [f"# Stage I + full-gallery baselines on {args.split} (development data)", "", TABLE_HEADER]
    for name, rep in res["baselines"].items():
        lines.append(fmt_row(name + (f" `{rep.get('config','')}`" if "config" in rep else ""), rep))
    lines += ["", "Candidate recall (target within top-K of chosen Stage I), %:", "", "| K | " + " | ".join(CAND_KS.__str__().strip("[]").split(", ")) + " |", "|---" * (len(CAND_KS) + 1) + "|"]
    for c in list(banks) + ["macro"]:
        lines.append(f"| {c} | " + " | ".join(f"{cand[c][str(k)]:.1f}" for k in CAND_KS) + " |")
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(json.dumps(res["chosen_stage1"]))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""One-time protocol sanity check on the official val split with FIXED, UNTUNED published configs.

Purpose: verify our data/eval pipeline against published numbers (Pic2Word Table 4, CLIP ViT-L/14:
image-only 7.9/17.5, text-only 17.3/32.9, image+text avg 19.8/35.7 macro R@10/R@50) BEFORE any
method development. Nothing here is tuned; the configurations are fixed a priori (alpha=0.5,
raw caption). Also reports the preprocessing variant used. Recorded in EXPERIMENTS.md.
"""
from __future__ import annotations

from prism.evaluation.harness import TABLE_HEADER, build_context, evaluate_scores, fmt_row, load_config, report
from prism.retrieval.first_stage import clip_sum, format_texts, image_scores, text_scores
from prism.utils import PROJECT_ROOT, save_json


def main() -> None:
    cfg = load_config()
    ctx = build_context(cfg, splits=("val",), dense=False)
    banks = ctx.split_banks("val")
    T = {c: ctx.text_cache.encode(format_texts(b, "{caption}")) for c, b in banks.items()}
    ctx.text_cache.save()
    res = {
        "image_only": report({c: evaluate_scores(b, image_scores(b)) for c, b in banks.items()}),
        "text_only": report({c: evaluate_scores(b, text_scores(b, T[c])) for c, b in banks.items()}),
        "image+text_sum_alpha0.5": report({c: evaluate_scores(b, clip_sum(b, T[c], 0.5)) for c, b in banks.items()}),
        "n_queries": {c: len(b.queries) for c, b in banks.items()},
        "preprocess": cfg["preprocess"],
    }
    save_json(res, PROJECT_ROOT / "outputs" / "results" / "val_protocol_sanity.json")
    print(TABLE_HEADER)
    for k in ["image_only", "text_only", "image+text_sum_alpha0.5"]:
        print(fmt_row(k, res[k]))
    print(res["n_queries"])


if __name__ == "__main__":
    main()

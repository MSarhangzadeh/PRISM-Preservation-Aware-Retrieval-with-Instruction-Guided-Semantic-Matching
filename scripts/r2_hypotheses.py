#!/usr/bin/env python
"""Score the pre-registered Round II hypotheses (configs/r2_preregistration.md) from saved per-query ranks.

Inputs (written by the frozen evaluation scripts, no recomputation):
  outputs/results/{split}_stage1_v2_ranks.npz   (run_stage1_v2.py --mode eval)
  outputs/results/{split}_r2_ranks.npz          (r2_attr_study.py --mode eval)
  outputs/results/{split}_ranks.npz             (run_ablations.py --mode eval; PRISM v1)
Output: outputs/results/{split}_r2_hypotheses.{json,md}
"""
from __future__ import annotations

import argparse

import numpy as np

from prism.evaluation.metrics import macro, paired_bootstrap, summarize
from prism.utils import PROJECT_ROOT, save_json

CATS = ("dress", "shirt", "toptee")
R = PROJECT_ROOT / "outputs" / "results"


def load_npz(path):
    z = np.load(path)
    out: dict[str, dict[str, np.ndarray]] = {}
    for k in z.files:
        name, cat = k.split("||")
        out.setdefault(name, {})[cat] = z[k]
    return out


HYP = [
    ("C1", "Stage I v2 beats v1 Stage I", ("s1", "S0"), ("s1", "pdvf_lincir"), ("R@10", "R@50", "Avg")),
    ("C2", "PRISM v2 Stage II improves its own Stage I (identical pools)", ("r2", "R0 Stage I v2"), ("r2", "R7a +edit +attr-edit +DINO +attr-selective"), ("Avg", "R@10", "R@50")),
    ("C3", "attribute components add value beyond global CLIP–DINO fusion", ("r2", "R2 +edit +DINO-global (v1-style global)"), ("r2", "R7a +edit +attr-edit +DINO +attr-selective"), ("Avg",)),
    ("C4", "instruction-conditioned attribute weights beat uniform weights", ("r2", "R7u +edit +attr-edit +DINO +attr-uniform"), ("r2", "R7a +edit +attr-edit +DINO +attr-selective"), ("Avg",)),
    ("C5", "instruction-conditioned attribute weights beat shuffled weights", ("r2", "R7s +edit +attr-edit +DINO +attr-shuffled"), ("r2", "R7a +edit +attr-edit +DINO +attr-selective"), ("Avg",)),
    ("C6", "v1 spatial mask beats unmasked dense preservation (v2 pools)", ("r2", "R3 +edit +dense unmasked"), ("r2", "R4 +edit +dense v1 spatial mask (PRISM v1 Stage II)"), ("Avg",)),
    ("C7", "PRISM v2 beats v1 Stage II on identical v2 pools", ("r2", "R4 +edit +dense v1 spatial mask (PRISM v1 Stage II)"), ("r2", "R7a +edit +attr-edit +DINO +attr-selective"), ("Avg",)),
    ("C8", "full PRISM v2 beats full PRISM v1", ("v1", "A8 PRISM (full)"), ("r2", "R7a +edit +attr-edit +DINO +attr-selective"), ("Avg", "R@10", "R@50")),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="devC")
    args = ap.parse_args()
    src = {
        "s1": load_npz(R / f"{args.split}_stage1_v2_ranks.npz"),
        "r2": load_npz(R / f"{args.split}_r2_ranks.npz"),
        "v1": load_npz(R / f"{args.split}_ranks.npz"),
    }
    out = {"split": args.split, "hypotheses": {}, "systems": {}}
    for s, d in src.items():
        for name, rk in d.items():
            out["systems"][f"{s}:{name}"] = macro({c: summarize(rk[c]) for c in CATS})
    lines = [f"# Round II pre-registered hypotheses — {args.split}", "", "| ID | Hypothesis | metric | Δ (b − a) | 95% CI | supported |", "|---|---|---|---|---|---|"]
    for hid, text, a, b, metrics in HYP:
        ra, rb = src[a[0]][a[1]], src[b[0]][b[1]]
        assert all(len(ra[c]) == len(rb[c]) for c in CATS)
        res = {m: paired_bootstrap(ra, rb, m) for m in metrics}
        out["hypotheses"][hid] = {"text": text, "a": f"{a[0]}:{a[1]}", "b": f"{b[0]}:{b[1]}", **res}
        for m in metrics:
            r = res[m]
            ok = "yes" if r["ci95"][0] > 0 else ("no (reversed)" if r["ci95"][1] < 0 else "no (CI includes 0)")
            lines.append(f"| {hid} | {text} | {m} | {r['diff']:+.2f} | [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] | {ok} |")
    lines += ["", "| System | R@10 | R@50 | Avg |", "|---|---|---|---|"]
    for k, v in out["systems"].items():
        lines.append(f"| {k} | {v['R@10']:.2f} | {v['R@50']:.2f} | {v['Avg']:.2f} |")
    save_json(out, R / f"{args.split}_r2_hypotheses.json")
    (R / f"{args.split}_r2_hypotheses.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

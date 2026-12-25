#!/usr/bin/env python
"""Parser diagnostic: Round II parser (`ontology.requested`) vs Round III intent parser on the labelled
devA instruction set (data/annotations/parser_diagnostic_{items,gold}.json; labels by the AI assistant,
NOT human annotators).

Metrics (per atom type and overall): exact-atom precision / recall / F1; "loose" P/R/F1 ignoring the
exact value set (kind + polarity + family + direction); sign errors (an atom predicted with the opposite
polarity/direction of a gold atom); share of instructions whose atom set is exactly right.

    PYTHONPATH=src python scripts/r3_parser_eval.py --split dev [--show-errors]
    PYTHONPATH=src python scripts/r3_parser_eval.py --split test        # run ONCE, after rules are frozen
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from prism.attributes.intent import parse_intent, v2_keys
from prism.utils import PROJECT_ROOT, save_json

A = PROJECT_ROOT / "data" / "annotations"


def atype(k: str) -> str:
    return {"+": "required", "-": "prohibited", "c": "comparative", "k": "keep"}[k[0]]


def loose(k: str) -> str:
    p = k.split(":")
    if k.startswith("cmp:") and len(p) == 4:  # cmp:family:value:dir
        return f"cmp:{p[1]}:value:{p[3]}"
    if k[0] in "+-":
        return p[0]
    return k


def flip(k: str) -> str | None:
    if k[0] in "+-":
        return ("-" if k[0] == "+" else "+") + k[1:]
    if k.startswith("cmp:"):
        p = k.split(":")
        p[-1] = "-1" if p[-1] == "+1" else "+1"
        return ":".join(p)
    return None


def prf(tp, npred, ngold):
    p = tp / npred if npred else float("nan")
    r = tp / ngold if ngold else float("nan")
    f = 2 * p * r / (p + r) if npred and ngold and (p + r) > 0 else float("nan")
    return {"precision": p, "recall": r, "f1": f, "tp": tp, "n_pred": npred, "n_gold": ngold}


def score(pred: dict[int, set], gold: dict[int, set]) -> dict:
    out = {}
    for name, sel in [("all", lambda k: True)] + [(t, (lambda t: lambda k: atype(k) == t)(t)) for t in ("required", "prohibited", "comparative", "keep")]:
        tp = sum(len({k for k in pred[i] if sel(k)} & {k for k in gold[i] if sel(k)}) for i in gold)
        npd = sum(len({k for k in pred[i] if sel(k)}) for i in gold)
        ng = sum(len({k for k in gold[i] if sel(k)}) for i in gold)
        out[name] = prf(tp, npd, ng)
        ltp = sum(len({loose(k) for k in pred[i] if sel(k)} & {loose(k) for k in gold[i] if sel(k)}) for i in gold)
        lp = sum(len({loose(k) for k in pred[i] if sel(k)}) for i in gold)
        lg = sum(len({loose(k) for k in gold[i] if sel(k)}) for i in gold)
        out[name]["loose"] = prf(ltp, lp, lg)
    out["sign_errors"] = int(sum(sum(1 for k in pred[i] if flip(k) in gold[i] or (k[0] in "+-" and any(g[0] in "+-" and g[0] != k[0] and g.split(":")[0][1:] == k.split(":")[0][1:] and set(g.split(":")[1].split("|")) & set(k.split(":")[1].split("|")) for g in gold[i]))) for i in gold))
    out["exact_set_match"] = float(np.mean([pred[i] == gold[i] for i in gold]))
    out["coverage_any_atom"] = float(np.mean([len(pred[i]) > 0 for i in gold]))
    out["n_instructions"] = len(gold)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--show-errors", action="store_true")
    args = ap.parse_args()
    items = {it["id"]: it for it in json.loads((A / "parser_diagnostic_items.json").read_text())}
    gold_all = {int(k): set(v) for k, v in json.loads((A / "parser_diagnostic_gold.json").read_text())["gold"].items()}
    ids = [i for i, it in items.items() if it["split"] == args.split]
    gold = {i: gold_all[i] for i in ids}
    preds = {"v2": {i: v2_keys(items[i]["instruction"]) for i in ids}, "v3": {i: parse_intent(items[i]["instruction"]).keys() for i in ids}}
    res = {"split": args.split, "labeller": "AI assistant (not human)", "parsers": {k: score(p, gold) for k, p in preds.items()}}
    strata = {}
    for s in ("neg", "cmp", "other"):
        sid = [i for i in ids if items[i]["stratum"] == s]
        strata[s] = {k: score({i: p[i] for i in sid}, {i: gold[i] for i in sid}) for k, p in preds.items()}
    res["by_stratum"] = strata
    for name, r in res["parsers"].items():
        a = r["all"]
        print(f"[{args.split}] {name}: P={a['precision']:.3f} R={a['recall']:.3f} F1={a['f1']:.3f} | loose F1={a['loose']['f1']:.3f} | exact-set {r['exact_set_match']:.2f} | sign errors {r['sign_errors']}")
        for t in ("required", "prohibited", "comparative", "keep"):
            x = r[t]
            print(f"      {t:12s} P={x['precision']:.3f} R={x['recall']:.3f} F1={x['f1']:.3f} (pred {x['n_pred']}, gold {x['n_gold']})")
    if args.show_errors:
        for i in ids:
            p, g = preds["v3"][i], gold[i]
            if p != g:
                print(f"#{i} {items[i]['instruction']}\n    missing {sorted(g - p)}\n    extra   {sorted(p - g)}")
    save_json(res, PROJECT_ROOT / "outputs" / "results" / f"r3_parser_eval_{args.split}.json")


if __name__ == "__main__":
    main()

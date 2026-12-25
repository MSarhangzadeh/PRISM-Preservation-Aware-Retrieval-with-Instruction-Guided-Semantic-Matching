#!/usr/bin/env python
"""Score the pre-registered PinPoint hypotheses (configs/r3_preregistration.md §4) from per-row metrics written by
`pinpoint_run.py --stage stage2`. Paired bootstrap clustered by query image (2,000 replicates). Holm over P3, P4."""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

from prism.utils import PROJECT_ROOT, save_json

R = PROJECT_ROOT / "outputs" / "results" / "pinpoint"
PRES = re.compile(r"same|keep|keeping|similar|still|retain|preserv", re.I)


def boot(a: pd.DataFrame, b: pd.DataFrame, col: str, mask=None, n: int = 2000, seed: int = 0) -> dict:
    """Paired bootstrap of mean(b - a) over rows in `mask`, resampling query-image clusters."""
    m = np.ones(len(a), bool) if mask is None else np.asarray(mask)
    d = (b[col].values - a[col].values)[m]
    g = a.qimg.values[m]
    ug = np.unique(g)
    idx = {x: np.flatnonzero(g == x) for x in ug}
    rng = np.random.default_rng(seed)
    bs = np.array([d[np.concatenate([idx[x] for x in rng.choice(ug, len(ug))])].mean() for _ in range(n)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"diff": float(d.mean()), "ci95": [float(lo), float(hi)], "frac_gt0": float((bs > 0).mean()), "frac_lt0": float((bs < 0).mean()),
            "n_rows": int(m.sum()), "n_clusters": int(len(ug))}


def main() -> None:
    sub = pd.read_parquet(R / "subset_ground_truth.parquet")
    P = {n: pd.read_csv(R / f"perrow_{n}.csv", dtype={"query_id": str}) for n in ("S0", "stage1_v2", "B1_prism_v2", "B2_simplified_v2_uniform", "B3_v2_without_agreement", "v3_final")}
    for df in P.values():
        assert list(df.query_id) == list(P["S0"].query_id)
    neg = (P["S0"].cat == "Negation").values
    pres = np.array([bool(PRES.search(t)) for t in sub.instruction])
    H = {
        "P3 v3 > Stage I v2 (mAP@10)": boot(P["stage1_v2"], P["v3_final"], "AP10"),
        "P4 v3 > PRISM v2 (mAP@10)": boot(P["B1_prism_v2"], P["v3_final"], "AP10"),
        "P1 Stage I v2 > S0 (mAP@10)": boot(P["S0"], P["stage1_v2"], "AP10"),
        "P2 PRISM v2 > Stage I v2 (mAP@10)": boot(P["stage1_v2"], P["B1_prism_v2"], "AP10"),
        "P5 v3 NegRecall@10 < PRISM v2 on Negation rows": boot(P["B1_prism_v2"], P["v3_final"], "NegR10", neg),
        "P6 v3 > simplified v2 B2 (mAP@10)": boot(P["B2_simplified_v2_uniform"], P["v3_final"], "AP10"),
    }
    sel_pres = boot(P["B2_simplified_v2_uniform"], P["B1_prism_v2"], "AP10", pres)
    sel_nopres = boot(P["B2_simplified_v2_uniform"], P["B1_prism_v2"], "AP10", ~pres)
    # P7: difference-in-differences with a joint cluster bootstrap
    d = P["B1_prism_v2"].AP10.values - P["B2_simplified_v2_uniform"].AP10.values
    g = P["S0"].qimg.values
    ug = np.unique(g)
    idx = {x: np.flatnonzero(g == x) for x in ug}
    rng = np.random.default_rng(0)
    did = []
    for _ in range(2000):
        ii = np.concatenate([idx[x] for x in rng.choice(ug, len(ug))])
        a, b = d[ii][pres[ii]], d[ii][~pres[ii]]
        if len(a) and len(b):
            did.append(a.mean() - b.mean())
    obs = d[pres].mean() - d[~pres].mean()
    H["P7 (B1 − B2) explicit-preservation rows − other rows"] = {"diff": float(obs), "ci95": [float(np.percentile(did, 2.5)), float(np.percentile(did, 97.5))],
                                                                  "rows_with_preservation_phrase": int(pres.sum()), "B1−B2 on preservation rows": sel_pres,
                                                                  "B1−B2 on other rows": sel_nopres}
    # Holm over P3, P4 (one-sided bootstrap p = 2 * share on the wrong side, capped at 1)
    prim = ["P3 v3 > Stage I v2 (mAP@10)", "P4 v3 > PRISM v2 (mAP@10)"]
    ps = {k: min(1.0, 2 * H[k]["frac_lt0"]) for k in prim}
    order = sorted(prim, key=lambda k: ps[k])
    holm, rejected_all = {}, True
    for i, k in enumerate(order):
        thr = 0.05 / (len(order) - i)
        rej = rejected_all and ps[k] <= thr
        rejected_all = rej
        holm[k] = {"p": ps[k], "threshold": thr, "supported": bool(rej)}
    for k, v in H.items():
        if "ci95" in v and k not in holm:
            want_neg = "NegRecall" in k
            v["supported"] = bool(v["ci95"][1] < 0) if want_neg else bool(v["ci95"][0] > 0)
    m = json.loads((R / "pinpoint_metrics.json").read_text())["metrics"]
    out = {"hypotheses": H, "holm_primary": holm, "metrics": m}
    save_json(out, R / "pinpoint_hypotheses.json")
    lines = ["# PinPoint fashion subset — pre-registered hypotheses (configs/r3_preregistration.md)", "",
             "| Hypothesis | Δ | 95% CI (cluster bootstrap) | verdict |", "|---|---|---|---|"]
    for k, v in H.items():
        verdict = ("supported (Holm)" if holm[k]["supported"] else "not supported (Holm)") if k in holm else (
            "supported" if v.get("supported") else ("—" if "supported" not in v else "not supported"))
        lines.append(f"| {k} | {v['diff']:+.4f} | [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}] | {verdict} |")
    lines += ["", "| System | mAP@10 | NegRecall@10 | any-pos R@10 | mAP@10 Negation | NegRecall@10 Negation |", "|---|---|---|---|---|---|"]
    for k, v in m.items():
        lines.append(f"| {k} | {v['mAP@10']:.4f} | {v['NegRecall@10']:.4f} | {v['anyR@10']:.4f} | {v['mAP@10_Negation']:.4f} | {v['NegRecall@10_Negation']:.4f} |")
    (R / "pinpoint_hypotheses.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

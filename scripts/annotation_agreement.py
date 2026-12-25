#!/usr/bin/env python
"""Inter-annotator agreement for the diagnostic subset + localisation accuracy of masks vs HUMAN labels.

Usage: python scripts/annotation_agreement.py A1 A2
Reports (on items annotated by both): Cohen's kappa per edit label, kappa for the global flag and the
rubric answers, and mean IoU of the changed-cell sets. If any PRISM masks are supplied later, the same
IoU is computed against each annotator — never against machine pseudo-labels.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from prism.utils import PROJECT_ROOT

LABELS = ["colour", "pattern", "graphic", "material", "sleeve", "neckline/collar", "length", "fit", "other"]


def kappa(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    cats = sorted(set(a) | set(b))
    po = float(np.mean(a == b))
    pe = sum(float(np.mean(a == c)) * float(np.mean(b == c)) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main() -> None:
    names = sys.argv[1:3]
    recs = [{json.loads(l)["qid"]: json.loads(l) for l in (PROJECT_ROOT / "data" / "annotations" / f"{n}.jsonl").read_text().splitlines()} for n in names]
    common = sorted(set(recs[0]) & set(recs[1]))
    if not common:
        print("no overlapping items")
        return
    A, B = [[r[q] for q in common] for r in recs]
    out = {"n_common": len(common)}
    for lab in LABELS:
        out[f"kappa_{lab}"] = kappa([lab in x["labels"] for x in A], [lab in x["labels"] for x in B])
    out["kappa_global"] = kappa([x["global_edit"] for x in A], [x["global_edit"] for x in B])
    out["kappa_edit_ok"] = kappa([x["target_satisfies_edit"] for x in A], [x["target_satisfies_edit"] for x in B])
    out["kappa_preserve_ok"] = kappa([x["target_preserves_rest"] for x in A], [x["target_preserves_rest"] for x in B])
    ious = []
    for x, y in zip(A, B):
        s, t = set(x["cells"]), set(y["cells"])
        if s or t:
            ious.append(len(s & t) / len(s | t))
    out["mean_cell_iou"] = float(np.mean(ious)) if ious else None
    # Round III fields (present only in records made with the extended tool)
    r3 = [(x, y) for x, y in zip(A, B) if "family_roles" in x and "family_roles" in y]
    if r3:
        fams = list(r3[0][0]["family_roles"])
        out["n_round3"] = len(r3)
        out["kappa_family_role"] = {f: kappa([x["family_roles"][f] for x, _ in r3], [y["family_roles"][f] for _, y in r3]) for f in fams}
        alt = [(set(x["alternatives_also_satisfy"]), set(y["alternatives_also_satisfy"])) for x, y in r3]
        out["kappa_alternative_valid"] = kappa([j in a for a, _ in alt for j in range(6)], [j in b for _, b in alt for j in range(6)])
    out["n_with_regions"] = len(ious)
    print(json.dumps(out, indent=1))
    (PROJECT_ROOT / "outputs" / "results" / f"annotation_agreement_{names[0]}_{names[1]}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Fill images whose official URL is dead (404/placeholder) from a CDLA mirror (DECISIONS.md D1).

Mirror used: Hugging Face `Plachta/FashionIQ` (fashionIQ_dataset.rar, complete 74,381-image PNG set);
only the dead-link ASINs are extracted into <mirror_images_root>. Copies mirror files for failed/placeholder ASINs into data/fashioniq/images_mirror/ and writes
data/fashioniq/image_sources.csv (asin, source in {official, mirror, missing}).

Usage: python -I scripts/fill_from_mirror.py <fashioniq_root> <mirror_images_root>
(run with -I: the mirror directory is untrusted downloaded data).
"""
import csv
import glob
import os
import shutil
import sys
from collections import Counter


def main() -> None:
    root, mroot = sys.argv[1], sys.argv[2]
    mirror = {}
    for pat in ("*.png", "*.jpg", os.path.join("*", "*.jpg")):
        for p in glob.glob(os.path.join(mroot, pat)):
            mirror.setdefault(os.path.basename(p).rsplit(".", 1)[0], p)
    out_dir = os.path.join(root, "images_mirror")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    with open(os.path.join(root, "download_manifest.csv")) as fh:
        for r in csv.DictReader(fh):
            a, st = r["asin"], r["status"]
            bad = st.startswith("fail") or "placeholder" in st
            if not bad:
                rows.append((a, "official", st))
            elif a in mirror:
                ext = os.path.splitext(mirror[a])[1]
                shutil.copyfile(mirror[a], os.path.join(out_dir, a + ext))
                rows.append((a, "mirror", st))
            else:
                rows.append((a, "missing", st))
    with open(os.path.join(root, "image_sources.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["asin", "source", "official_status"])
        w.writerows(sorted(rows))
    print(Counter(r[1] for r in rows))


if __name__ == "__main__":
    main()

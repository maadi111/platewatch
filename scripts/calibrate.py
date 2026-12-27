"""Turn the classifier's test confusion matrix into settings for the mismatch check.

Usage: python scripts/calibrate.py [data/confusion.csv]
Writes platewatch/confusable.json: for each registered model family, the families the
classifier mistakes it for often enough that seeing them is NOT evidence of a false plate.
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

from platewatch.taxonomy import CLASSES, family_of, group_of_family

ROOT = Path(__file__).resolve().parent.parent
MIN_RATE, MIN_COUNT = 0.03, 2


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "confusion.csv"
    rows = list(csv.reader(open(path)))
    classes = rows[0][1:]
    missing = [c for c in classes if c not in CLASSES]
    assert not missing, f"classes missing from taxonomy: {missing}"

    fam = defaultdict(lambda: defaultdict(int))
    total = cls_ok = fam_ok = grp_ok = 0
    for r in rows[1:]:
        t = family_of(r[0])
        for c, n in zip(classes, map(int, r[1:])):
            p = family_of(c)
            fam[t][p] += n
            total += n
            cls_ok += n * (c == r[0])
            fam_ok += n * (p == t)
            grp_ok += n * (group_of_family(p) == group_of_family(t))

    out = {}
    for t, preds in fam.items():
        n = sum(preds.values())
        conf = sorted(p for p, k in preds.items() if p != t and k >= MIN_COUNT and k / n >= MIN_RATE)
        if conf:
            out[t] = conf
    # look-alikes work both ways: if A is mistaken for B, treat B-for-A the same
    for t, conf in list(out.items()):
        for p in conf:
            out[p] = sorted(set(out.get(p, [])) | {t})
    (ROOT / "platewatch" / "confusable.json").write_text(json.dumps(out, indent=1, sort_keys=True))

    print(f"test images: {total}")
    print(f"exact class (generation) accuracy: {cls_ok / total:.4f}")
    print(f"model family accuracy:             {fam_ok / total:.4f}")
    print(f"coarse vehicle group accuracy:     {grp_ok / total:.4f}")
    print(f"families with confusable neighbours: {len(out)} of {len(fam)}")
    for t in sorted(out):
        print(f"  {t} -> {', '.join(out[t])}")


if __name__ == "__main__":
    main()

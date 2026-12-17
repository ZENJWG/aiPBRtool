"""Group a scan_materials CSV by category.

  python -I export_categories.py <scan.csv> <out dir>

Writes categories.csv (one row per unique texture name) and <class>.txt lists.
A name classified differently across TXDs takes its most common class.
"""
import csv
import sys
from collections import Counter, defaultdict
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
tex = defaultdict(list)
with open(src, newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        tex[r["texture"].lower()].append(r)

groups, mixed = defaultdict(list), 0
with open(out / "categories.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["texture", "category", "confidence", "source", "other_categories", "txds"])
    for k in sorted(tex):
        rows = tex[k]
        cnt = Counter(r["class"] for r in rows)
        cls = cnt.most_common(1)[0][0]
        best = max((r for r in rows if r["class"] == cls), key=lambda r: float(r["conf"]))
        others = sorted(set(cnt) - {cls})
        mixed += bool(others)
        w.writerow([best["texture"], cls, best["conf"], best["source"], " ".join(others),
                    " ".join(sorted({r["txd"] for r in rows}))])
        groups[cls].append(best["texture"])
for c, names in groups.items():
    (out / f"{c}.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
print(f"{len(tex)} unique names, {mixed} with differing categories across TXDs")
for c, names in sorted(groups.items(), key=lambda kv: -len(kv[1])):
    print(f"{c:<16}{len(names)}")

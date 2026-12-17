"""What each TXD is used for (vehicle / ped / weapon / map), and LOD names.

  python -I usage.py <GTA SA folder>    # writes categories\\usage.csv from the .ide files

Detection reads categories\\usage.csv; without it every TXD counts as unknown.
"""
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
USAGE_CSV = HERE / "categories" / "usage.csv"
CATEGORIES_CSV = HERE / "categories" / "categories.csv"
KIND = {"cars": "vehicle", "peds": "ped", "hier": "ped", "weap": "weapon",
        "objs": "map", "tobj": "map", "anim": "map"}
_usage = _base = None


def kind(txd: str) -> str:
    """'vehicle' | 'ped' | 'weapon' | 'map' | '' (unknown, or shared by several kinds)"""
    global _usage
    if _usage is None:
        _usage = {}
        if USAGE_CSV.exists():
            with open(USAGE_CSV, newline="", encoding="utf-8") as f:
                _usage = {r["txd"]: r["kind"] for r in csv.DictReader(f)}
    return _usage.get(txd.lower(), "")


def is_lod(txd: str, tex: str) -> bool:
    return bool(re.search(r"^lod|_lod|lod$|lod[_\d]", tex, re.I) or re.search(r"LOD|LoD", tex)
                or re.match(r"lod", txd, re.I))


def base_name(tex: str) -> str:
    """full-size texture name a LOD texture is derived from ('' if the name gives none)"""
    t = tex.lower()
    b = re.sub(r"^lod_?|_?lod(_?\w{0,2})?$", "", t)
    return b if b and b != t else ""


def base_class(tex: str) -> str:
    """category of the LOD's full-size texture from the last export ('' if unknown)"""
    global _base
    if _base is None:
        _base = {}
        if CATEGORIES_CSV.exists():
            with open(CATEGORIES_CSV, newline="", encoding="utf-8") as f:
                _base = {r["texture"].lower(): r["category"] for r in csv.DictReader(f)}
    c = _base.get(base_name(tex), "")
    return "" if c == "generic" else c


def main():
    kinds = defaultdict(set)
    for f in (Path(sys.argv[1]) / "data").rglob("*.ide"):
        sec = None
        for line in f.read_text("latin1").splitlines():
            line = line.split("#")[0].strip()
            if not line:
                continue
            if "," not in line:
                sec = None if line.lower() == "end" else line.lower()
                continue
            c = [v.strip().lower() for v in line.split(",")]
            if sec in KIND and len(c) > 2:
                kinds[c[2]].add(KIND[sec])
    USAGE_CSV.parent.mkdir(exist_ok=True)
    with open(USAGE_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["txd", "kind"])
        for t in sorted(kinds):
            if len(kinds[t]) == 1:
                w.writerow([t, next(iter(kinds[t]))])
    print(f"{len(kinds)} TXDs, {sum(len(v) > 1 for v in kinds.values())} shared by several kinds -> {USAGE_CSV}")


if __name__ == "__main__":
    main()

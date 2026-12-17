"""Contact sheet from a scan_materials CSV: python -I contact_sheet.py <scan.csv> <thumbs> <out.png> <filter>
filter: python expression over row fields (txd, texture, cls, source, conf, top1...), e.g. "cls=='screen'"."""
import csv
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw

csv_path, thumbs, out, expr = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
n = int(sys.argv[5]) if len(sys.argv) > 5 else 48
rows = []
with open(csv_path, encoding="utf-8") as f:
    for r in csv.DictReader(f):
        env = dict(r, cls=r["class"], conf=float(r["conf"]))
        if eval(expr, {}, env):  # noqa: S307 - local tool, trusted input
            rows.append(r)
random.Random(1).shuffle(rows)
rows = rows[:n]
cols, cw, ch = 8, 160, 130
sheet = Image.new("RGB", (cols * cw, max(1, (len(rows) + cols - 1) // cols) * ch), "white")
d = ImageDraw.Draw(sheet)
for i, r in enumerate(rows):
    x, y = (i % cols) * cw, (i // cols) * ch
    p = thumbs / f"{r['txd']}__{r['texture']}.jpg"
    if p.exists():
        im = Image.open(p)
        sheet.paste(im, (x + (cw - im.width) // 2, y))
    d.text((x + 2, y + 98), r["texture"][:24], fill="black")
    d.text((x + 2, y + 110), f"{r['class'][:10]} {r['source'][:9]} {r['conf']}", fill="blue")
sheet.save(out)
print(len(rows), "->", out)

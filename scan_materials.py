"""Classification-only scan of a TXD folder (no maps written).

  python -I scan_materials.py <txd or folder> <out.csv> [--thumbs dir] [--workers N]
  python -I scan_materials.py --rescore <out.csv>      # re-run detection from cached features

CSV: txd, texture, w, h, class, normal, source, conf, top1..top3 (class:prob).
CLIP image features are cached next to the CSV (<csv>.feats.npy / .keys.csv),
so after editing materials.py (classes, prompts, name rules, thresholds)
--rescore reclassifies everything in seconds without decoding TXDs again.
The class column can be edited and the CSV passed to pbr_batch --materials.
"""
import argparse
import csv
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import materials  # noqa: E402
import rwtxd  # noqa: E402
from engine import Classifier, softmax_over  # noqa: E402

HEADER = ["txd", "texture", "w", "h", "class", "normal", "source", "conf", "top1", "top2", "top3"]


def load(f: Path):
    out = []
    try:
        for t in rwtxd.read_txd(f):
            if t.name.lower().endswith("_ps") or re.search(materials.SKIP_TEX, t.name, re.I):
                continue
            out.append((t.name, t.width, t.height, t.image().convert("RGB")))  # full size, as pbr_batch
    except Exception as e:  # noqa: BLE001
        print(f"! {f.name}: {e}", file=sys.stderr)
    return f, out


def bounded(ex, fn, items, ahead):
    """ex.map with at most `ahead` decoded TXDs in flight (ex.map queues all of
    them, and decoded images pile up in RAM -> MemoryError)."""
    from collections import deque
    q, it = deque(), iter(items)
    for x in it:
        q.append(ex.submit(fn, x))
        if len(q) >= ahead:
            break
    while q:
        yield q.popleft().result()
        nxt = next(it, None)
        if nxt is not None:
            q.append(ex.submit(fn, nxt))


def row(clf, allc, ov, txd, name, w, h, feats):
    lg = clf.logits_from(torch.from_numpy(feats))
    top = sorted(softmax_over(lg, allc).items(), key=lambda kv: -kv[1])[:3]
    m = materials.resolve(txd, name, lambda pool: softmax_over(lg, pool), ov)
    return [txd, name, w, h, m.cls, f"{m.normal:.2f}", m.source, f"{m.conf:.2f}",
            *[f"{k}:{v:.2f}" for k, v in top]]


def paths(csv_path: Path):
    return csv_path.with_suffix(".feats.npy"), csv_path.with_suffix(".keys.csv")


def rescore(csv_path: Path):
    fp, kp = paths(csv_path)
    feats = np.load(fp)
    with open(kp, newline="", encoding="utf-8") as f:
        keys = list(csv.reader(f))
    clf = Classifier(torch.device("cuda"), materials.CLIP_CLASSES)
    ov = materials.Overrides(None)
    allc = [k for k in materials.CLASSES if materials.CLASSES[k]["prompts"]]
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(HEADER)
        for (txd, name, w, h), fe in zip(keys, feats):
            wr.writerow(row(clf, allc, ov, txd, name, w, h, fe.astype(np.float32)))
    print(f"rescored {len(keys)} textures -> {csv_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path, nargs="?")
    p.add_argument("csv", type=Path, nargs="?")
    p.add_argument("--rescore", type=Path, metavar="CSV")
    p.add_argument("--thumbs", type=Path)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    if a.rescore:
        return rescore(a.rescore)
    src = a.input
    txds = [src] if src.is_file() else sorted(src.rglob("*.txd"))
    txds = [f for f in txds if not f.stem.lower().endswith("_ps")
            and not re.search(materials.SKIP_TXD, f.stem, re.I)]
    if a.thumbs:
        a.thumbs.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    clf = Classifier(dev, materials.CLIP_CLASSES)
    ov = materials.Overrides(None)
    allc = [k for k in materials.CLASSES if materials.CLASSES[k]["prompts"]]
    a.csv.parent.mkdir(parents=True, exist_ok=True)
    keys, feats = [], []
    t0 = time.time()
    with open(a.csv, "w", newline="", encoding="utf-8") as fh, ThreadPoolExecutor(a.workers) as ex:
        wr = csv.writer(fh)
        wr.writerow(HEADER)
        for i, (f, texs) in enumerate(bounded(ex, load, txds, a.workers * 2)):
            for name, w, h, img in texs:
                x = torch.from_numpy(np.array(img)).to(dev).permute(2, 0, 1)[None].float() / 255
                fe = clf.features(x).cpu().numpy()
                keys.append([f.stem, name, w, h])
                feats.append(fe.astype(np.float16))
                wr.writerow(row(clf, allc, ov, f.stem, name, w, h, fe))
                if a.thumbs:
                    img.thumbnail((96, 96))
                    img.save(a.thumbs / f"{f.stem}__{name}.jpg", quality=80)
            if i % 100 == 0:
                fh.flush()
                print(f"{i}/{len(txds)} txd, {len(keys)} textures, {time.time() - t0:.0f} s", flush=True)
    fp, kp = paths(a.csv)
    np.save(fp, np.stack(feats))
    with open(kp, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(keys)
    print(f"done: {len(keys)} textures in {time.time() - t0:.0f} s -> {a.csv}")


if __name__ == "__main__":
    main()

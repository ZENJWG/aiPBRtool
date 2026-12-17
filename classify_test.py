"""Classification-only dry run: python -I classify_test.py <txd or folder> [--thumbs <dir>]"""
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import materials  # noqa: E402
import rwtxd  # noqa: E402
from engine import Classifier, softmax_over  # noqa: E402

src = Path(sys.argv[1])
thumbs = Path(sys.argv[sys.argv.index("--thumbs") + 1]) if "--thumbs" in sys.argv else None
if thumbs:
    thumbs.mkdir(parents=True, exist_ok=True)
txds = [src] if src.is_file() else sorted(src.rglob("*.txd"))
dev = torch.device("cuda")
clf = Classifier(dev, materials.CLIP_CLASSES)
ov = materials.Overrides(None)
allc = [k for k in materials.CLASSES if materials.CLASSES[k]["prompts"]]
for f in txds:
    for t in rwtxd.read_txd(f):
        img = t.image().convert("RGB")
        x = torch.from_numpy(np.array(img)).to(dev).permute(2, 0, 1)[None].float() / 255
        lg = clf.logits(x)
        top = sorted(softmax_over(lg, allc).items(), key=lambda kv: -kv[1])[:3]
        m = materials.resolve(f.stem, t.name, lambda pool: softmax_over(lg, pool), ov)
        print(f"{f.stem + '/' + t.name:<42} -> {m.cls:<14} n{m.normal:.1f} ({m.source} {m.conf:.2f})   clip top: "
              + ", ".join(f"{k} {v:.2f}" for k, v in top))
        if thumbs:
            img.thumbnail((160, 160))
            img.save(thumbs / f"{f.stem}__{t.name}.png")

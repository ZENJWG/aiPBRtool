"""Rearrange default pbrtools PNG channels without AI inference."""
from __future__ import annotations

import argparse
from pathlib import Path
from PIL import Image, ImageOps

CHANNELS = ("normal_x", "normal_y", "roughness", "metallic", "smoothness",
            "normal_x_inv", "normal_y_inv", "0", "1")


def parse_layout(value: str) -> tuple[str, ...]:
    channels = tuple(part.strip().lower() for part in value.split(","))
    if len(channels) != 4 or any(c not in CHANNELS for c in channels):
        raise argparse.ArgumentTypeError("specify four comma-separated channels from: " + ", ".join(CHANNELS))
    return channels


def repack(im: Image.Image, layout: tuple[str, ...]) -> Image.Image:
    if im.mode not in ("RGB", "RGBA"):
        raise ValueError("expected a default RGB or RGBA pbrtools map")
    x, y, rough = im.split()[:3]
    zero = Image.new("L", im.size, 0)
    maps = {"normal_x": x, "normal_y": y, "roughness": rough,
            "metallic": im.getchannel("A") if im.mode == "RGBA" else zero,
            "smoothness": ImageOps.invert(rough), "normal_x_inv": ImageOps.invert(x),
            "normal_y_inv": ImageOps.invert(y), "0": zero,
            "1": Image.new("L", im.size, 255)}
    return Image.merge("RGBA", tuple(maps[c] for c in layout))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="default _ps/_rs PNG or directory of such PNGs")
    p.add_argument("output", type=Path, help="separate output directory")
    p.add_argument("--rgba", required=True, type=parse_layout,
                   help="R,G,B,A in order: " + ", ".join(CHANNELS))
    p.add_argument("--force", action="store_true", help="overwrite existing destination PNGs")
    a = p.parse_args()
    src, dst = a.input.resolve(), a.output.resolve()
    if not src.exists():
        p.error(f"input does not exist: {src}")
    root = src if src.is_dir() else src.parent
    if dst == root or (src.is_dir() and (src in dst.parents or dst in src.parents)):
        p.error("choose a separate output directory outside the input tree")
    def is_map(f: Path) -> bool:
        return f.is_file() and f.suffix.lower() == ".png" and f.stem.lower().endswith(("_ps", "_rs"))
    files = [src] if src.is_file() and is_map(src) else (
        sorted(f for f in src.rglob("*") if is_map(f)) if src.is_dir() else [])
    if not files:
        p.error("no default _ps.png or _rs.png maps found")
    made = skipped = failed = 0
    for f in files:
        target = dst / f.relative_to(root)
        if target.resolve() == f.resolve():
            print(f"FAIL: output resolves to input: {f}")
            failed += 1
            continue
        if target.exists() and not a.force:
            skipped += 1
            continue
        try:
            with Image.open(f) as im:
                result = repack(im, a.rgba)
            target.parent.mkdir(parents=True, exist_ok=True)
            result.save(target)
            made += 1
        except (OSError, ValueError) as e:
            print(f"FAIL {f}: {e}")
            failed += 1
    print(f"Repacked {made}; skipped {skipped}; failed {failed}. PNG only; source maps unchanged.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
GTA SA (RoSA / Proper Shaders) diffuse -> packed "_ps" shadermap batch driver.

Output format (MixMods Proper Shaders packed shadermap):
  R = Normal X
  G = Normal Y (up; OpenGL)
  B = Roughness
  A = Metallic (optional)
  -> <texture>_ps.dds : DXT1 (no metallic) or DXT5 (with metallic), full mipmaps
  -> <texture>_ps.png : same data, lossless (for Magic.TXD import / inspection)

Runs against a local ComfyUI server (started by pbr_batch.bat). Per texture:
  diffuse [--PBRify 4x upscaler if small] --> work image
  work --PBRify NormalV3 (DirectX, flipped to OpenGL) / RoughnessV2  [default]
  --marigold: work --Marigold IID appearance v1.1 --> metallic (alpha, DXT5)
  --marigold --normal-source marigold|blend: Marigold normals v1.1

Calibrated on RoSA hydrant vs the mod's own _ps: PBRify normals after the
green flip match OpenGL (+0.7 correlation with height/luminance slopes);
Marigold normals/metallic are unreliable on UV atlases, hence opt-in.

Input may be loose images, .txd files (PC/D3D9), or a folder mixing both.
For a TXD "dynamic_2.txd" the output is:
  <out>\\dynamic_2_ps.txd          ready for modloader (next to dynamic_2.txd)
  <out>\\dynamic_2\\<tex>_ps.png/.dds editable per-texture shadermaps
  <out>\\_extracted\\dynamic_2\\     decoded source diffuse
Repack after hand-editing PNGs (no AI, recompresses changed PNGs):
  pbr_batch.py --pack <out>\\dynamic_2 <out>\\dynamic_2_ps.txd

Run with ComfyUI's embedded Python:
  python_embeded\\python.exe -I pbr_batch.py <input> <output_dir> [options]
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # rwtxd.py (python -I drops the script dir)
TEXCONV = HERE / "tools" / "texconv.exe"
EXTS = {".png", ".tga", ".dds", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
UPSCALER = "4x-PBRify-UpscalerV4.safetensors"
M_NORMAL = "1x-PBRify_NormalV3.pth"
M_ROUGH = "1x-PBRify_RoughnessV2.pth"
M_HEIGHT = "1x-PBRify_Height.pth"
IID = "prs-eth/marigold-iid-appearance-v1-1"
MNORM = "prs-eth/marigold-normals-v1-1"
RW_NAME_MAX = 31  # RenderWare texture name limit


# --------------------------------------------------------------------- server
class Comfy:
    def __init__(self, url: str):
        self.url = url.rstrip("/")
        self.client = uuid.uuid4().hex

    def _req(self, path, data=None, timeout=60):
        body, headers = None, {}
        if data is not None:
            body = json.dumps(data).encode()
            headers["Content-Type"] = "application/json"
        r = urllib.request.Request(self.url + path, data=body, headers=headers)
        with urllib.request.urlopen(r, timeout=timeout) as f:
            return f.read()

    def wait_ready(self, seconds: int) -> bool:
        end = time.time() + seconds
        while time.time() < end:
            try:
                self._req("/system_stats", timeout=5)
                return True
            except Exception:
                time.sleep(2)
        return False

    def upload(self, png: bytes, name: str) -> str:
        boundary = uuid.uuid4().hex
        head = (
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"subfolder\"\r\n\r\npbrbatch\r\n"
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n"
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{name}\"\r\n"
            "Content-Type: image/png\r\n\r\n")
        body = head.encode() + png + f"\r\n--{boundary}--\r\n".encode()
        r = urllib.request.Request(
            self.url + "/upload/image", data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        with urllib.request.urlopen(r, timeout=120) as f:
            info = json.loads(f.read())
        sub = info.get("subfolder", "")
        return f"{sub}/{info['name']}" if sub else info["name"]

    def run(self, graph: dict, timeout: int) -> dict:
        res = json.loads(self._req("/prompt", {"prompt": graph, "client_id": self.client}))
        if res.get("node_errors"):
            raise RuntimeError(json.dumps(res["node_errors"], indent=1))
        pid = res["prompt_id"]
        end = time.time() + timeout
        while time.time() < end:
            hist = json.loads(self._req(f"/history/{pid}"))
            if pid in hist:
                st = hist[pid].get("status", {})
                if st.get("status_str") == "error":
                    msgs = [m for m in st.get("messages", []) if m[0] == "execution_error"]
                    raise RuntimeError(json.dumps(msgs, indent=1)[:4000])
                return hist[pid]["outputs"]
            time.sleep(0.5)
        raise TimeoutError(f"prompt {pid} did not finish in {timeout}s")

    def fetch(self, img: dict) -> Image.Image:
        q = urllib.parse.urlencode({"filename": img["filename"],
                                    "subfolder": img.get("subfolder", ""),
                                    "type": img.get("type", "output")})
        return Image.open(io.BytesIO(self._req(f"/view?{q}", timeout=120))).copy()


# ---------------------------------------------------------------------- graph
def build_graph(image_name, target, upscale, want_iid, want_mnormal, want_height,
                steps, ensemble, res) -> dict:
    g: dict = {}

    def node(nid, cls, **inputs):
        g[nid] = {"class_type": cls, "inputs": inputs}
        return [nid, 0]

    base = node("load", "LoadImage", image=image_name)
    if upscale:
        up = node("upm", "UpscaleModelLoader", model_name=UPSCALER)
        base = node("up", "ImageUpscaleWithModel", upscale_model=up, image=base)
    if target:
        base = node("fit", "ImageScale", image=base, upscale_method="lanczos",
                    width=target[0], height=target[1], crop="disabled")

    outs = {"work": base}
    models = [("pnormal", M_NORMAL), ("prough", M_ROUGH)]
    if want_height:
        models.append(("height", M_HEIGHT))
    for key, model in models:
        m = node(key + "_m", "UpscaleModelLoader", model_name=model)
        outs[key] = node(key, "ImageUpscaleWithModel", upscale_model=m, image=base)

    common = dict(seed=123, denoise_steps=steps, ensemble_size=ensemble,
                  processing_resolution=res, scheduler="DDIMScheduler",
                  use_taesd_vae=False, keep_model_loaded=True)
    if want_iid:
        iid_m = node("iid_m", "MarigoldModelLoader", model=IID)
        iid = node("iid", "MarigoldDepthEstimation_v2", marigold_model=iid_m, image=base, **common)
        outs["malbedo"] = node("malb", "ImageFromBatch", image=iid, batch_index=0, length=1)
        outs["mmaterial"] = node("mmat", "ImageFromBatch", image=iid, batch_index=1, length=1)
    if want_mnormal:
        mn_m = node("mn_m", "MarigoldModelLoader", model=MNORM)
        outs["mnormal"] = node("mn", "MarigoldDepthEstimation_v2", marigold_model=mn_m, image=base, **common)

    for key, ref in outs.items():
        node("save_" + key, "SaveImage", images=ref, filename_prefix=f"pbrbatch/{key}")
    return g


# ----------------------------------------------------------------- helpers
def f32(img: Image.Image, mode="RGB") -> np.ndarray:
    return np.asarray(img.convert(mode), dtype=np.float32) / 255.0


def u8(a: np.ndarray) -> np.ndarray:
    return np.clip(a * 255.0 + 0.5, 0, 255).astype(np.uint8)


def resize_f(a: np.ndarray, size) -> np.ndarray:
    """Resize a float HxW or HxWxC array with Lanczos (per channel, mode F)."""
    if a.shape[1] == size[0] and a.shape[0] == size[1]:
        return a
    if a.ndim == 2:
        return np.asarray(Image.fromarray(np.ascontiguousarray(a), "F").resize(size, Image.LANCZOS))
    return np.stack([resize_f(a[..., c], size) for c in range(a.shape[2])], -1)


def lowpass(a: np.ndarray, radius: float) -> np.ndarray:
    h, w = a.shape[:2]
    small = (max(1, round(w / radius)), max(1, round(h / radius)))
    chans = [np.asarray(Image.fromarray(np.ascontiguousarray(a[..., c]), "F")
                        .resize(small, Image.BOX).resize((w, h), Image.BILINEAR))
             for c in range(a.shape[2])]
    return np.stack(chans, -1)


def decode_normal_gl(img: Image.Image, dx_source: bool) -> np.ndarray:
    """RGB normal image -> float XYZ in OpenGL (Y+) convention."""
    n = f32(img) * 2.0 - 1.0
    if dx_source:
        n[..., 1] = -n[..., 1]
    return n


def normalize(n: np.ndarray) -> np.ndarray:
    n = n.copy()
    n[..., 2] = np.maximum(n[..., 2], 1e-4)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def texconv(png: Path, out_dir: Path, fmt: str) -> None:
    # --ignore-srgb: _ps data is linear; editors often tag PNGs as sRGB
    cmd = [str(TEXCONV), "-nologo", "-y", "--ignore-srgb", "-f", fmt, "-m", "0", "-ft", "dds",
           "-o", str(out_dir), str(png)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"texconv failed: {r.stdout.strip()} {r.stderr.strip()}")


def ps_format(png: Path) -> str:
    """DXT5 when the PNG carries a non-trivial alpha (metallic), else DXT1."""
    im = Image.open(png)
    if "A" in im.getbands() and im.getchannel("A").getextrema() != (255, 255):
        return "BC3_UNORM"
    return "BC1_UNORM"


def pack_dir(folder: Path, txd_path: Path, order: list[str] | None = None) -> int:
    """Build <txd_path> from every <name>_ps.png (or .dds) in folder.
    A PNG newer than its DDS (hand-edited) is recompressed first."""
    import rwtxd
    stems = {p.stem for p in folder.glob("*_ps.png")} | {p.stem for p in folder.glob("*_ps.dds")}
    if order:
        names = [n for n in order if n in stems] + sorted(stems - set(order))
    else:
        names = sorted(stems)
    texs = []
    for stem in names:
        png, dds = folder / f"{stem}.png", folder / f"{stem}.dds"
        if png.exists() and (not dds.exists() or png.stat().st_mtime > dds.stat().st_mtime):
            if not TEXCONV.exists():
                raise RuntimeError(f"texconv missing ({TEXCONV})")
            texconv(png, folder, ps_format(png))
        if len(stem) > rwtxd.NAME_MAX:
            print(f"  WARN skip '{stem}': name over {rwtxd.NAME_MAX} chars")
            continue
        texs.append(rwtxd.read_dds(dds, stem))
    if not texs:
        return 0
    txd_path.parent.mkdir(parents=True, exist_ok=True)
    rwtxd.write_txd(txd_path, texs)
    return len(texs)


def extract_txd(txd: Path, dest: Path) -> list[str]:
    """Decode every non-_ps texture of a TXD to <dest>/<name>.png; returns names."""
    import rwtxd
    dest.mkdir(parents=True, exist_ok=True)
    names = []
    for t in rwtxd.read_txd(txd):
        if t.name.lower().endswith("_ps"):
            continue
        try:
            img = t.image()
        except ValueError as e:
            print(f"  WARN {txd.name}/{t.name}: {e}")
            continue
        out = dest / f"{t.name}.png"
        if not out.exists():
            img.save(out)
        names.append(t.name)
    return names


# ----------------------------------------------------------------- per texture
def process(c: Comfy, path: Path, rel: Path, out_dir: Path, a) -> None:
    dst = out_dir / rel.parent
    dst.mkdir(parents=True, exist_ok=True)
    ps_name = f"{rel.stem}_ps"
    ps_png = dst / f"{ps_name}.png"
    if ps_png.exists() and not a.force:
        print(f"  skip (done): {rel}")
        return
    if len(ps_name) > RW_NAME_MAX:
        print(f"  WARN texture name '{ps_name}' is {len(ps_name)} chars (RenderWare max {RW_NAME_MAX})")

    src = Image.open(path)
    src.load()
    w, h = src.size
    buf = io.BytesIO()
    src.convert("RGB").save(buf, "PNG")
    name = c.upload(buf.getvalue(), "_".join(rel.with_suffix("").parts) + ".png")

    # work resolution: upscale small sources (models behave better), clamp large ones
    upscale = a.upscale and max(w, h) < a.upscale_below
    k = 4 if upscale else 1
    tw, th = w * k, h * k
    if max(tw, th) > a.max_size:
        s = a.max_size / max(tw, th)
        tw, th = max(8, round(tw * s / 8) * 8), max(8, round(th * s / 8) * 8)
    target = None if (tw, th) == (w * k, h * k) else (tw, th)

    want_iid = a.marigold and (a.metallic != "never" or a.rough_source != "pbrify" or a.keep_maps)
    want_mn = a.marigold and (a.normal_source != "pbrify" or a.keep_maps)
    graph = build_graph(name, target, upscale, want_iid, want_mn, a.keep_maps,
                        a.steps, a.ensemble, a.resolution)
    outs = c.run(graph, a.timeout)
    imgs = {k[5:]: c.fetch(v["images"][0]) for k, v in outs.items() if k.startswith("save_")}
    work = imgs["work"].size

    # output size of the shadermap
    if a.ps_size == "source":
        size = (w, h)
    elif a.ps_size == "work":
        size = work
    else:
        s = int(a.ps_size) / max(w, h)
        size = (max(4, round(w * s)), max(4, round(h * s)))
    if a.ps_max and max(size) > a.ps_max:
        s = a.ps_max / max(size)
        size = (max(4, round(size[0] * s)), max(4, round(size[1] * s)))
    size = (max(4, size[0] // 4 * 4), max(4, size[1] // 4 * 4))  # BC block alignment

    # --- normal (OpenGL Y+)
    pn = decode_normal_gl(imgs["pnormal"].resize(work, Image.LANCZOS) if imgs["pnormal"].size != work
                          else imgs["pnormal"], dx_source=True)  # PBRify emits DirectX
    normals = {"pbrify": pn}
    if "mnormal" in imgs:
        mimg = imgs["mnormal"]
        mimg = mimg if mimg.size == work else mimg.resize(work, Image.LANCZOS)
        normals["marigold"] = decode_normal_gl(mimg, dx_source=False)  # Marigold is Y+
    if a.normal_source == "blend" and "marigold" in normals:
        n = normalize(normals["pbrify"]) + normalize(normals["marigold"])
    else:
        n = normals.get(a.normal_source, normals["pbrify"])
    n = normalize(resize_f(n, size))
    if a.flip_x:
        n[..., 0] = -n[..., 0]

    # --- roughness
    rough = f32(imgs["prough"], "L")
    mat = None
    if "mmaterial" in imgs:
        mat = f32(imgs["mmaterial"])
        mat = resize_f(mat, (rough.shape[1], rough.shape[0]))
        if a.rough_source == "marigold":
            rough = mat[..., 0]
        elif a.rough_source == "blend":
            rough = 0.5 * rough + 0.5 * mat[..., 0]
    rough = np.clip(resize_f(rough, size) * a.rough_scale + a.rough_bias, 0.0, 1.0)

    # --- metallic (optional alpha)
    metal = None
    if mat is not None and a.metallic != "never":
        m = resize_f(mat[..., 1], size)
        m = np.where(m >= a.metal_threshold, np.clip(m * a.metal_scale, 0, 1), 0.0)
        coverage = float((m > 0).mean())
        if a.metallic == "always" or coverage >= a.metal_min_coverage:
            metal = m

    rgb = [u8(n[..., 0] * 0.5 + 0.5), u8(n[..., 1] * 0.5 + 0.5), u8(rough)]
    if metal is not None:
        Image.fromarray(np.dstack(rgb + [u8(metal)]), "RGBA").save(ps_png)
        fmt = "BC3_UNORM"  # DXT5
    else:
        Image.fromarray(np.dstack(rgb), "RGB").save(ps_png)
        fmt = "BC1_UNORM"  # DXT1
    if a.dds:
        texconv(ps_png, dst, fmt)
        ps_png.touch()  # keep PNG <= DDS mtime order consistent for pack_dir
        (dst / f"{ps_name}.dds").touch()

    if a.keep_maps:
        md = out_dir / "_maps" / rel.parent
        md.mkdir(parents=True, exist_ok=True)
        st = rel.stem
        imgs["work"].convert("RGB").save(md / f"{st}_work.png")
        Image.fromarray(u8(normalize(pn) * 0.5 + 0.5)).save(md / f"{st}_normal_pbrify_gl.png")
        if "marigold" in normals:
            Image.fromarray(u8(normalize(normals["marigold"]) * 0.5 + 0.5)).save(
                md / f"{st}_normal_marigold_gl.png")
        if "malbedo" in imgs:
            up = f32(imgs["work"])
            ma = resize_f(f32(imgs["malbedo"]), work)
            ratio = np.clip((lowpass(ma, 24) + 1e-3) / (lowpass(up, 24) + 1e-3), 0.25, 4.0) ** 0.8
            Image.fromarray(u8(np.clip(up * ratio, 0, 1))).save(md / f"{st}_albedo_delit.png")
            Image.fromarray(u8(mat[..., 0])).save(md / f"{st}_roughness_marigold.png")
            Image.fromarray(u8(mat[..., 1])).save(md / f"{st}_metallic_marigold.png")
        imgs["prough"].convert("L").save(md / f"{st}_roughness_pbrify.png")
        if "height" in imgs:
            imgs["height"].convert("L").save(md / f"{st}_height.png")

    kind = "DXT5 +metal" if metal is not None else "DXT1"
    print(f"  ok   {rel}  {w}x{h} -> {ps_name} {size[0]}x{size[1]} {kind}"
          f"{'' if a.dds else ' (png only)'}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--server", default="http://127.0.0.1:8188")
    g = p.add_argument_group("size")
    g.add_argument("--ps-size", default="source",
                   help="shadermap size: source (match diffuse, default) | work | <long edge px>")
    g.add_argument("--upscale-below", type=int, default=1024,
                   help="run the PBRify 4x upscaler first when the source long edge is below this")
    g.add_argument("--no-upscale", dest="upscale", action="store_false")
    g.add_argument("--max-size", type=int, default=2048, help="clamp the working resolution")
    g.add_argument("--ps-max", type=int, default=1024,
                   help="cap the _ps long edge (the mod ships 1024 maps for 2048 diffuse); 0 = no cap")
    g = p.add_argument_group("maps")
    g.add_argument("--marigold", action="store_true",
                   help="enable Marigold (metallic -> alpha/DXT5, optional roughness/normal blend). "
                        "Off by default: unreliable on UV-atlas textures")
    g.add_argument("--normal-source", choices=["pbrify", "marigold", "blend"], default="pbrify",
                   help="marigold/blend need --marigold")
    g.add_argument("--flip-x", action="store_true", help="invert normal X (R) if it reads mirrored")
    g.add_argument("--rough-source", choices=["pbrify", "marigold", "blend"], default="pbrify")
    g.add_argument("--rough-scale", type=float, default=1.0)
    g.add_argument("--rough-bias", type=float, default=0.0)
    g.add_argument("--metallic", choices=["auto", "always", "never"], default="auto",
                   help="auto = write alpha/DXT5 only when enough of the texture is metal")
    g.add_argument("--metal-threshold", type=float, default=0.6)
    g.add_argument("--metal-min-coverage", type=float, default=0.02,
                   help="fraction of pixels that must be metal for 'auto' to keep the alpha")
    g.add_argument("--metal-scale", type=float, default=1.0)
    g = p.add_argument_group("output")
    g.add_argument("--no-dds", dest="dds", action="store_false", help="write only _ps.png")
    g.add_argument("--keep-maps", action="store_true",
                   help="also write separate maps (normals, roughness, metallic, height, de-lit albedo) to <output>\\_maps")
    g.add_argument("--force", action="store_true", help="redo textures that already have outputs")
    g.add_argument("--pack", action="store_true",
                   help="no AI: pack <input> folder of *_ps.png/.dds (e.g. hand-edited) into <output>.txd")
    g = p.add_argument_group("marigold quality")
    g.add_argument("--steps", type=int, default=4)
    g.add_argument("--ensemble", type=int, default=3)
    g.add_argument("--resolution", type=int, default=768)
    g.add_argument("--timeout", type=int, default=900)
    a = p.parse_args()

    if a.ps_size not in ("source", "work") and not a.ps_size.isdigit():
        p.error("--ps-size must be source, work or a pixel count")
    if a.dds and not TEXCONV.exists():
        print(f"texconv not found at {TEXCONV}; writing PNG only")
        a.dds = False

    inp, out = Path(a.input).resolve(), Path(a.output).resolve()

    if a.pack:  # repack edited _ps PNG/DDS files into a TXD, no AI involved
        txd = out if out.suffix.lower() == ".txd" else out.with_suffix(".txd")
        n = pack_dir(inp, txd)
        print(f"packed {n} textures -> {txd}" if n else f"no *_ps.png/.dds in {inp}")
        return 0 if n else 1

    # jobs: (source image, display/relative path, output dir)
    jobs: list[tuple[Path, Path, Path]] = []
    txds: list[tuple[Path, Path, list[str]]] = []  # (txd folder, txd file, texture order)
    root = inp.parent if inp.is_file() else inp
    candidates = [inp] if inp.is_file() else sorted(f for f in inp.rglob("*") if f.is_file())
    for f in candidates:
        stem = f.stem.lower()
        if stem.endswith("_ps") or out in f.parents:
            continue
        rel = f.relative_to(root)
        if f.suffix.lower() == ".txd":
            tdir = out / rel.parent / f.stem
            stage = out / "_extracted" / rel.parent / f.stem
            try:
                names = extract_txd(f, stage)
            except Exception as e:
                print(f"  FAIL reading {rel}: {e}")
                continue
            print(f"{rel}: {len(names)} textures")
            for nm in names:
                jobs.append((stage / f"{nm}.png", Path(f"{nm}.png"), tdir))
            txds.append((tdir, out / rel.parent / f"{f.stem}_ps.txd", [n + "_ps" for n in names]))
        elif f.suffix.lower() in EXTS:
            jobs.append((f, rel, out))
    if not jobs:
        print(f"no textures or .txd files found in {inp}")
        return 1

    c = Comfy(a.server)
    if not c.wait_ready(180):
        print(f"ComfyUI not reachable at {a.server}")
        return 2
    print(f"{len(jobs)} textures ({len(txds)} TXDs)  marigold={a.marigold}  ps-max={a.ps_max}  dds={a.dds}")
    failed = 0
    for i, (f, rel, odir) in enumerate(jobs, 1):
        label = rel if odir == out else Path(odir.name) / rel
        print(f"[{i}/{len(jobs)}] {label}", flush=True)
        try:
            process(c, f, rel, odir, a)
        except Exception as e:  # keep the batch going
            failed += 1
            print(f"  FAIL {label}: {e}")
        sys.stdout.flush()

    if a.dds:
        for tdir, txd, order in txds:
            try:
                n = pack_dir(tdir, txd, order)
                print(f"TXD  {txd.relative_to(out)}: {n} textures")
            except Exception as e:
                failed += 1
                print(f"  FAIL packing {txd.name}: {e}")
    print(f"done: {len(jobs) - failed} ok, {failed} failed -> {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

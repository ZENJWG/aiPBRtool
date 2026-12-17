"""
GTA SA (RoSA / Proper Shaders) diffuse -> packed "_ps" shadermap batch driver.

Output format (MixMods Proper Shaders packed shadermap):
  R = Normal X
  G = Normal Y (up; OpenGL)
  B = Roughness
  A = Metallic (optional)
  -> <txd>_ps.txd     : DXT1 (no metallic) or DXT5 (with metallic), full mipmaps
  -> <texture>_ps.png : same data, lossless (for hand edits / --pack)
  (DDS files are temporary; --keep-dds keeps them)

Runs the models in-process on the GPU (no ComfyUI server): PBRify SPAN models
in fp16 with cudnn autotune, tiled at 1024 px; resize/pack on the GPU; image
decode and PNG/DDS writing overlap on CPU threads. Per texture:
  diffuse [--PBRify 4x upscaler if small] --> work image
  work --PBRify NormalV3 (DirectX, flipped to OpenGL) / RoughnessV2  [default]
  --marigold: Marigold IID appearance v1.1 --> metallic (alpha, DXT5)
  --marigold --normal-source marigold|blend: Marigold normals v1.1

Checked on RoSA textures: PBRify normals after the green flip match OpenGL
(+0.7 correlation with height/luminance slopes); Marigold normals/metallic
are unreliable on UV atlases, hence opt-in. The mod's own _ps maps are not
used as a reference.

Input may be loose images, .txd files (PC/D3D9), or a folder mixing both.
For a TXD "dynamic_2.txd" the output is:
  <out>\\dynamic_2_ps.txd           ready for modloader (next to dynamic_2.txd)
  <out>\\dynamic_2\\<tex>_ps.png       editable per-texture shadermaps
Repack after hand-editing PNGs (no AI, recompresses changed PNGs):
  pbr_batch.py --pack <out>\\dynamic_2 <out>\\dynamic_2_ps.txd

Run with ComfyUI's embedded Python:
  python_embeded\\python.exe -I pbr_batch.py <input> <output_dir> [options]
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # rwtxd.py / engine.py (python -I drops the script dir)
TEXCONV = HERE / "tools" / "texconv.exe"
EXTS = {".png", ".tga", ".dds", ".bmp", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
UPSCALER = "4x-PBRify-UpscalerV4.safetensors"
M_NORMAL = "1x-PBRify_NormalV3.pth"
M_ROUGH = "1x-PBRify_RoughnessV2.pth"
M_HEIGHT = "1x-PBRify_Height.pth"
RW_NAME_MAX = 31  # RenderWare texture name limit
# the map's name ending: _ps for Proper Shaders, _rs for Red Skies (--redskies), which reads <texture>_rs.png beside
# its texture pack's <w>x<h>_<key>_<format>.png
SUFFIX = "_ps"
# outputs and companions that are never a diffuse input
NOT_DIFFUSE = ("_ps", "_rs", "_hs", "_src")
PNG_LEVEL = 3     # zlib level for written PNGs (speed vs size)


# ----------------------------------------------------------------- DDS / TXD
def texconv(png: Path, out_dir: Path, fmt: str) -> None:
    # --ignore-srgb: _ps data is linear; editors often tag PNGs as sRGB
    cmd = [str(TEXCONV), "-nologo", "-y", "--ignore-srgb", "-f", fmt, "-m", "0", "-ft", "dds",
           "-o", str(out_dir), str(png)]
    r = subprocess.run(cmd, capture_output=True, text=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if r.returncode != 0:
        raise RuntimeError(f"texconv failed: {r.stdout.strip()} {r.stderr.strip()}")


def bc7(png: Path, out_dir: Path, zero_alpha: bool = False) -> Path | None:
    """<png stem>.dds in out_dir: BC7, full mipmaps (Red Skies loads it in place of the PNG, 1/4 the memory).
    zero_alpha: a Red Skies material map without metal, whose alpha must read 0 (the game zeroes an opaque
    PNG's alpha itself, but a DDS is taken as it is). None when the size is not whole 4x4 blocks."""
    im = Image.open(png)
    w, h = im.size
    if (w | h) & 3:
        return None
    if zero_alpha and "A" not in im.getbands():
        with tempfile.TemporaryDirectory(prefix="pbr_bc7_") as tmp:
            src = Path(tmp) / png.name
            rgba = im.convert("RGBA")
            rgba.putalpha(0)
            rgba.save(src, compress_level=1)
            texconv(src, out_dir, "BC7_UNORM")
    else:
        texconv(png, out_dir, "BC7_UNORM")
    dds = out_dir / f"{png.stem}.dds"
    now = time.time()  # not older than its PNG (compress_folder skips an up-to-date one)
    os.utime(dds, (now, now))
    return dds


def compress_folder(folder: Path, workers: int, force: bool = False, only: str = "all",
                    out: Path | None = None) -> tuple[int, int, int]:
    """BC7 a <name>.dds (beside it, or in out under the same subfolders) for every PNG under folder that the game would load (Red Skies texture pack):
    not _ps/_hs/_src, not in _maps; skips PNGs whose DDS is newer. only: "textures" (replacement textures,
    no _rs maps), "maps" (_rs maps alone) or "all". Returns (made, up to date, failed)."""
    pngs = [f for f in sorted(folder.rglob("*.png"))
            if "_maps" not in f.parts and not f.stem.lower().endswith(("_ps", "_hs", "_src"))
            and (only == "all" or f.stem.lower().endswith("_rs") == (only == "maps"))]
    todo, fresh = [], 0
    def dest(f: Path) -> Path:
        return f.parent if out is None else out / f.parent.relative_to(folder)

    for f in pngs:
        d = dest(f) / f"{f.stem}.dds"
        if not force and d.exists() and d.stat().st_mtime >= f.stat().st_mtime:
            fresh += 1
        else:
            todo.append(f)
    print(f"{len(pngs)} PNGs ({only}) in {folder}: {len(todo)} to compress, {fresh} up to date", flush=True)
    made = failed = 0

    def one(f: Path):
        dest(f).mkdir(parents=True, exist_ok=True)
        return bc7(f, dest(f), zero_alpha=f.stem.lower().endswith("_rs"))

    with ThreadPoolExecutor(workers) as pool:
        for f, fut in zip(todo, [pool.submit(one, f) for f in todo]):
            try:
                if fut.result() is None:
                    print(f"  keep {f.relative_to(folder)} (size not whole 4x4 blocks; the PNG stays in use)")
                else:
                    made += 1
            except Exception as e:
                failed += 1
                print(f"  FAIL {f.relative_to(folder)}: {e}", flush=True)
            if (made + failed) and (made + failed) % 100 == 0:
                print(f"[{made + failed}/{len(todo)}]", flush=True)
    return made, fresh, failed


def ps_format(png: Path) -> str:
    """DXT5 when the PNG carries a non-trivial alpha (metallic), else DXT1."""
    im = Image.open(png)
    if "A" in im.getbands() and im.getchannel("A").getextrema() != (255, 255):
        return "BC3_UNORM"
    return "BC1_UNORM"


def pack_dir(folder: Path, txd_path: Path, order: list[str] | None = None,
             dds_dir: Path | None = None, no_metal: bool = False) -> int:
    """Build <txd_path> from every <name>_ps.png (or .dds) in folder, plus
    <name>_HS height maps (Proper Shaders parallax), each after its _ps.
    Compressed data is taken from an up-to-date DDS (in dds_dir or folder) when
    one exists; otherwise the PNG is compressed into a temporary folder, so no
    DDS files are left behind. no_metal: drop alpha (metallic) from every PNG
    and write DXT1; existing DDS files are not reused."""
    import rwtxd
    stems = {p.stem for p in folder.glob("*_ps.png")} | {p.stem for p in folder.glob("*_ps.dds")}
    names = ([n for n in order if n in stems] + sorted(stems - set(order))) if order else sorted(stems)
    hs = {p.stem for p in folder.glob("*_HS.png")} | {p.stem for p in folder.glob("*_HS.dds")}
    names = [m for n in names for m in (n, n[:-3] + "_HS") if m == n or m in hs]
    names += sorted(hs - set(names))
    texs = []
    with tempfile.TemporaryDirectory(prefix="pbr_pack_") as tmp:
        for stem in names:
            if len(stem) > rwtxd.NAME_MAX:
                print(f"  WARN skip '{stem}': name over {rwtxd.NAME_MAX} chars")
                continue
            png = folder / f"{stem}.png"
            dds = None
            for d in filter(None, (dds_dir, folder)):
                c = d / f"{stem}.dds"
                if no_metal and png.exists() and "A" in Image.open(png).getbands():
                    break  # PNG has metal: recompress it without alpha
                if c.exists() and (not png.exists() or c.stat().st_mtime >= png.stat().st_mtime):
                    dds = c
                    break
            if dds is None:
                if not TEXCONV.exists():
                    raise RuntimeError(f"texconv missing ({TEXCONV})")
                if no_metal:
                    src = Path(tmp) / "rgb" / png.name  # RGB copy: BC1 alpha would punch holes
                    src.parent.mkdir(exist_ok=True)
                    Image.open(png).convert("RGB").save(src)
                    texconv(src, Path(tmp), "BC1_UNORM")
                else:
                    texconv(png, Path(tmp), ps_format(png))
                dds = Path(tmp) / f"{stem}.dds"
            texs.append(rwtxd.read_dds(dds, stem))
    if not texs:
        return 0
    txd_path.parent.mkdir(parents=True, exist_ok=True)
    rwtxd.write_txd(txd_path, texs)
    return len(texs)


# --------------------------------------------------------------------- jobs
class Job:
    def __init__(self, label: str, stem: str, out_dir: Path, loader, txd: int | None = None,
                 txd_name: str = ""):
        self.label, self.stem, self.out_dir, self.loader = label, stem, out_dir, loader
        self.txd = txd                     # index into txds, None for loose images
        self.txd_name = txd_name           # TXD stem, for material overrides/report
        self.cutout = False                # texture has transparent pixels (set by load_rgb)
        self.dds_dir: Path | None = None   # where to compress the DDS (None = don't)

    @property
    def ps_png(self) -> Path:
        return self.out_dir / f"{self.stem}{SUFFIX}.png"


def collect(inp: Path, out: Path, skip: bool = True):
    import re
    import rwtxd
    from materials import SKIP_TXD, SKIP_TEX
    jobs: list[Job] = []
    txds: list[tuple[Path, Path, list[str]]] = []
    root = inp.parent if inp.is_file() else inp
    cands = [inp] if inp.is_file() else sorted(f for f in inp.rglob("*") if f.is_file())
    for f in cands:
        if f.stem.lower().endswith(NOT_DIFFUSE) or out in f.parents or "_maps" in f.parts:
            continue
        rel = f.relative_to(root)
        if f.suffix.lower() == ".txd":
            if skip and re.match(SKIP_TXD, f.stem, re.I):
                print(f"{rel}: skipped (HUD/map/UI)")
                continue
            try:
                texs = [t for t in rwtxd.read_txd(f) if not t.name.lower().endswith("_ps")
                        and not (skip and re.search(SKIP_TEX, t.name, re.I))]
            except Exception as e:
                print(f"  FAIL reading {rel}: {e}")
                continue
            tdir = out / rel.parent / f.stem
            for t in texs:
                jobs.append(Job(f"{f.stem}/{t.name}", t.name, tdir, t.image, len(txds), f.stem))
            txds.append((tdir, out / rel.parent / f"{f.stem}_ps.txd", [t.name + "_ps" for t in texs]))
            print(f"{rel}: {len(texs)} textures")
        elif f.suffix.lower() in EXTS:
            jobs.append(Job(str(rel), f.stem, out / rel.parent, lambda f=f: Image.open(f)))
    return jobs, txds


def load_rgb(job: Job, a) -> np.ndarray:
    im = job.loader()
    im.load()
    if a.save_source:
        job.out_dir.mkdir(parents=True, exist_ok=True)
        im.save(job.out_dir / f"{job.stem}_src.png", compress_level=1)
    job.cutout = False
    if im.mode == "RGBA":  # alpha cut-out / blended: no parallax
        alpha = np.asarray(im.getchannel("A"))
        job.cutout = float((alpha < 250).mean()) > 0.02
    return np.array(im.convert("RGB"))  # writable copy for torch.from_numpy


# ------------------------------------------------------------------- GPU
def fc_integrate(gx, gy):
    """Height from a gradient field (Frankot-Chellappa); gx/gy are dh/dcol, dh/drow."""
    import torch
    h, w = gx.shape
    fx = torch.fft.fftfreq(w, device=gx.device).view(1, w)
    fy = torch.fft.fftfreq(h, device=gx.device).view(h, 1)
    den = (2j * np.pi) * (fx ** 2 + fy ** 2)
    den[0, 0] = 1
    z = (fx * torch.fft.fft2(gx) + fy * torch.fft.fft2(gy)) / den
    z[0, 0] = 0
    return torch.fft.ifft2(z).real


def gpu_process(eng, rgb: np.ndarray, a, job: Job, ctx: dict) -> dict:
    import torch
    from engine import resize, lowpass, softmax_over
    import materials
    import surface_maps
    h, w = rgb.shape[:2]
    x = torch.from_numpy(rgb).to(eng.dev, non_blocking=True).permute(2, 0, 1)[None].float().div_(255)

    # material class -> base roughness / metallic
    mat_info = None
    if a.classify or ctx["overrides"].rows:
        clf = ctx.get("clf")
        probs = None
        if a.classify and clf is not None:
            lg = clf.logits(x)
            probs = lambda pool: softmax_over(lg, pool)
        if a.classify:
            mat_info = materials.resolve(job.txd_name, job.stem, probs, ctx["overrides"])
        else:
            o = ctx["overrides"].find(job.txd_name, job.stem)
            if o:
                mat_info = materials.resolve(job.txd_name, job.stem, None, ctx["overrides"])

    upscale = a.upscale and max(w, h) < a.upscale_below
    if upscale:
        x = eng.run(UPSCALER, x)
    ww, wh = x.shape[-1], x.shape[-2]
    if max(ww, wh) > a.max_size:
        s = a.max_size / max(ww, wh)
        x = resize(x, (max(8, round(ww * s / 8) * 8), max(8, round(wh * s / 8) * 8)))
    work = (x.shape[-1], x.shape[-2])

    # shadermap size
    if a.half:
        size = (max(4, w // 2), max(4, h // 2))
    elif a.ps_size == "source":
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

    res = {"work": work, "size": size, "src": (w, h)}
    keep = {}

    # normals -> OpenGL (Y+)
    pn = eng.run(M_NORMAL, x) * 2 - 1
    pn[:, 1] = -pn[:, 1]  # PBRify emits DirectX
    normals = {"pbrify": pn}
    want_iid = a.marigold and (a.metallic != "never" or a.rough_source != "pbrify" or a.keep_maps)
    want_mn = a.marigold and (a.normal_source != "pbrify" or a.keep_maps)
    if want_mn:
        normals["marigold"] = eng.marigold("normals", x, a.steps, a.ensemble, a.resolution)

    def norm(t):
        t = t.clone()
        t[:, 2].clamp_(min=1e-4)
        return t / t.norm(dim=1, keepdim=True)

    if a.normal_source == "blend" and "marigold" in normals:
        n = norm(normals["pbrify"]) + norm(normals["marigold"])
    else:
        n = normals.get(a.normal_source, normals["pbrify"])
    n = resize(n, size)
    strength = a.normal_strength * (mat_info.normal if mat_info is not None else 1.0)
    n = norm(n)
    cls = mat_info.cls if mat_info is not None else "generic"
    scls = cls
    if mat_info is not None and cls in materials.PRINT and mat_info.normal > 0:
        scls = "facade"  # shop front with a big sign (or an override): keeps reduced relief
    n_target, h_depth, r_var, r_lum = materials.strengths(scls)
    terrain = mat_info is not None and materials.is_terrain(scls, job.stem)
    xs = resize(x, size).float().clamp(0, 1)
    masks = None
    if mat_info is not None and a.segment and scls in ("window", "facade") and ctx.get("seg") is not None:
        masks = ctx["seg"].mask(rgb, xs, size)
    slope = n[:, 0:2] / n[:, 2:3].clamp(min=0.1)
    rms = float(slope.pow(2).sum(1).mean().sqrt())
    if a.raw_normals or mat_info is None:
        gain = strength
    else:  # bring every texture to its material's strength; capped so flat ones don't turn into noise
        floor = 0.7 if n_target >= 0.2 else 0.0  # smooth materials may lose PBRify's bumps entirely
        gain = strength * (min(3.0, max(floor, n_target / max(rms, 1e-3))) if n_target > 0 else 0.0)
        if terrain:  # every ground texture fitted to one shared slope, so neighbours match at the seams
            shared = 0.5 * n_target + 0.5 * surface_maps.TERRAIN_SLOPE
            gain = strength * min(4.0, max(0.3, shared / max(rms, 1e-3)))
    if masks is not None:
        slope = slope * (1 - surface_maps.PANE_FLATTEN * masks)  # glass panes are flat
    if gain != 1.0 or masks is not None:  # 0 = flat (signs/paper/screens: no embossed letters)
        slope = slope * gain
        slope = slope / (1 + (slope.pow(2).sum(1, keepdim=True) / 9)).sqrt()  # soft limit ~72 degrees
        n = norm(torch.cat([slope, torch.ones_like(slope[:, :1])], 1))
    if a.flip_x:
        n[:, 0] = -n[:, 0]
    if a.dx:
        n[:, 1] = -n[:, 1]

    # height: integrate PBRify's normals (Frankot-Chellappa, FFT: textures tile) so
    # the relief matches the normal map; PBRify's height model mostly follows
    # brightness (dark stones low, light mortar high). Large-scale drift removed.
    gx, gy = -pn[0, 0].float() / pn[0, 2].float().clamp(min=0.1), pn[0, 1].float() / pn[0, 2].float().clamp(min=0.1)
    if masks is not None:
        keep_relief = resize(1 - surface_maps.PANE_FLATTEN * masks, (gx.shape[-1], gx.shape[-2]))[0, 0]
        gx, gy = gx * keep_relief, gy * keep_relief
    hgt = fc_integrate(gx, gy)[None, None]  # pn is OpenGL (Y+)
    big = scls in ("stone", "dirt", "brick", "roof", "paving", "rust")  # keep boulders, slabs, courses
    hgt = hgt - lowpass(hgt, max(4, hgt.shape[-1] // (6 if big else 16)))
    hgt = resize(hgt, size).float()

    # roughness (model emits grey RGB; luminance like PIL "L")
    lum = torch.tensor([0.299, 0.587, 0.114], device=eng.dev).view(1, 3, 1, 1)
    pr = eng.run(M_ROUGH, x)
    rough = (pr * lum).sum(1, keepdim=True)
    mat = None
    if want_iid:
        albedo, mat = eng.marigold("iid", x, a.steps, a.ensemble, a.resolution)
        if a.rough_source == "marigold":
            rough = mat[:, 0:1]
        elif a.rough_source == "blend":
            rough = 0.5 * rough + 0.5 * mat[:, 0:1]
    rough = resize(rough, size)
    nonmetal = None
    if mat_info is not None:
        base = mat_info.rough
        if cls == "window" and masks is None:
            base = max(base, 0.45)  # no glass found in it
        dms_rough = None
        if a.segment and ctx.get("dms") is not None and scls in ("facade", "window", "generic", "sign"):
            dms_rough = ctx["dms"].maps(xs, size)[1]
        elif a.segment and ctx.get("dms") is not None and scls in ("metal_painted", "metal_bare", "wheel_rim"):
            share, nm = ctx["dms"].nonmetal(xs, size)
            if share >= 0.30:  # DMS understands this one (wheels, machinery); not plain sheets
                nonmetal = nm
                dms_rough = torch.where(nm > 0.5, ctx["dms"].maps(xs, size)[1], torch.full_like(nm, float("nan")))
        rough = surface_maps.roughness(xs, scls, base, r_var * a.rough_detail, r_lum, rough.float(), hgt, masks,
                                       terrain=terrain, dms_rough=dms_rough)
    rough = (rough * a.rough_scale + a.rough_bias).clamp(0, 1)

    metal = None
    if mat_info is not None and mat_info.metal > 0 and a.metallic != "never":
        metal = surface_maps.metallic(xs, cls, float(mat_info.metal), nonmetal)
        if float(metal.mean()) < 0.02:
            metal = None
    elif mat is not None and a.metallic != "never":
        m = resize(mat[:, 1:2], size).clamp(0, 1)
        m = torch.where(m >= a.metal_threshold, (m * a.metal_scale).clamp(0, 1), torch.zeros_like(m))
        if a.metallic == "always" or float((m > 0).float().mean()) >= a.metal_min_coverage:
            metal = m

    chans = [n[:, 0:1] * 0.5 + 0.5, n[:, 1:2] * 0.5 + 0.5, rough]
    if metal is not None:
        chans.append(metal)
    ps = torch.cat(chans, 1)[0].permute(1, 2, 0).mul(255).add_(0.5).clamp_(0, 255).to(torch.uint8)
    res["ps"] = ps.cpu().numpy()
    res["metal"] = metal is not None
    res["material"] = mat_info
    res["rough_mean"] = float(rough.mean())
    res["glass"] = float(masks.mean()) if masks is not None else 0.0
    res["normal"], res["rms"] = gain, rms * gain

    # _HS height map for Proper Shaders parallax occlusion (white = top; the
    # shader reads green, so grey -> DXT1 keeps 6 bits)
    res["hs"] = None
    res["depth"] = 0.0
    depth = h_depth * (1.0 if terrain else min(1.0, max(0.4, rms / 0.10)))  # nearly flat textures get less depth
    if mat_info is not None:
        depth = depth * min(1.0, mat_info.normal) if mat_info.height is None else mat_info.height
    depth = min(1.0, depth * a.height_strength)
    safe = depth > 0.01 and not job.cutout and materials.relief_safe(job.txd_name, job.stem)
    if safe and (a.height == "all"
                 or a.height == "auto" and cls in materials.RELIEF):
        q = torch.quantile(hgt.flatten()[::max(1, hgt.numel() // 262144)], torch.tensor([0.01, 0.99], device=eng.dev))
        hgt = ((hgt - q[0]) / (q[1] - q[0]).clamp(min=1e-3)).clamp(0, 1)
        if masks is not None:  # glass sits recessed behind its frame
            pane = masks.clamp(0, 1)
            hgt = hgt * (1 - pane) + 0.05 * pane
        hgt = 1 - depth * (1 - hgt)  # white (top) stays on the surface, the carve depth varies per material
        res["depth"] = depth
        res["hs"] = hgt[0, 0].mul(255).add_(0.5).clamp_(0, 255).to(torch.uint8).cpu().numpy()

    if a.keep_maps:
        u8 = lambda t: t[0].permute(1, 2, 0).mul(255).add(0.5).clamp(0, 255).to(torch.uint8).cpu().numpy()
        keep["work"] = u8(x)
        keep["normal_pbrify_gl"] = u8(norm(pn) * 0.5 + 0.5)
        keep["roughness_pbrify"] = u8((pr * lum).sum(1, keepdim=True))[..., 0]
        keep["height"] = u8((eng.run(M_HEIGHT, x) * lum).sum(1, keepdim=True))[..., 0]
        if "marigold" in normals:
            keep["normal_marigold_gl"] = u8(norm(normals["marigold"]) * 0.5 + 0.5)
        if mat is not None:
            ratio = ((lowpass(albedo, 24) + 1e-3) / (lowpass(x, 24) + 1e-3)).clamp(0.25, 4.0) ** 0.8
            keep["albedo_delit"] = u8((x * ratio).clamp(0, 1))
            keep["roughness_marigold"] = u8(mat[:, 0:1])[..., 0]
            keep["metallic_marigold"] = u8(mat[:, 1:2])[..., 0]
    res["keep"] = keep
    return res


# ------------------------------------------------------------------ writing
def write_outputs(job: Job, res: dict, a) -> str:
    d = job.out_dir
    d.mkdir(parents=True, exist_ok=True)
    ps_name = f"{job.stem}{SUFFIX}"
    mode = "RGBA" if res["metal"] else "RGB"
    Image.fromarray(res["ps"], mode).save(d / f"{ps_name}.png", compress_level=PNG_LEVEL)
    bc = ""
    if getattr(a, "bc7", False):  # Red Skies: a BC7 copy beside the PNG, which the game prefers
        bc = " +BC7" if bc7(d / f"{ps_name}.png", d, zero_alpha=not res["metal"]) else " (no BC7: size)"
    if job.dds_dir is not None:  # compressed here (in parallel) so packing is instant
        job.dds_dir.mkdir(parents=True, exist_ok=True)
        texconv(d / f"{ps_name}.png", job.dds_dir, "BC3_UNORM" if res["metal"] else "BC1_UNORM")
        now = time.time()  # DDS must not look older than its PNG (pack_dir)
        os.utime(job.dds_dir / f"{ps_name}.dds", (now, now))
    hs_png = d / f"{job.stem}_HS.png"
    if res["hs"] is not None:
        Image.fromarray(res["hs"], "L").save(hs_png, compress_level=PNG_LEVEL)
        if job.dds_dir is not None:
            texconv(hs_png, job.dds_dir, "BC1_UNORM")
            now = time.time()
            os.utime(job.dds_dir / f"{job.stem}_HS.dds", (now, now))
    elif hs_png.exists():
        hs_png.unlink()  # stale height map from an earlier --height run
    if res["keep"]:
        md = d / "_maps"
        md.mkdir(exist_ok=True)
        for k, v in res["keep"].items():
            Image.fromarray(v).save(md / f"{job.stem}_{k}.png", compress_level=PNG_LEVEL)
    (w, h), (sw, sh) = res["src"], res["size"]
    kind = "DXT5 +metal" if res["metal"] else "DXT1"
    m = res["material"]
    tag = f"  [{m.cls} via {m.source}{f' {m.conf:.2f}' if 'clip' in m.source else ''}]" if m else ""
    glass = f" glass {res['glass']:.0%}" if res["glass"] > 0 else ""
    flat = " flat-normal" if res["normal"] == 0 else ""
    hs = f" +HS {res['depth']:.2f}" if res["hs"] is not None else ""
    return f"{w}x{h} -> {ps_name} {sw}x{sh} {kind}{bc}{hs} rough {res['rough_mean']:.2f} normal x{res['normal']:.2f}{glass}{flat}{tag}"


def write_report(path: Path, rows: list) -> None:
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        # class/rough/metal are the override columns; leave rough/metal empty to use class defaults
        wr.writerow(["txd", "texture", "class", "rough", "metal", "normal", "height", "source", "confidence",
                     "applied_rough_mean", "applied_metal", "applied_normal_gain", "applied_normal_rms", "applied_height"])
        for job, res in rows:
            m = res["material"]
            wr.writerow([job.txd_name, job.stem, m.cls if m else "", "", "", "", "", m.source if m else "off",
                         f"{m.conf:.2f}" if m else "", f"{res['rough_mean']:.3f}", int(res["metal"]),
                         f"{res['normal']:.2f}", f"{res['rms']:.2f}", f"{res['depth']:.2f}"])


# --------------------------------------------------------------------- main
def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input")
    p.add_argument("output", nargs="?", help="with --compress: where the .dds go (default: beside each PNG)")
    p.add_argument("--bc7", action="store_true",
                   help="Red Skies: also write each map as <texture>_rs.dds (BC7, mipmaps), which the game loads "
                        "in place of the PNG at 1/4 the memory; the PNG stays for editing")
    p.add_argument("--compress", action="store_true",
                   help="Red Skies, no AI: BC7 every PNG of the folder given as input (a texture pack such as "
                        "textures\\replacement, maps and replacements alike) into a .dds beside it; "
                        "up-to-date ones are skipped (--force redoes them)")
    p.add_argument("--compress-only", choices=["all", "textures", "maps"], default="all",
                   help="with --compress: textures = replacement PNGs only (not the _rs maps), "
                        "maps = _rs maps only")
    p.add_argument("--redskies", action="store_true",
                   help="Red Skies: loose PNGs from its texture pack (textures\\replacement) or its dumps in, "
                        "<texture>_rs.png maps out (R/G normal, OpenGL; B roughness; A metallic). No TXD, no _HS, "
                        "materials by CLIP alone (the names are hashes)")
    g = p.add_argument_group("size")
    g.add_argument("--ps-size", default="source",
                   help="shadermap size: source (match diffuse, default) | work | <long edge px>")
    g.add_argument("--ps-max", type=int, default=0,
                   help="cap the _ps long edge in px; 0 = no cap (default: same size as the diffuse)")
    g.add_argument("--half", action="store_true", help="_ps at half the diffuse size (1/4 memory)")
    g.add_argument("--upscale-below", type=int, default=1024,
                   help="run the PBRify 4x upscaler first when the source long edge is below this")
    g.add_argument("--no-upscale", dest="upscale", action="store_false")
    g.add_argument("--max-size", type=int, default=2048, help="clamp the working resolution")
    g = p.add_argument_group("materials")
    g.add_argument("--no-classify", dest="classify", action="store_false",
                   help="don't detect material classes (raw PBRify roughness)")
    g.add_argument("--materials", type=Path,
                   help="override CSV (txd,texture,class[,rough,metal]; globs ok). "
                        "materials_report.csv from a previous run can be edited and passed here")
    g.add_argument("--no-skip", dest="skip_ui", action="store_false",
                   help="also process HUD/radar/font TXDs and *icon textures (skipped by default)")
    g.add_argument("--no-segment", dest="segment", action="store_false",
                   help="no per-pixel glass masks on windows/facades")
    g.add_argument("--rough-detail", type=float, default=1.0,
                   help="how much PBRify per-pixel roughness variation to keep around the class base")
    g = p.add_argument_group("maps")
    g.add_argument("--marigold", action="store_true",
                   help="enable Marigold (metallic -> alpha/DXT5, optional roughness/normal blend). "
                        "Off by default: unreliable on UV-atlas textures")
    g.add_argument("--normal-source", choices=["pbrify", "marigold", "blend"], default="pbrify",
                   help="marigold/blend need --marigold")
    g.add_argument("--height", nargs="?", const="all", default="all", choices=["off", "auto", "all"],
                   help="<tex>_HS height maps for Proper Shaders parallax occlusion (default all = every texture "
                        "except sign/paper/screen/glass, flat-normal ones, vehicles, peds, weapons, LODs, atlases and alpha cut-outs; auto = relief materials only: brick, "
                        "stone, paving, roof, tiles, wood, dirt, concrete, asphalt, rust; off = none)")
    g.add_argument("--no-height", dest="height", action="store_const", const="off",
                   help="no _HS height maps (same as --height off)")
    g.add_argument("--normal-strength", type=float, default=1.0,
                   help="global multiplier on the per-material normal strength (strengths.csv); 0 = flat")
    g.add_argument("--height-strength", type=float, default=1.0,
                   help="global multiplier on the per-material height depth (strengths.csv)")
    g.add_argument("--raw-normals", action="store_true", help="PBRify's own normal strength, no per-material target")
    g.add_argument("--dx", action="store_true", help="DirectX (Y-) normals instead of OpenGL")
    g.add_argument("--flip-x", action="store_true", help="invert normal X (R)")
    g.add_argument("--rough-source", choices=["pbrify", "marigold", "blend"], default="pbrify")
    g.add_argument("--rough-scale", type=float, default=1.0)
    g.add_argument("--rough-bias", type=float, default=0.0)
    g.add_argument("--no-metal", action="store_true",
                   help="no metallic at all: RGB only, every _ps is DXT1 (also with --pack: alpha is dropped)")
    g.add_argument("--metallic", choices=["auto", "always", "never"], default="auto",
                   help="auto = metal from class/Marigold, alpha/DXT5 only when present; never = same as --no-metal")
    g.add_argument("--metal-threshold", type=float, default=0.6)
    g.add_argument("--metal-min-coverage", type=float, default=0.02)
    g.add_argument("--metal-scale", type=float, default=1.0)
    g = p.add_argument_group("output")
    g.add_argument("--no-txd", "--no-dds", dest="dds", action="store_false",
                   help="write only _ps.png, don't build _ps.txd files")
    g.add_argument("--keep-dds", action="store_true",
                   help="also keep <tex>_ps.dds next to the PNGs (normally temporary)")
    g.add_argument("--keep-maps", action="store_true",
                   help="also write separate maps (normals, roughness, height, marigold extras) to _maps")
    g.add_argument("--save-source", action="store_true", help="also save the decoded diffuse as <tex>_src.png")
    g.add_argument("--force", action="store_true", help="redo textures that already have outputs")
    g.add_argument("--pack", action="store_true",
                   help="no AI: pack <input> folder of *_ps.png/.dds (e.g. hand-edited) into <output>.txd")
    g = p.add_argument_group("performance")
    g.add_argument("--tile", type=int, default=1024, help="GPU tile size (lower if VRAM is short)")
    g.add_argument("--workers", type=int, default=max(2, min(8, (os.cpu_count() or 4) // 2)),
                   help="CPU threads for decoding / PNG / DDS writing")
    g = p.add_argument_group("marigold quality")
    g.add_argument("--steps", type=int, default=4)
    g.add_argument("--ensemble", type=int, default=3)
    g.add_argument("--resolution", type=int, default=768)
    a = p.parse_args()

    if a.materials is not None and not a.materials.is_file():
        p.error(f"--materials: file not found: {a.materials} (give the path of your own override CSV, "
                "or leave --materials out; detection is automatic)")

    if a.compress or a.bc7:
        if not TEXCONV.exists():
            p.error(f"--bc7/--compress need texconv at {TEXCONV}")
        if a.bc7:
            a.redskies = True  # BC7 copies are for Red Skies' texture pack
    if a.compress:
        folder = Path(a.input).resolve()
        if not folder.is_dir():
            p.error(f"--compress: not a folder: {folder}")
        t0 = time.perf_counter()
        dst = Path(a.output).resolve() if a.output else None
        made, fresh, failed = compress_folder(folder, min(a.workers, 4), a.force, a.compress_only, dst)
        print(f"done: {made} compressed to BC7, {fresh} up to date, {failed} failed in "
              f"{time.perf_counter() - t0:.0f}s -> {dst or folder}")
        return 1 if failed else 0
    if a.output is None:
        p.error("the output folder is needed (only --compress works without one)")

    if a.ps_size not in ("source", "work") and not a.ps_size.isdigit():
        p.error("--ps-size must be source, work or a pixel count")
    if a.dds and not TEXCONV.exists():
        print(f"texconv not found at {TEXCONV}; writing PNG only")
        a.dds = False
    if a.no_metal:
        a.metallic = "never"
    a.no_metal = a.metallic == "never"
    inp, out = Path(a.input).resolve(), Path(a.output).resolve()
    if a.redskies:
        global SUFFIX
        SUFFIX = "_rs"
        a.dds = False          # PNGs: the game loads them and makes the mipmaps
        a.height = "off"       # no parallax in Red Skies
        a.dx = False           # its shader reads OpenGL's green (up)
        a.flip_x = False
        import materials
        materials.name_candidates = lambda tex: None  # hash names: a hex key can spell "face" or "cafe"

    if a.pack:
        txd = out if out.suffix.lower() == ".txd" else out.with_suffix(".txd")
        n = pack_dir(inp, txd, no_metal=a.no_metal)
        print(f"packed {n} textures -> {txd}" if n else f"no *_ps.png/.dds in {inp}")
        return 0 if n else 1

    if not inp.exists():
        print(f"input not found: {inp}")
        return 1
    jobs, txds = collect(inp, out, a.skip_ui)
    todo = [j for j in jobs if a.force or not j.ps_png.exists()]
    skipped = len(jobs) - len(todo)
    if not jobs:
        print(f"no textures or .txd files found in {inp}")
        return 1
    for j in todo:
        if j.txd is not None and len(j.stem) + 3 > RW_NAME_MAX:
            print(f"  WARN '{j.stem}_ps' is {len(j.stem) + 3} chars (RenderWare max {RW_NAME_MAX})")

    # DDS compression runs in the worker threads; the files live in a temp
    # folder that is removed after the TXDs are packed (unless --keep-dds)
    cache = Path(tempfile.mkdtemp(prefix="pbr_dds_"))
    for j in todo:
        if a.keep_dds:
            j.dds_dir = j.out_dir
        elif a.dds and j.txd is not None:
            j.dds_dir = cache / str(j.txd)

    import materials
    from engine import Engine, Classifier
    eng = Engine(tile=a.tile)
    ctx = {"overrides": materials.Overrides(a.materials)}
    if a.classify:
        try:
            ctx["clf"] = Classifier(eng.dev, materials.CLIP_CLASSES)
            if a.segment:
                import glass_panes
                import surface_maps
                if glass_panes.available() and (surface_maps.SEG_DIR / "model.safetensors").exists():
                    import materials_dms
                    ctx["dms"] = materials_dms.DMS(eng.dev) if materials_dms.available() else None
                    finder = glass_panes.Sam3Panes if glass_panes.sam3_available() else glass_panes.PaneFinder
                    ctx["seg"] = finder(eng.dev, surface_maps.Segmenter(eng.dev), ctx["dms"])
                    print(f"glass panes: {'SAM 3' if finder is glass_panes.Sam3Panes else 'Grounding DINO + SAM 2.1'}")
                else:
                    print("glass models missing, skipping per-pixel glass")
        except (SyntaxError, NameError, AttributeError, TypeError):
            raise  # a bug in pbrtools itself, not a missing model: stop instead of silently degrading
        except Exception as e:
            print(f"  WARN CLIP unavailable ({e}); classifying by texture name only")
    report: list = []
    print(f"{len(jobs)} textures ({len(txds)} TXDs, {skipped} already done)  marigold={a.marigold}  "
          f"ps-max={a.ps_max}  dds={a.dds}  workers={a.workers}", flush=True)

    failed = 0
    t0 = time.perf_counter()
    with ThreadPoolExecutor(a.workers) as pool:
        prefetch = max(2, a.workers)
        loads: deque = deque()
        writes: deque = deque()
        it = iter(todo)

        def refill():
            while len(loads) < prefetch:
                j = next(it, None)
                if j is None:
                    return
                loads.append((j, pool.submit(load_rgb, j, a)))

        def drain(limit):
            nonlocal failed
            while len(writes) > limit:
                j, fut = writes.popleft()
                try:
                    print(f"  ok   {j.label}  {fut.result()}", flush=True)
                except Exception as e:
                    failed += 1
                    print(f"  FAIL {j.label}: {e}", flush=True)

        refill()
        i = 0
        while loads:
            j, fut = loads.popleft()
            refill()
            i += 1
            try:
                rgb = fut.result()
                res = gpu_process(eng, rgb, a, j, ctx)
                report.append((j, {k: res[k] for k in ("material", "rough_mean", "metal", "normal", "rms", "depth")}))
                writes.append((j, pool.submit(write_outputs, j, res, a)))
            except Exception as e:
                failed += 1
                print(f"  FAIL {j.label}: {e}", flush=True)
            drain(2 * a.workers)
            if i % 25 == 0:
                el = time.perf_counter() - t0
                print(f"[{i}/{len(todo)}] {el:.0f}s, {el / i:.2f}s/texture", flush=True)
        drain(0)

    el = time.perf_counter() - t0
    if report:
        write_report(out / "materials_report.csv", report)
        from collections import Counter
        cnt = Counter(r["material"].cls for _, r in report if r["material"])
        if cnt:
            print("materials: " + ", ".join(f"{k} {v}" for k, v in cnt.most_common()))
        print(f"report: {out / 'materials_report.csv'}")
    if a.dds:
        for idx, (tdir, txd, order) in enumerate(txds):
            try:
                n = pack_dir(tdir, txd, order, dds_dir=cache / str(idx), no_metal=a.no_metal)
                if n:
                    print(f"TXD  {txd.relative_to(out)}: {n} textures")
            except Exception as e:
                failed += 1
                print(f"  FAIL packing {txd.name}: {e}")
    shutil.rmtree(cache, ignore_errors=True)
    per = f", {el / len(todo):.2f}s/texture" if todo else ""
    print(f"done: {len(todo) - failed} ok, {failed} failed, {skipped} skipped in {el:.0f}s{per} -> {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

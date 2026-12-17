"""
Material classes for pbr_batch.

Each class sets the texture's base roughness (and metallic); PBRify keeps the
per-pixel detail around that base. Values are approximate physically based
references (dielectric/metal roughness as commonly used in PBR material
libraries), NOT taken from any mod's maps. Tune them here.

Detection order per texture:
  1. user override file (--materials), glob on "txd/texture" or "texture"
  2. texture-name rules: a single class -> used directly; several classes ->
     CLIP picks among them
  3. CLIP zero-shot over all classes (if confidence is too low -> "generic")
"""
from __future__ import annotations

import csv
import fnmatch
import re
from dataclasses import dataclass
from pathlib import Path

import usage

# class: base roughness, metallic, CLIP prompts ("a close-up texture of ..." is prepended)
# optional: normal = normal-map strength (0 = flat), detail = PBRify roughness
# variation multiplier. Printed/flat surfaces (signs, paper, screens) get 0 so
# letters, logos and pictures are not embossed into the normal map.
CLASSES: dict[str, dict] = {
    "brick":          dict(rough=0.85, metal=0.0, prompts=["a brick wall", "red bricks", "old brickwork"]),
    "concrete":       dict(rough=0.90, metal=0.0, prompts=["a bare concrete wall", "cement", "a concrete floor"]),
    "plaster":        dict(rough=0.85, metal=0.0, prompts=["a painted plaster wall", "a stucco facade", "a rendered wall"]),
    "stone":          dict(rough=0.85, metal=0.0, prompts=["rough stone", "a rock cliff", "cobblestones", "a stone wall"]),
    "asphalt":        dict(rough=0.90, metal=0.0, prompts=["an asphalt road", "tarmac with road markings", "a street surface"]),
    "paving":         dict(rough=0.80, metal=0.0, prompts=["paving slabs", "a concrete sidewalk", "pavement tiles"]),
    "dirt":           dict(rough=0.95, metal=0.0, prompts=["dirt ground", "sand", "mud", "gravel", "desert ground"]),
    "grass":          dict(rough=0.80, metal=0.0, prompts=["grass", "a lawn", "green foliage", "tree leaves", "bushes"]),
    "wood":           dict(rough=0.75, metal=0.0, prompts=["wooden planks", "weathered wood", "wooden boards"]),
    "wood_varnished": dict(rough=0.40, metal=0.0, prompts=["a varnished wooden floor", "polished wood"]),
    "metal_bare":     dict(rough=0.30, metal=1.0, prompts=["shiny bare metal", "brushed steel", "chrome",
                                                           "an aluminium sheet", "galvanized metal"]),
    "metal_painted":  dict(rough=0.45, metal=0.0, prompts=["painted metal", "a painted steel panel", "a painted metal door",
                                                           "a metal air vent grille", "an air conditioning unit"]),
    "rust":           dict(rough=0.80, metal=0.0, prompts=["rusty metal", "corroded rusted iron"]),
    "roof":           dict(rough=0.80, metal=0.0, prompts=["roof tiles", "roof shingles", "a tar paper roof"]),
    "tile_glazed":    dict(rough=0.25, metal=0.0, prompts=["glossy ceramic tiles", "bathroom tiles", "glazed tiles"]),
    "glass":          dict(rough=0.05, metal=0.0, prompts=["a sheet of glass", "shop window glass", "a pane of tinted glass"]),
    # window = glass + frame/wall in one texture: lower base, stronger PBRify
    # variation so frames and wall stay rougher than the panes
    "window":         dict(rough=0.30, metal=0.0, detail=1.6,
                           prompts=["a window with a frame in a wall", "a glass door with a frame",
                                    "a building window with frames"]),
    "wheel_rim":      dict(rough=0.30, metal=1.0, prompts=["an alloy wheel rim", "a chrome car wheel hub",
                                                           "a steel wheel rim of a truck"]),
    "leather":        dict(rough=0.55, metal=0.0, prompts=["leather upholstery", "a leather car seat", "a leather jacket"]),
    "fabric":         dict(rough=0.90, metal=0.0, prompts=["fabric cloth", "a carpet", "a canvas awning"]),
    "plastic":        dict(rough=0.45, metal=0.0, prompts=["a plastic surface", "molded plastic",
                                                           "a car interior dashboard", "plastic car trim"]),
    "rubber":         dict(rough=0.85, metal=0.0, prompts=["black rubber", "a car tyre"]),
    "cardboard":      dict(rough=0.90, metal=0.0, prompts=["a cardboard box", "corrugated cardboard", "brown packing boxes"]),
    "character":      dict(rough=0.60, metal=0.0, min_conf=0.80,
                           prompts=["a human face", "a game character skin texture with a face and clothes",
                                    "a person's clothing texture"]),
    # min_conf = CLIP confidence needed when the texture name doesn't say so
    # (None = name only). CLIP alone mistakes atlases, crates and plain walls
    # for screens/paper/characters (full-folder scan, 22k RoSA textures).
    # flat print classes:
    "sign":           dict(rough=0.60, metal=0.0, normal=0.0, detail=0.25, min_conf=0.75,
                           prompts=["a printed sign", "a billboard advertisement", "a sign with text and logos",
                                    "a price board", "a shop sign with letters"]),
    "paper":          dict(rough=0.90, metal=0.0, normal=0.0, detail=0.25, min_conf=0.90,
                           prompts=["a paper map", "a printed paper poster with pictures", "a newspaper page with text",
                                    "a printed photograph", "a printed city map seen from above"]),
    "screen":         dict(rough=0.15, metal=0.0, normal=0.0, detail=0.25, min_conf=None,
                           prompts=["a computer monitor screen", "a radar display", "a TV screen", "an LCD display",
                                    "a glowing control panel display"]),
    "facade":         dict(rough=0.80, metal=0.0, prompts=["a building facade with windows", "an apartment building front",
                                                           "a shop front"]),
    "generic":        dict(rough=0.70, metal=0.0, prompts=[]),
}

# (regex on texture name, candidate classes). First match wins.
# One candidate = name decides; several = CLIP chooses among them.
NAME_RULES: list[tuple[str, list[str]]] = [
    (r"monitor|screen|display|disp\b|disp\d|radardisp|radarscan|\btv\b|_tv\d*\b|tv_|\blcd|_crt\b", ["screen"]),
    (r"cardb|carton|(^|_)box(es)?(\d|_|$)|boxes|texturepage", ["cardboard", "wood", "paper"]),
    (r"(^|_)map(\d|_|$)|\bmaps?\b|chart|paper|poster|newsp|news\d|photo|picture|_pic|calend|book|"
     r"notice|flyer|leaflet", ["paper", "sign"]),
    (r"(?<!de)sign\d|_sign|(?<!de)signs?(_|$)|billb", ["sign", "metal_painted"]),
    (r"shutter|loadingbay|loading_?bay|roller_?door", ["metal_painted", "metal_bare", "rust"]),
    (r"steer", ["plastic", "leather", "rubber"]),
    (r"wheel|\brim\d|_rim\b|hubcap", ["wheel_rim", "rubber"]),
    (r"leather|seat", ["leather", "fabric", "plastic"]),
    (r"chrome|chrom\b|galv|alumin|stainless|metpat|treadplate|diamondplate", ["metal_bare", "metal_painted"]),
    (r"steel|alum|metalox|sheetmetal|corr?ug", ["metal_painted", "metal_bare", "rust"]),
    (r"(?<![ct])rust", ["rust"]),
    # generic metal names: painted first, so a low-confidence fallback isn't metallic
    (r"metal|iron|grill|grate|pipe|girder|vent(?!ur)|ladder|tank|railing|(?<!t)rails?\b|scaff|crane|container|"
     r"lamp_?post|lampost|mesh_?fenc|meshfenc|wire|chain", ["metal_painted", "metal_bare", "rust"]),
    (r"glass", ["glass", "window"]),
    (r"wndw|windo|window|_win\d|win\d|wind\d|_wind\b|nitwin|neonwin", ["window", "glass", "facade", "sign"]),
    (r"bri[c]?k|brk", ["brick"]),
    (r"varnish|parquet|floorboard", ["wood_varnished"]),
    (r"wood|plank|timber|crate|bark|\blog|slat", ["wood", "wood_varnished"]),
    (r"shingl|rooftile|roof", ["roof", "metal_painted", "metal_bare", "concrete"]),
    (r"tile|mosaic", ["tile_glazed", "paving", "roof"]),
    (r"conc(?!a)|cement|cmnt", ["concrete"]),
    (r"plaster|stucco|render", ["plaster"]),
    (r"stone|rock|cliff|marble|cobble|granite|boulder", ["stone"]),
    (r"(?<!b)road|asph|tarmac|\btar(?!get)|hiway|freeway|junction|crossing", ["asphalt"]),
    (r"pave|pvmt|sidewalk|kerb|curb|pavement", ["paving", "concrete"]),
    (r"dirt(?!y)|sand|mud|gravel|ground|soil|desert|beach|dust", ["dirt", "grass", "stone"]),
    (r"grass|gras|(?<![_a-z])lawn(?!c)|hedge|bush|leaf|leaves|(?<!s)tree|plant|foliage|veget|ivy|weed(?!oor)|palm|agave|flower", ["grass"]),
    (r"cloth|fabric|carpet|awning|canvas|curtain|(?<![a-z])rug|towel", ["fabric"]),
    (r"tyre|tire|rubber", ["rubber"]),
    (r"plastic|bin\b|wheelie|keyboard|keybd|phone|mouse", ["plastic"]),
    (r"(?<!de)sign|logo|billb|advert|\bad_|neon|banner|price|menu", ["sign", "paper", "metal_painted"]),
    (r"door|gate|fence", ["wood", "metal_painted", "metal_bare", "rust", "window", "plaster"]),
    (r"wall|facade|front|side|bldg|build|house|shop|apart|block", ["plaster", "brick", "concrete", "stone",
                                                                    "facade", "metal_painted"]),
]

# (regex on TXD name, classes added to the texture's name candidates). A TXD
# full of billboards says more than "diderSachs01" does.
TXD_RULES: list[tuple[str, list[str]]] = [
    (r"^tags", ["sign"]),  # gang tag decals
    (r"billb|signage|gassign|adverts?\b|_ads\b|ads\d|hoarding", ["sign", "paper"]),
]

# hidden CLIP probe: does the texture carry large lettering? Separates real
# signs (0.8-1.0) from control panels, LOD buildings, lights (0.0-0.25) on RoSA.
TEXT_PROBE: dict[str, dict] = {
    "_text": dict(prompts=["large painted letters and words", "a sign with big readable lettering",
                           "big printed words and numbers", "a logo with a brand name"]),
    "_notext": dict(prompts=["a control panel with knobs and buttons", "a building seen from afar",
                             "a plain surface without writing", "light bulbs", "machinery details",
                             "a wall with windows"]),
}
CLIP_CLASSES = {**CLASSES, **TEXT_PROBE}  # what the Classifier embeds
TEXT_MIN = 0.50        # sign/paper from CLIP alone also needs this text score
TEXT_SIGN = 0.75       # ...or this, with sign+paper+screen >= PRINT_SUM, when no single class is sure

# _HS height maps (Proper Shaders parallax occlusion, pbr_batch --height):
# "auto" writes them for RELIEF classes, "all" for every class with height > 0 in strengths.csv.

HEIGHT_NAME_SKIP = r"atlas|texpage|texturepage|texpage\d"  # several unrelated parts in one texture


def relief_safe(txd: str, tex: str) -> bool:
    """parallax is skipped on vehicles, peds, weapons, LODs and named atlases"""
    return not (usage.kind(txd) in ("vehicle", "ped", "weapon") or usage.is_lod(txd, tex)
                or re.search(HEIGHT_NAME_SKIP, tex, re.I))


RELIEF = {"brick", "stone", "paving", "roof", "tile_glazed", "wood", "dirt", "concrete", "asphalt", "rust"}

PRINT = ("sign", "paper", "screen")  # flat printed/emissive classes
PRINT_SUM = 0.40
METAL_MIN_CONF = 0.70  # CLIP alone needs this much to call a texture bare metal
PRINT_MAX = 0.20       # ...and printed classes must stay below this (silver sign backgrounds look like steel)
CLIP_MIN_CONF = 0.35  # below this the CLIP vote falls back to "generic" (or the name's first class)
NAME_PRIOR = 4.0      # name candidates' CLIP probability is multiplied by this before the vote

# TXDs / textures that never get shadermaps (HUD, map, fonts, icons)
SKIP_TXD = r"^(radar\d+|hud|fonts?|frontend\w*|particle|loadsc\d+|outro|intro\w*|splash\w*)$"
SKIP_TEX = r"icon$"


@dataclass
class Material:
    cls: str
    rough: float
    metal: float
    source: str      # override | name | name+clip | clip | default
    conf: float = 1.0
    normal: float = 1.0  # normal-map strength (0 = flat)
    detail: float = 1.0  # roughness-detail multiplier
    height: float | None = None  # override: _HS depth 0..1 (None = strengths.csv)


def _mat(cls: str, source: str, conf: float = 1.0, rough=None, metal=None, normal=None) -> Material:
    c = CLASSES[cls]
    return Material(cls, c["rough"] if rough is None else rough, c["metal"] if metal is None else metal,
                    source, conf, c.get("normal", 1.0) if normal is None else normal, c.get("detail", 1.0))


def name_candidates(tex: str) -> list[str] | None:
    for pat, classes in NAME_RULES:
        if re.search(pat, tex, re.I):
            return classes
    return None


STRENGTHS_CSV = Path(__file__).resolve().parent / "strengths.csv"
_strengths = None


def strengths(cls: str) -> tuple[float, float, float, float]:
    """(normal target = RMS slope, height depth 0..1, roughness spread, PBRify weight) of a class, from strengths.csv"""
    global _strengths
    if _strengths is None:
        with open(STRENGTHS_CSV, newline="", encoding="utf-8-sig") as f:
            _strengths = {r["class"].strip(): tuple(float(r[k]) for k in ("normal", "height", "rough_var", "rough_lum")) for r in csv.DictReader(f)}
        unknown = set(_strengths) - set(CLASSES)
        if unknown:
            raise ValueError(f"{STRENGTHS_CSV}: unknown class {', '.join(sorted(unknown))}")
    return _strengths.get(cls, (0.25, 0.30, 0.06, 0.3))


class Overrides:
    """CSV with columns txd,texture,class[,rough,metal,normal,height]; texture may be a glob.
    The materials_report.csv written by a run is valid input (edit and reuse)."""

    def __init__(self, path: Path | None):
        self.rows = []
        if path is None:
            return
        with open(path, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                tex = (r.get("texture") or "").strip()
                if not tex:
                    continue
                cls = (r.get("class") or "").strip() or None
                if cls and cls not in CLASSES:
                    raise ValueError(f"{path}: unknown class '{cls}' (known: {', '.join(CLASSES)})")
                num = lambda k: float(r[k]) if (r.get(k) or "").strip() else None
                self.rows.append(((r.get("txd") or "").strip().lower(), tex.lower(), cls,
                                  num("rough"), num("metal"), num("normal"), num("height")))

    def find(self, txd: str, tex: str):
        txd, tex = txd.lower(), tex.lower()
        for rtxd, rtex, cls, rough, metal, normal, height in self.rows:
            if (not rtxd or fnmatch.fnmatch(txd, rtxd)) and fnmatch.fnmatch(tex, rtex):
                return cls, rough, metal, normal, height
        return None


# what a vehicle / weapon texture can be made of (usage.kind); anything else is ruled out
KIND_ALLOW = {
    "vehicle": {"metal_painted", "metal_bare", "wheel_rim", "plastic", "rubber", "glass", "leather", "fabric",
                "wood", "wood_varnished", "rust", "sign"},
    "weapon": {"metal_bare", "metal_painted", "plastic", "wood", "wood_varnished", "leather", "rubber", "rust",
               "fabric", "glass"},
}
KIND_DEFAULT = {"vehicle": "metal_painted", "weapon": "metal_painted"}
VEHICLE_NAMES = [(r"steer", ["plastic", "leather"]), (r"wheel|hubcap", ["wheel_rim"]),
                 (r"interior|dash|steer|trim", ["plastic", "leather", "fabric"]),
                 (r"remap|body|chassis|hull", ["metal_painted", "sign"]),
                 (r"decal|sticker|advert|logo|sign", ["sign"])]


def _resolve_kind(knd: str, tex: str, clip_probs) -> Material:
    """vehicle/weapon texture: name + CLIP restricted to the classes that make sense"""
    allow = KIND_ALLOW[knd]
    cands = next((c for p, c in VEHICLE_NAMES if re.search(p, tex, re.I)), None) if knd == "vehicle" else None
    cands = cands or [c for c in name_candidates(tex) or [] if c in allow]
    default = cands[0] if cands else KIND_DEFAULT[knd]
    if len(cands) == 1:
        return _mat(cands[0], f"{knd}+name")
    if clip_probs is None:
        return _mat(default, knd, 0.0)
    probs = clip_probs([k for k in CLASSES if k in allow])
    probs = {k: v * (NAME_PRIOR if k in cands else 1.0) for k, v in probs.items()}
    tot = sum(probs.values())
    cls = max(probs, key=probs.get)
    conf = probs[cls] / tot
    named = cls in cands
    need = CLASSES[cls].get("min_conf", 0.0) or 0.0
    if conf < (0.35 if named else max(0.50, need)):
        return _mat(default, f"{knd}-low", conf)
    if cls == "sign" and not named and clip_probs(list(TEXT_PROBE))["_text"] < TEXT_MIN:
        return _mat(default, f"{knd}-low", conf)
    if CLASSES[cls]["metal"] > 0 and not named and (knd == "vehicle" or conf < METAL_MIN_CONF):
        return _mat("metal_painted", f"{knd}-nometal", conf)
    return _mat(cls, f"{knd}+clip", conf)


def _resolve(txd: str, tex: str, clip_probs, overrides: Overrides) -> Material:
    """clip_probs: callable(list[str]) -> dict class->prob (renormalised), or None."""
    o = overrides.find(txd, tex)
    if o:
        cls, rough, metal, normal, height = o
        m = _mat(cls or "generic", "override", 1.0, rough, metal, normal)
        m.cls = cls or "generic"
        m.height = height
        return m
    knd = usage.kind(txd)
    if knd == "ped":
        return _mat("character", "ped")
    if knd in KIND_ALLOW:
        return _resolve_kind(knd, tex, clip_probs)
    if usage.is_lod(txd, tex):
        bc = usage.base_class(tex)
        if bc:
            return _mat(bc, "lod-base")
    cands = name_candidates(tex)
    for pat, extra in TXD_RULES:
        if txd and re.search(pat, txd, re.I):
            cands = extra if not cands else list(dict.fromkeys(cands + extra))
            break
    if cands and len(cands) == 1:
        return _mat(cands[0], "name")
    if clip_probs is None:
        return _mat(cands[0] if cands else "generic", "name" if cands else "default", 0.0)
    # CLIP over every class; name candidates act as a soft prior, so a very
    # confident image result can still overrule a generic name ("block" -> tiles)
    allc = [k for k in CLASSES if CLASSES[k]["prompts"]]
    raw = clip_probs(allc)
    probs = raw
    if cands:
        probs = {k: v * (NAME_PRIOR if k in cands else 1.0) for k, v in probs.items()}
        s = sum(probs.values())
        probs = {k: v / s for k, v in probs.items()}
    cls = max(probs, key=probs.get)
    conf = probs[cls]
    if conf < CLIP_MIN_CONF:
        return _mat(cands[0] if cands else "generic", "name" if cands else "clip-low", conf)
    src = "clip" if not cands else ("name+clip" if cls in cands else "clip>name")
    named = bool(cands and cls in cands)
    need = CLASSES[cls].get("min_conf", 0.0)
    if knd == "map" and cls == "character":
        need = None  # never a ped skin on a map model
    text = clip_probs(list(TEXT_PROBE)).get("_text", 0.0) if cls in PRINT else 0.0
    if not named and need != 0.0 and (need is None or conf < (need if not cands else max(need, 0.90))
                                      or (cls in PRINT and text < TEXT_MIN)):
        # a gated class (print, character) from the image alone isn't trusted.
        # Clear large lettering + print overall (split between sign/paper/screen) -> flat
        if cls in PRINT and not cands:  # a contradicting name (shutter, door) keeps its normals
            psum = sum(raw.get(k, 0.0) for k in PRINT)
            if text >= TEXT_SIGN and psum >= PRINT_SUM:
                pc = "paper" if raw.get("paper", 0) > raw.get("sign", 0) else "sign"
                return _mixed(_mat(pc, src + "-text", text), raw)
        # otherwise the best ungated class
        gated = {k for k in probs if CLASSES[k].get("min_conf", 0.0) != 0.0 and not (cands and k in cands)}
        rest = {k: v for k, v in probs.items() if k not in gated}
        alt = max(rest, key=rest.get)
        aconf = rest[alt] / max(1e-6, sum(rest.values()))
        if aconf < CLIP_MIN_CONF:
            alt = cands[0] if cands else "generic"
        elif CLASSES[alt]["metal"] > 0 and not (cands and alt in cands):
            alt = "metal_painted"
        m = _mat(alt, src + "-gated", aconf)
        if text >= TEXT_MIN:
            m.normal = min(m.normal, 0.5)  # it still carries painted text
        return m
    if CLASSES[cls]["metal"] > 0 and not named:
        # bare metal from the image alone: only when CLIP is sure and it isn't print
        if conf < METAL_MIN_CONF or sum(raw.get(k, 0.0) for k in PRINT) >= PRINT_MAX:
            return _mat("metal_painted", src + "-nometal", conf)
    m = _mat(cls, src, conf)
    return _mixed(m, raw) if cls in PRINT else m  # single-candidate names returned earlier


MIXED = ("facade", "window", "character")  # a shop front with a big sign is still a shop front
MIXED_MIN = 0.15


def _mixed(m: Material, raw: dict) -> Material:
    """Print picked from the image: half normals if it also looks like a facade/window/character."""
    if sum(raw.get(k, 0.0) for k in MIXED) >= MIXED_MIN:
        m.normal = max(m.normal, 0.5)
        m.source += "-mixed"
    return m


# Rockstar's collision surface types (surface_scan.py -> categories/surfaces.csv).
# Gameplay data, so only used for trustworthy groups and unsure detections.
SURFACE_CSV = Path(__file__).resolve().parent / "categories" / "surfaces.csv"
SURFACE_TRUST = {"asphalt", "grass", "dirt", "paving", "metal_painted"}
SURFACE_SHARE, SURFACE_AREA, SURFACE_WEAK = 0.60, 20.0, 0.60
SURFACE_KEEP = {"sign", "paper", "screen", "glass", "window", "character", "wheel_rim", "metal_bare", "rust", "facade"}
_surfaces = None


def resolve(txd: str, tex: str, clip_probs, overrides: Overrides) -> Material:
    global _surfaces
    m = _resolve(txd, tex, clip_probs, overrides)
    if _surfaces is None:
        _surfaces = {}
        if SURFACE_CSV.exists():
            import surface_map
            _surfaces = surface_map.load(SURFACE_CSV)
    ev = _surfaces.get(tex.lower())
    if ev is None or m.source == "override" or m.cls in SURFACE_KEEP or m.conf >= SURFACE_WEAK:
        return m
    cls, share, area, _ = ev
    if cls == m.cls or cls not in SURFACE_TRUST or share < SURFACE_SHARE or area < SURFACE_AREA:
        return m
    if cls in ("paving", "metal_painted") and m.cls != "generic":
        return m  # gameplay tags too loose to contradict a real class
    n = _mat(cls, "surface", share)
    n.normal = min(n.normal, m.normal)
    return n


# Landscape materials share one roughness scale and one normal gain, so neighbouring ground
# textures (sand, a sand-to-dirt blend, the road edge) match at their seams instead of each
# being normalised on its own.
TERRAIN = {"dirt", "grass", "asphalt", "paving", "stone", "concrete"}
_ground = None


def is_terrain(cls: str, tex: str) -> bool:
    global _ground
    if cls in TERRAIN:
        return True
    if cls != "generic":
        return False
    if _ground is None:
        _ground = set()
        if SURFACE_CSV.exists():
            import surface_map
            _ground = surface_map.level_ground(SURFACE_CSV)
    return tex.lower() in _ground

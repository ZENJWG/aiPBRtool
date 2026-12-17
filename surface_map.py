"""Collision surface (surface_scan.py) -> material class evidence per texture."""
import csv
import re
from collections import Counter
from pathlib import Path

# first match wins; unmatched surfaces (DEFAULT, P_WASTEGROUND, CAR, ...) give no evidence
GROUPS = [
    (r"^TARMAC|^P_ROADSIDE$", "asphalt"), (r"^PAVEMENT", "paving"),
    (r"CONCRETE$|^CONCRETE_BEACH$|^FUCKED_CONCRETE$", "concrete"),
    (r"^(GRASS|GOLFGRASS|STEEP_SLIDYGRASS|MEADOW|PARKGRASS|FLOWERBED|VEGETATION|HEDGE|CORNFIELD|P_GRASS|P_BUSHY|P_FLOWERBED)", "grass"),
    (r"^(MUD|DIRT|SAND|GRAVEL|WOODLANDGROUND|P_SAND|P_DIRT|P_FOR?REST|P_WOOD|P_DESERT|P_RIVER|P_UNDERWATER|WATER_RIVERBED)", "dirt"),
    (r"^(ROCK|STEEP_CLIFF|P_MOUNTAIN|STAIRSSTONE)", "stone"),
    (r"^(WOOD_|FLOORBOARD|STAIRSWOOD)", "wood"),
    (r"^(GARAGE_DOOR|THICK_METAL|SCAFFOLD|LAMP_POST|METAL_|GIRDER|CONTAINER|STAIRSMETAL|FLOORMETAL|THIN_METAL|FIRE_HYDRANT)", "metal_painted"),
    (r"^(GLASS|UNBREAKABLE_GLASS)", "glass"), (r"^(CARPET|STAIRSCARPET|TRANSPARENT_CLOTH)", "fabric"),
    (r"^CARDBOARD", "cardboard"), (r"^PLASTIC", "plastic"), (r"^RUBBER", "rubber"),
]


GROUND = {"asphalt", "paving", "grass", "dirt"}


def group(surface):
    return next((c for p, c in GROUPS if re.search(p, surface)), None)


def load(path):
    """texture -> (class, share of ALL matched area, area, share among typed area)"""
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        c = Counter()
        for tok in r["votes"].split():
            s, v = tok.rsplit(":", 1)
            g = group(s)
            if g:
                c[g] += float(v)
        if sum(c.values()) > 0 and float(r["coverage"]) >= 0.2:
            k, v = c.most_common(1)[0]
            if k in GROUND and float(r["level"]) < 0.5:
                continue  # building collision tagged as ground
            out[r["texture"]] = (k, v, float(r["area"]) * float(r["coverage"]), v / sum(c.values()))
    return out


def level_ground(path):
    """textures that the collision data shows lying mostly flat on the landscape"""
    out = set()
    for r in csv.DictReader(open(path, encoding="utf-8")):
        try:
            if float(r["level"]) >= 0.6 and float(r["area"]) * float(r["coverage"]) >= 20:
                out.add(r["texture"].lower())
        except (KeyError, ValueError):
            pass
    return out

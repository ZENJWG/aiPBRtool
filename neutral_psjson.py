"""Make Proper Shaders' MaterialsData.psjson neutral for textures that have
pbrtools _ps maps, so the map's B (roughness) / A (metallic) / RG (normals)
are used as generated.

  python -I neutral_psjson.py <MaterialsData.psjson> <texture list> [--dry-run]

<texture list>: a folder of TXDs (every texture name in them), a
scan_materials keys/CSV file, or a materials_report.csv.

Why (LitPrelight.cso, map pipeline, disassembled): the _ps sample is
  roughness = B * g_vMaterialParams.x,  metallic = A * g_vMaterialParams.y,
  normal strength = g_vMaterialParams.w * 1.3 (normals off when 0).
For listed textures this sets Roughness = 1.0 (x1), removes Metallicness
(the default every metal-less entry already uses) and NormalMapScale.
Stochastic, CastShadow, AlphaRef and unlisted textures are left alone.
A backup is written to pbrtools\\backups first.
"""
import csv
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def texture_names(src: Path) -> set[str]:
    if src.is_dir():
        import rwtxd
        names = set()
        for f in src.rglob("*.txd"):
            try:
                names |= {t.name.lower() for t in rwtxd.read_txd(f)}
            except Exception as e:  # noqa: BLE001
                print(f"! {f.name}: {e}")
        return names
    with open(src, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.reader(fh))
    col = rows[0].index("texture") if rows and "texture" in rows[0] else 1
    start = 1 if rows and "texture" in rows[0] else 0
    return {r[col].lower() for r in rows[start:] if len(r) > col}


def main():
    psj, src = Path(sys.argv[1]), Path(sys.argv[2])
    dry = "--dry-run" in sys.argv
    names = texture_names(src)
    raw = psj.read_bytes()
    crlf = b"\r\n" in raw
    data = json.loads(raw.decode("utf-8-sig"))
    mats = data["Materials"]
    n_hit = n_rough = n_metal = n_nrm = 0
    for m in mats:
        if str(m.get("TextureName", "")).lower() not in names:
            continue
        n_hit += 1
        if m.get("Roughness") != 1.0:
            n_rough += 1
        m["Roughness"] = 1.0
        if m.pop("Metallicness", None) is not None:
            n_metal += 1
        if m.pop("NormalMapScale", None) is not None:
            n_nrm += 1
    print(f"{len(names)} textures with _ps maps; {len(mats)} psjson entries, {n_hit} of them match")
    print(f"Roughness -> 1.0: {n_rough}, Metallicness removed: {n_metal}, NormalMapScale removed: {n_nrm}")
    if dry:
        return
    bdir = HERE / "backups"
    bdir.mkdir(exist_ok=True)
    bak = bdir / f"{psj.stem}_{time.strftime('%Y%m%d_%H%M%S')}{psj.suffix}"
    shutil.copy2(psj, bak)
    out = json.dumps(data, indent="\t", ensure_ascii=False)
    if crlf:
        out = out.replace("\n", "\r\n")
    psj.write_bytes(out.encode("utf-8"))
    print(f"written {psj}\nbackup  {bak}")


if __name__ == "__main__":
    main()

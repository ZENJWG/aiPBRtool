# pbrtools — technical reference

Created by **Zeneric**. See [README](../README.md) for installation and GTA III / Red Skies quick starts. The examples and calibration measurements below are from the original GTA San Andreas / RoSA development workflow; they are not a claim of native GTA III D3D8 TXD support.

ComfyUI portable v0.46.0 (CUDA 13, torch 2.14.1) + PBRify Remix 1.7.2
+ Marigold v1.1 (kijai node, optional) + texconv (DirectXTex may2026).

## Output format (from MixMods "Readme (or die).txt")

For custom RGBA ordering, manual channel editing and recompression, see [Channel packing](channel-packing.md).

Packed shadermap `<texture>_ps`:

| Channel | Content |
|---|---|
| R | Normal X |
| G | Normal Y (up; **OpenGL**) |
| B | Roughness |
| A | Metallic (optional) |

DXT1 when there's no metallic, DXT5 with metallic, full mipmaps. The tool
writes `<txd>_ps.txd` for each diffuse `.txd`. Normal strength is tuned in-game with
`NormalMapScale` in `.psjson`.

## Usage

TXDs go straight in. Give it a `.txd` file, or a folder of them (sub-folders
included); loose PNG/DDS/TGA images work too:

```bat
pbr_batch.bat "H:\GTASAtz2\...\dynamic_2.txd" H:\ps
pbr_batch.bat H:\some\txd_folder H:\ps
```

For `dynamic_2.txd` you get:

| Path | What |
|---|---|
| `H:\ps\dynamic_2_ps.txd` | finished TXD (DXT1/DXT5, mipmaps); put it in modloader |
| `H:\ps\dynamic_2\<tex>_ps.png` | per-texture maps, for editing (DDS is temporary; `--keep-dds` keeps it) |
| `H:\ps\dynamic_2\<tex>_src.png` | decoded source diffuse (only with `--save-source`) |

Reruns skip finished textures (`--force` redoes them). TXDs and textures
already ending in `_ps` are ignored. TXDs must be PC/D3D9 (SA PC format);
DXT1/3/5, 8888/888, 565/1555/4444 and palettised textures are decoded.

### Material detection

Each texture gets a material class, which sets its base roughness, metallic
and **normal strength**. PBRify supplies the per-pixel variation around that
base (`--rough-detail`, default 1.0). Detection works in this order:

1. **Overrides** from `--materials file.csv`
2. **Name rules** (`materials.py`). `NAME_RULES` match the texture name:
   explicit names like `brick`, `rust`, `monitor` or `concrete` decide alone,
   while generic ones like `wall`, `door`, `wheel` or `window` only boost a set
   of likely classes. `TXD_RULES` add context from the TXD name (`tags_*`,
   `*billb*`, `*signage*`, `*gassign*`).
3. **CLIP ViT-L/14** image classification (`models\clip-vit-large-patch14`).
   It can overrule a generic name when it's confident (e.g. `venblock01` →
   glazed tiles). Below 35% confidence the texture falls back to the name's
   first class, or `generic`.

**Printed surfaces get flat normals** (no embossed letters or logos) and are
never metallic: `sign` (rough 0.60), `paper` (0.90) and `screen` (0.15).
CLIP alone isn't trusted for them. In a scan of 22k RoSA textures it called AC
units, crates and control panels "screen", and off-white walls "paper". So:

- `screen` only comes from names (`monitor`, `tv`, `radardisp`, ...).
- `sign` and `paper` from the image alone need high confidence (75% / 90%)
  **and** a separate CLIP "large lettering" probe of at least 0.5. If no single
  class is sure but the lettering score is at least 0.75, the texture still
  counts as print. Real signs score 0.8–1.0 on this probe; panels, LOD
  buildings and lights score 0.0–0.25.
- When a print texture also looks like a facade, window or character (a shop
  front with a big sign), it keeps half-strength normals.
- Rejected print falls back to the best other class, with half normals if it
  has lettering.
- **Bare metal** from CLIP alone needs 70% confidence and no print evidence.
  Generic metal names (`metal`, `pipe`, `grate`, ...) fall back to painted
  metal, not bare. Only chrome, galvanised, aluminium, tread plate and wheel
  rims default to metallic.

| class | rough | | class | rough |
|---|---|---|---|---|
| glass | 0.05 | | wood | 0.75 |
| screen (flat) | 0.15 | | brick, roof, paving, grass, rust, facade | 0.80–0.85 |
| tile_glazed | 0.25 | | plaster, stone, rubber | 0.85 |
| window (glass+frame, detail ×1.6) | 0.30 | | concrete, asphalt, fabric, cardboard | 0.90 |
| metal_bare, wheel_rim (metallic 1) | 0.30 | | paper (flat) | 0.90 |
| wood_varnished | 0.40 | | dirt | 0.95 |
| metal_painted, plastic | 0.45 | | leather | 0.55 |
| sign (flat) | 0.60 | | character (ped skins, normals ×0.5) | 0.60 |
| generic | 0.70 | | | |

Each run writes `<output>\materials_report.csv`, listing every texture's class,
how it was decided, its confidence and the applied normal strength. To correct
it, copy the file and edit the `class` column, or fill in `rough`, `metal`
or `normal` (0 = flat, 1 = full). Pass it back with `--materials`. The
`texture` and `txd` columns accept globs:

```csv
txd,texture,class,rough,metal,normal
santavenice3,venblock01,plaster,,,
,glass_office*,,0.15,,
,*wheel*,wheel_rim,,,
,*poster*,,,,0
```

`--normal-strength` scales all normal maps on top of the class strength.

### Checking detection on a whole folder

```bat
set PY=ComfyUI_windows_portable\python_embeded\python.exe
%PY% -I scan_materials.py "I:\New folder (20)" H:\scan\scan.csv --thumbs H:\scan\thumbs
%PY% -I scan_materials.py --rescore H:\scan\scan.csv
%PY% -I contact_sheet.py H:\scan\scan.csv H:\scan\thumbs H:\scan\signs.png "cls=='sign'"
```

The scan classifies every texture without generating maps (22k textures in
about 7 min) and caches CLIP features. After editing `materials.py`, run
`--rescore` to reclassify everything in seconds. `contact_sheet.py` renders a
thumbnail grid for any filter.

`--no-classify` turns detection off (raw PBRify roughness). HUD/radar/font TXDs
and `*icon` textures are skipped; `--no-skip` processes them too.

### Hand edits → TXD

Edit `H:\ps\dynamic_2\<tex>_ps.png` (Photoshop/GIMP channels or a Substance
Painter export; B = roughness, A = metallic), then repack without AI:

```bat
pbr_batch.bat H:\ps\dynamic_2 H:\ps\dynamic_2_ps.txd --pack
```

PNGs are compressed in a temporary folder, so no DDS files are left behind. A PNG with a real alpha
channel becomes DXT5, otherwise DXT1. sRGB tags in edited PNGs are ignored, so
the data stays linear.

The batch runs the models in-process (`engine.py`), so no ComfyUI server is
involved. PBRify runs in fp16 with cuDNN autotuning, tiled at 1024 px with
blended seams. Resizing and channel packing happen on the GPU. Decoding and
PNG/DDS writing run on CPU threads in parallel with the GPU.

Speed (RTX 4070 SUPER, `dynamic_2.txd`, 11 textures at 1024–2048 px): 79 s via
the old ComfyUI path → **14 s** (1.24 s/texture including start-up). Output
matches the old path within 1 level on average and ≤3 levels for 99% of
pixels. The old driver is kept as `pbr_batch_comfy.py` (it needs a running
ComfyUI server).

Performance options: `--tile 512` if VRAM is short, `--workers N` for CPU threads.

### Options

| Option | Default | Meaning |
|---|---|---|
| `--ps-size source\|work\|<px>` | source | shadermap size |
| `--half` | | `_ps` at half the diffuse size (¼ memory) |
| `--ps-max <px>` | 0 | cap on the `_ps` long edge; `0` = none (default: same size as the diffuse) |
| `--upscale-below <px>` | 1024 | PBRify 4x upscale first for small (vanilla-size) sources |
| `--no-metal` | | no metallic (A) at all: every `_ps` is RGB/DXT1. With `--pack`, alpha in edited PNGs is dropped |
| `--marigold` | off | Marigold metallic → alpha / DXT5 |
| `--metallic auto\|always\|never` | auto | with `--marigold`: keep alpha only if ≥2% of pixels are metal |
| `--metal-threshold` | 0.6 | Marigold metallic below this is zeroed |
| `--rough-source pbrify\|marigold\|blend` | pbrify | |
| `--rough-scale`, `--rough-bias` | 1, 0 | roughness = clamp(r·scale + bias) |
| `--normal-source pbrify\|marigold\|blend` | pbrify | |
| `--dx` | | DirectX (Y−) normals instead of OpenGL |
| `--flip-x` | | invert normal X |
| `--keep-maps` | | also write separate maps + de-lit albedo to `<output>\_maps` |
| `--no-txd` | | PNG only, no `_ps.txd` |
| `--keep-dds` | | keep `<tex>_ps.dds` next to the PNGs |

## Red Skies (`--redskies`)

The same maps for Red Skies (Crimson Skies: High Road to Revenge), named `_rs`:

```bat
pbr_batch.bat "<Red Skies>\textures\replacement" "<Red Skies>\textures\replacement\_rs" --redskies
```

- Input: the texture pack's loose PNGs (`<w>x<h>_<key>_<format>.png`), or the game's own dumps (`textures\dumps`).
  Existing `_rs`, `_ps`, `_HS` and `_src` images, the output folder and `_maps` folders are never read as input.
- Output: `<w>x<h>_<key>_<format>_rs.png`, same packing as `_ps` (R/G normal, OpenGL green up; B roughness; A
  metallic, RGB when there is none). The game reads any `_rs` image under `textures\replacement`, so the output
  folder can sit inside it. It makes the mipmaps itself.
- `--bc7` also writes each map as `<...>_rs.dds` (BC7, full mipmaps) beside its PNG. The game loads the DDS in
  place of the PNG: a quarter of the memory, no mipmaps to make. The PNG stays for editing.
- `--compress` (no AI, no output folder) BC7s every PNG of a texture pack into a `.dds` beside it, maps and
  replacement textures alike, skipping up-to-date ones:

  ```bat
  pbr_batch.bat "<Red Skies>\textures\replacement" --compress
  ```

  After hand-editing a PNG, run it again (a PNG newer than its DDS is recompressed). A material map without
  metal gets alpha 0 in its DDS. `--compress-only textures` converts only the replacement textures (no `_rs`
  maps); `--compress-only maps` only the maps. With an output folder the `.dds` go there instead (same
  subfolders), e.g. the game's own dumps straight into the pack:
  `pbr_batch.bat "<Red Skies>\textures\dumps\world" "<Red Skies>\textures\replacement\world" --compress`, as the game reads an RGB map. Sizes that are not whole 4x4 blocks stay PNG.
- No TXD, no `_HS` height maps, no DirectX/flip options (the game's shader expects OpenGL normals).
- Materials come from CLIP alone: the names are hashes, and a hex key can spell `face` or `cafe`. Use
  `--materials` with key globs (`,*01abb30da5cebc35*,metal_bare,,,`) to correct a texture.
- In game: Material maps (PBR), Material bumps and Material shine on the modern graphics page (Texture pack On).

## Calibration notes

The existing `_ps` maps were not used for calibration; only their channel format was used. Notes below are from RoSA diffuse textures.

- PBRify's normal model outputs DirectX. After the green flip, its normals
  match the OpenGL convention (+0.7 correlation with height and luminance
  slopes on both axes).
- Marigold normals are about 0 correlation with the same slopes on UV atlases
  (it predicts camera-space normals for scenes), so they're off by default.
- Marigold metallic marks about 70% of the painted (dielectric) hydrant as
  metal, so it's opt-in. Use it only for clearly metal textures, or paint alpha
  masks by hand.
- PBRify roughness averages about 0.45 on RoSA props. Adjust with
  `--rough-scale/--rough-bias` if surfaces look too glossy.

## Interactive

`ComfyUI_windows_portable\run_nvidia_gpu.bat` opens the UI (Load Upscale Model
+ Upscale Image (using Model) with the `1x-PBRify_*` / `4x-PBRify-*` models).

## Proper Shaders MaterialsData.psjson

The map shader (`LitPrelight.cso`, disassembled) uses the `_ps` map as
roughness = B × `g_vMaterialParams.x`, metallic = A × `.y`, and normal
strength = `.w` × 1.3, where `.w` is `NormalMapScale` (0 switches normals off).
So the psjson values can scale a generated map. `neutral_psjson.py` makes them
neutral for every texture that gets a `_ps` map: `Roughness` = 1.0,
`Metallicness` and `NormalMapScale` removed. `Stochastic`, `CastShadow`,
`AlphaRef` and textures without maps are untouched. It writes a backup to
`backups\` first.

```bat
%PY% -I neutral_psjson.py "H:\GTASAtz2\modloader\Proper Shaders\data\MaterialsData.psjson" "I:\New folder (20)" --dry-run
```

The second argument is a TXD folder, a `scan_materials` keys/CSV file or a
`materials_report.csv`. Leave out `--dry-run` to write the file.

## Parallax height maps (on by default)

Proper Shaders' `[ParallaxOcclusion]` (`settings\ProperShaders - Rendering.ini`)
gives real relief to any texture with a `<texture>_HS` height map in its `_ps`
TXD (white = top). The map shader reads the green channel.

```bat
pbr_batch.bat "I:\New folder (20)" I:\ps123                  :: default: height for almost everything
pbr_batch.bat "I:\New folder (20)" I:\ps123 --height auto     :: relief materials only
pbr_batch.bat "I:\New folder (20)" I:\ps123 --no-height       :: none
```

- By default (`all`), every texture gets `_HS` except sign, paper, screen
  and glass, and anything detected with flat normals.
- `auto` covers brick, stone, paving, roof, tiles, wood, dirt, concrete,
  asphalt and rust only. The sets are `RELIEF` / `NO_RELIEF` in `materials.py`.
- The height is integrated from PBRify's normal map (Frankot–Chellappa, via
  FFT; the textures tile). So the relief matches the normals: joints and cracks
  are low, stones and slabs high. Large-scale drift is removed and the map is
  stretched to the full 0–255 range. PBRify's own height model mostly follows
  brightness (dark stones low, light mortar high), so it isn't used.
- Output is `<tex>_HS.png` (greyscale, editable) next to `<tex>_ps.png`, packed
  after it into `<txd>_ps.txd` as DXT1 with mipmaps. `--pack` picks up
  hand-edited `_HS.png` files too.
- Existing outputs need `--force` to get height maps. Rerunning a texture
  with `--no-height` deletes its old `_HS.png`.
- Relief depth and quality are set in-game: `Depth`, `SurfaceHeight`,
  `SelfShadow` and the step counts in `[ParallaxOcclusion]`. Each texture with
  `_HS` costs ray-march steps in-game; use `--height auto` if that's too slow.

## Texture categories and collision surfaces

`categories\` holds the per-category lists. To rebuild them:

```bat
%PY% -I surface_scan.py "H:\GTASAtz2" categories\surfaces.csv
%PY% -I scan_materials.py --rescore categories\scan.csv
%PY% -I export_categories.py categories\scan.csv categories
```

`surface_scan.py` (about 30 s, reads the game only) matches model triangles to
collision faces and records Rockstar's surface type per texture. Detection
(`materials.resolve`) uses it, as source `surface`, only when it is unsure
(confidence below 0.60), for asphalt, grass, dirt, paving and painted metal.
Ground types also need mostly horizontal faces. Surface types are gameplay
tags: see-through fences are "cloth" and leaves are "wood", so they don't
override confident results. Delete `surfaces.csv` to turn this off.

## Per-material normal and height strength (`strengths.csv`)

PBRify's normals are weak and nearly the same strength on every material (mean
slope about 0.13 on dirt, concrete and asphalt). `strengths.csv` sets, per class:

- `normal`: target RMS slope. Each texture is scaled to it (0.7x to 3x). 0 = flat.
- `height`: `_HS` depth, 0 to 1. White stays on the surface. 0 = no `_HS`.
  Nearly flat textures get less. 1 = the full `Depth` in `[ParallaxOcclusion]`.

Multiply everything with `--normal-strength` / `--height-strength`.
`--raw-normals` keeps PBRify's own strength. Per texture, a `--materials` CSV
takes `normal` (multiplier) and `height` (depth 0 to 1) columns.

Parallax is skipped on vehicles, peds, weapons, LODs, named atlases and
textures with transparent pixels. This section supersedes `RELIEF`/`NO_RELIEF`
above (`--height auto` still uses `RELIEF`).

## TXD usage (`usage.py`)

`%PY% -I usage.py "H:\GTASAtz2"` reads the .ide files into
`categories\usage.csv`. Ped TXDs are always `character`, vehicle and weapon
textures are limited to plausible classes, and map textures are never
`character`. A LOD texture takes its full-size texture's category
(from `categories.csv`) when the name matches.

## Roughness and metallic variation (`surface_maps.py`)

PBRify's roughness is close to texture brightness and varies little, so it is
only one input now:

- `rough_var` (strengths.csv): roughness spread of the class around its base.
- `rough_lum`: weight of PBRify's signal, -1 to 1. Negative (metals, leather)
  means dark stains are rougher. The rest comes from cavities (low = rougher).
- Windows/facades (`glass_panes.py`): Grounding DINO finds windows and panes,
  SAM 2.1 outlines them, CLIPSeg confirms glass. Whole panes, so curtains,
  posters and reflections don't cut holes. Panes get roughness 0.08 and nearly
  flat normals/height; frames and wall 0.78. About 2-10 s per window/facade
  texture, once per image. `--no-segment` turns it off.
- Metal classes: colour masks remove rust (rough 0.85, non-metal), saturated
  paint, and on wheels the tyre, holes and background.
- `metal_painted` stays non-metal; strong rust patches become rough.

`--rough-detail` multiplies the spread.

Smooth materials (glass, screens, bare metal, wheel rims, plastic, varnished
wood, leather, glazed tile, painted metal, windows) have low `normal` targets
in `strengths.csv`. Below 0.2 the 0.7× floor is dropped, so PBRify's invented
bumps on them are removed rather than kept. Glass panes are fully flat.
`materials_dms.py` (Apple DMS46, `models\dms46`) checks glass and sets
per-region roughness on facades and windows.

## SAM 3 (glass panes)

When `models\sam3` exists alongside the fallback DINO, SAM 2.1 and CLIPSeg models (gated: accept Meta's licence on Hugging Face, then
`hf auth login`), `glass_panes.Sam3Panes` replaces the Grounding DINO + SAM 2.1
path. It finds panes from the prompts "window pane" / "glass", fills holes from
reflections or lettering, squares panes off, and drops anything that is really a
"decorative wall panel" or sits behind a "balcony railing". About 1 s per
window/facade texture. Without SAM 3 the older path is used automatically.

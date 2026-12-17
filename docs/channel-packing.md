# Channel packing

The original `_ps` (Proper Shaders) and `_rs` (Red Skies) PNGs store linear data: R = normal X, G = normal Y (OpenGL), B = roughness, A = metallic. RGB maps omit metallic; treat missing alpha as **zero metallic**, not white. `_HS` is a separate grayscale height map for Proper Shaders.

## Change channels without AI

```bat
repack_channels.bat "D:\pbr_output" "D:\custom_maps" --rgba normal_x,normal_y_inv,metallic,roughness
```

Accepts a single `_ps.png` / `_rs.png` or a folder (recursive). Produces RGBA PNGs with the same names and relative paths in a separate folder. The input must use the original layout; do not repack already-swizzled maps as if they were originals. Use `--force` to replace previous output. No models or GPU are used; only Pillow is required. With a regular Python installation containing Pillow, `python repack_channels.py` accepts the same arguments.

| Source name | Meaning |
| --- | --- |
| `normal_x`, `normal_y` | Encoded normal components |
| `normal_x_inv`, `normal_y_inv` | Invert the selected component; Y inversion converts OpenGL to DirectX for standard input |
| `roughness`, `smoothness` | Roughness or its inverse (255 minus roughness) |
| `metallic` | Original alpha, or zero for RGB input |
| `0`, `1` | Constant black or white |

The utility only rearranges existing data. It does not estimate missing AO, height, or other maps. It writes PNGs, not TXDs or DDS; recompress with a format that preserves the new channels (including alpha, if used).

## Edit manually in an image editor

Open a generated PNG in an editor with RGBA channel controls. Copy or swap the individual grayscale channels; invert a channel for smoothness or normal sign conversion. To add metallic to an RGB source, create an alpha channel initialized to black. Keep numeric values intact (no gamma conversion, premultiplication, or alpha flattening). Save as RGBA PNG when alpha is needed.

For the **original** game layout, rebuild edited GTA material TXDs or Red Skies DDS maps without AI:

```bat
pbr_batch.bat "D:\pbr_output\example" "D:\pbr_output\example_ps.txd" --pack
pbr_batch.bat "D:\Red Skies\textures\replacement" --compress --compress-only maps --force
```

TXD repacking is D3D9-only. Existing newer DDS files can be reused by `--pack`; remove stale DDS copies if necessary. These game-specific paths assume their normal layout and alpha conventions. For a custom shader, use a suitable external packer or `tools\texconv.exe` (e.g. `-f BC7_UNORM -m 0` for linear BC7 with alpha).

## Change the generator source

In `pbr_batch.py`, find `gpu_process()` and its `chans = [...]` block. The tensors `n[:, 0:1] * 0.5 + 0.5`, `n[:, 1:2] * 0.5 + 0.5`, `rough` and `metal` are the final material data. A missing `metal` is `None`; use `torch.zeros_like(rough)` when a custom channel requires it. The `torch.cat(chans, 1)` call packs them in order.

If you change this block, also update `write_outputs()` (RGB/RGBA mode, BC1/BC3 choice and BC7 zero-alpha behavior) and any TXD repacking/alpha assumptions. The legacy `pbr_batch_comfy.py` has a separate NumPy `rgb = [...]` / `np.dstack` packing block. The normal launcher uses `pbr_batch.py`.

The offline repacker is recommended instead of changing these code paths: it leaves the default game formats and original texture generation untouched. Custom layouts require matching shader changes.

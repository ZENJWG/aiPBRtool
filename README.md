# pbrtools

**Created by Zeneric.** AI-assisted batch generation of PBR material maps from existing game textures: normals, roughness, metallic and optional parallax height.

## Projects

pbrtools generated the PBR textures used in:

- **GTA III — Proper Shaders (PBR):** [GTA3 Xbox Version HD PS PBR](https://libertycity.net/files/gta-3/249666-gta3-xbox-version-hd-ps-pbr.html)
- **Crimson Skies: High Road to Revenge — [Red Skies](https://github.com/ZENJWG/Red-Skies)** (PBR feature).

## Setup

Windows 10/11, NVIDIA CUDA GPU and current drivers, internet for initial setup, and approximately 25 GB free space. 8 GB VRAM is a practical starting point. Install 7-Zip if archive extraction fails.

```bat
setup.bat
```

Automatically downloads ComfyUI Windows Portable, Python dependencies, PBRify Remix, CLIP and public glass-segmentation models. Existing files are reused. No separate Python install or running ComfyUI server is needed; generation runs locally. `texconv.exe` is included.

Optional: `setup.bat -Minimal` (skip glass models), `-Marigold` (extra PBR models), `-Sam3` (requires Hugging Face access). [Manual setup and model sources](docs/setup.md).

## Usage

**GTA III / Proper Shaders** — export diffuse textures to loose images first (native D3D8 TXDs are not supported; PC/D3D9 TXDs are supported).

```bat
pbr_batch.bat "D:\textures" "D:\pbr_output"
```

Outputs `_ps.png`, optional `_HS.png` height maps, and `_ps.txd` for compatible TXD inputs. Install/package maps according to your Proper Shaders build.

**Red Skies** — generate `_rs.png` and BC7 DDS material maps, then enable PBR in the modern graphics settings:

```bat
pbr_batch.bat "D:\Red Skies\textures\replacement" "D:\Red Skies\textures\replacement\_rs" --redskies --bc7
```

Useful options: `--force` regenerate, `--tile 512` reduce VRAM use, `--keep-maps` save intermediate maps, `--no-height` disable height maps. Run `pbr_batch.bat --help` for all options.

## Packed maps / custom RGBA

Both projects use this default linear-data layout:

| Channel | Content |
| --- | --- |
| R | Normal X |
| G | Normal Y (OpenGL / Y+) |
| B | Roughness |
| A | Metallic (optional; absent = nonmetal) |

To manually change the packing, edit individual channels in an image editor, or use the included CPU-only repacker. For example, swap roughness and metallic and invert normal Y for a custom shader:

```bat
repack_channels.bat "D:\pbr_output" "D:\custom_maps" --rgba normal_x,normal_y_inv,metallic,roughness
```

The four values are **R,G,B,A** in order. Choices: `normal_x`, `normal_y`, `roughness`, `metallic`, `smoothness`, `normal_x_inv`, `normal_y_inv`, `0`, `1`. Original PNGs stay unchanged. Custom maps must match the target shader; they are not drop-in replacements for the two projects unless their shaders expect that layout.

[Channel editing, source changes and recompression](docs/channel-packing.md).

## Credits / documentation

pbrtools — **Zeneric**. Uses PBRify Remix (Kim2091), ComfyUI, PyTorch, Hugging Face models and Microsoft DirectXTex.

[Setup](docs/setup.md) · [Technical reference](docs/technical-reference.md) · [Third-party credits](THIRD_PARTY.md) · [Changelog](CHANGELOG.md)

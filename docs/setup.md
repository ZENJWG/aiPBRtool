# Installation and models

Created by Zeneric. Start with [README.md](../README.md).

## Automatic setup (Windows / NVIDIA)

Run `setup.bat` from Command Prompt, or `./setup.bat` from PowerShell. It installs into this repository only, reuses a complete portable runtime and already downloaded model files, and does not install or start a game or ComfyUI server. If you already use ComfyUI, place a compatible Windows Portable installation beside `pbr_batch.py` in the layout below. The setup installs missing Python packages into that portable environment. The runtime URL follows the upstream NVIDIA portable release; use a compatible manually downloaded build if your GPU requires an older CUDA version.

| Command | Downloads |
| --- | --- |
| `setup.bat` | Portable runtime, PBRify, CLIP and public glass segmentation models |
| `setup.bat -Minimal` | Runtime, PBRify and CLIP only |
| `setup.bat -Marigold` | Default setup plus Marigold IID and normals |
| `setup.bat -Sam3` | Default setup plus gated SAM 3, after access and login |

Flags can be combined. Before using optional models, review their upstream terms. The default setup does not fetch Apple DMS46 or the gated SAM 3 model. Internet is needed to set up/update downloads; installed weights are loaded from local folders during normal batch operation.

## Expected directory layout

```text
pbrtools/
  setup.bat
  pbr_batch.bat
  pbr_batch.py
  strengths.csv
  categories/
  tools/texconv.exe
  ComfyUI_windows_portable/
    python_embeded/python.exe
    ComfyUI/models/
      upscale_models/
        1x-PBRify_NormalV3.pth
        1x-PBRify_RoughnessV2.pth
        4x-PBRify-UpscalerV4.safetensors
        1x-PBRify_Height.pth
      diffusers/                        # optional Marigold
        marigold-iid-appearance-v1-1/
        marigold-normals-v1-1/
  models/
    clip-vit-large-patch14/
    grounding-dino-base/
    sam2.1-hiera-large/
    clipseg-rd64-refined/
    sam3/                               # optional; gated
    dms46/DMS46_v1.pt                   # optional; manual
```

The portable directory supplies CUDA PyTorch and Python. pbrtools uses NumPy, Pillow, SciPy, Spandrel and Transformers; the optional Marigold path uses Diffusers and Accelerate. The original development notes describe ComfyUI Portable v0.46.0, CUDA 13 and PyTorch 2.14.1; the setup does not pin that exact runtime release.

## Model sources / manual installation

| Component | Source and location |
| --- | --- |
| ComfyUI Portable | [Official releases](https://github.com/Comfy-Org/ComfyUI/releases); extract the NVIDIA portable archive so the embedded Python path above exists. |
| PBRify Remix 1.7.2 | [Kim2091 releases](https://github.com/Kim2091/PBRify_Remix/releases/tag/v1.7.2_ComfyOnly); extract the four exact weights above into `ComfyUI/models/upscale_models`. The [standard release](https://github.com/Kim2091/PBRify_Remix/releases/tag/v1.7.2) is another source for matching filenames. |
| CLIP | [openai/clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14), under `models/clip-vit-large-patch14`. |
| Glass segmentation | [Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-base), [SAM 2.1](https://huggingface.co/facebook/sam2.1-hiera-large) and [CLIPSeg](https://huggingface.co/CIDAS/clipseg-rd64-refined), under their corresponding `models/` directories. |
| SAM 3 (optional) | [facebook/sam3](https://huggingface.co/facebook/sam3), under `models/sam3`. |
| DMS46 (optional) | [Apple DMS dataset project](https://github.com/apple-aiml-research/ml-dms-dataset); review the model licence, download the pretrained model archive, extract `DMS46_v1.pt` into `models/dms46`. |
| Marigold (optional) | [IID appearance](https://huggingface.co/prs-eth/marigold-iid-appearance-v1-1) and [normals](https://huggingface.co/prs-eth/marigold-normals-v1-1), into the diffusers folders above, including FP16 weights and configuration files. |

Hugging Face model folders need the relevant configuration, tokenizer/processor files and `model.safetensors` (Marigold uses its Diffusers folder structure and FP16 weights instead). Do not simply rename a `.pth` file to `.safetensors`.

### SAM 3 access

Request access and accept the model terms on [Hugging Face](https://huggingface.co/facebook/sam3). After the default setup, log in with the portable Hugging Face CLI:

```bat
ComfyUI_windows_portable\python_embeded\Scripts\hf.exe auth login
setup.bat -Sam3
```

If the CLI is unavailable, use `HF_TOKEN` in your current shell with an authorized read token (do not publish it or commit it to Git). SAM 3 requires a Transformers version that exposes `Sam3Model` and `Sam3Processor`. The current batch driver also checks that the fallback DINO/SAM 2.1 weights and CLIPSeg exist, even when using SAM 3.

## Troubleshooting

- **CUDA unavailable:** check the NVIDIA driver and whether the portable PyTorch build supports your GPU. Older GPUs may require an older NVIDIA portable release. CPU/AMD support is not implemented in the current generation engine.
- **Out of memory:** try `--tile 512`, `--max-size 1024`, `--no-segment`, or disable optional Marigold. `--half` reduces output size, not necessarily inference memory.
- **Model missing / incomplete:** rerun setup or manually download the exact files into the layout above. If an archive is corrupt, remove its cached copy in `.setup-cache` and rerun. If `-Sam3` returns 401/403, check your Hugging Face access and authentication.
- **Unsupported GTA III TXD:** `rwtxd.py` only reads/writes D3D9 platform 9. Export original GTA III textures as loose PNGs or convert TXDs using a suitable external texture tool. Check the generated map packaging against your Proper Shaders build.
- **Unexpected materials:** edit a copy of `materials_report.csv`, then pass it with `--materials` and `--force`. Red Skies uses image classification because its texture filenames are hashes.
- **Missing compression:** check `tools/texconv.exe`. It is included in the supplied source archive. Windows may require an appropriate Microsoft Visual C++ runtime depending on the binary build.

The setup scripts are provided for Windows; the end-to-end downloads and GPU inference were not executed in the documentation packaging environment.

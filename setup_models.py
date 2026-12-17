"""Download pbrtools dependencies and weights into the portable installation."""
from __future__ import annotations
import argparse
import importlib.metadata as metadata
from pathlib import Path
import shutil
import subprocess
import sys
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
COMFY = ROOT / 'ComfyUI_windows_portable' / 'ComfyUI'
UPSCALE = COMFY / 'models' / 'upscale_models'
MODELS = ROOT / 'models'
CACHE = ROOT / '.setup-cache'
PBRIFY = (
    '1x-PBRify_NormalV3.pth', '1x-PBRify_RoughnessV2.pth',
    '4x-PBRify-UpscalerV4.safetensors', '1x-PBRify_Height.pth',
)
RELEASES = (
    ('v1.7.2_ComfyOnly', 'PBRify_Remix_1.7.2_ComfyUI_ONLY.zip'),
    ('v1.7.2', 'PBRify_Remix-1.7.2.zip'),
)


def download(url: str, dst: Path) -> None:
    if dst.is_file() and dst.stat().st_size:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    partial = dst.with_name(dst.name + '.part')
    print(f'Downloading {dst.name} ...', flush=True)
    request = urllib.request.Request(url, headers={'User-Agent': 'pbrtools-setup'})
    with urllib.request.urlopen(request, timeout=120) as response, partial.open('wb') as out:
        shutil.copyfileobj(response, out, length=1024 * 1024)
    partial.replace(dst)


def pbrify() -> None:
    UPSCALE.mkdir(parents=True, exist_ok=True)
    for tag, name in RELEASES:
        missing = {n for n in PBRIFY if not (UPSCALE / n).is_file()}
        if not missing:
            return
        archive = CACHE / name
        download(f'https://github.com/Kim2091/PBRify_Remix/releases/download/{tag}/{name}', archive)
        with zipfile.ZipFile(archive) as z:
            for entry in z.infolist():
                leaf = Path(entry.filename).name
                if leaf not in missing or entry.is_dir():
                    continue
                dst = UPSCALE / leaf
                partial = dst.with_name(dst.name + '.part')
                with z.open(entry) as src, partial.open('wb') as out:
                    shutil.copyfileobj(src, out)
                partial.replace(dst)
                missing.remove(leaf)
        archive.unlink()
    missing = [n for n in PBRIFY if not (UPSCALE / n).is_file()]
    if missing:
        raise RuntimeError('Missing exact PBRify weights: ' + ', '.join(missing) +
                           '. Obtain them from the official PBRify release and place them in ' + str(UPSCALE))


def install_dependencies(args) -> None:
    from importlib.util import find_spec
    # Preserve CUDA PyTorch supplied by ComfyUI; never request a different torch build.
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable. Install a compatible NVIDIA driver/runtime first.')
    required = {'numpy': 'numpy', 'PIL': 'Pillow', 'scipy': 'scipy',
                'spandrel': 'spandrel', 'huggingface_hub': 'huggingface_hub',
                'transformers': 'transformers>=4.57,<6', 'safetensors': 'safetensors'}
    if args.marigold:
        required.update(diffusers='diffusers>=0.35', accelerate='accelerate')
    packages = [spec for module, spec in required.items() if find_spec(module) is None]
    if find_spec('transformers') is not None:
        from packaging.version import Version
        if not Version('4.57') <= Version(metadata.version('transformers')) < Version('6'):
            packages.append(required['transformers'])
    if args.marigold and find_spec('diffusers') is not None:
        from packaging.version import Version
        if Version(metadata.version('diffusers')) < Version('0.35'):
            packages.append(required['diffusers'])
    if packages:
        # Pin existing torch distributions so pip cannot silently switch CUDA builds.
        constraints = CACHE / 'torch-constraints.txt'
        pins = []
        for pkg in ('torch', 'torchvision', 'torchaudio'):
            try:
                pins.append(f'{pkg}=={metadata.version(pkg)}')
            except metadata.PackageNotFoundError:
                pass
        constraints.write_text('\n'.join(pins) + '\n', encoding='utf-8')
        subprocess.run([sys.executable, '-I', '-m', 'pip', 'install', '-c', str(constraints), *packages], check=True)


def hf(repo: str, dest: Path, *, diffusers: bool = False) -> None:
    from huggingface_hub import snapshot_download
    patterns = ['*.json', '*.txt', '*.safetensors', 'README.md', 'LICENSE*']
    kwargs = {}
    if diffusers:
        patterns = ['*.json', '*.txt', '*.fp16.safetensors', 'README.md', 'LICENSE*']
    print(f'Checking {repo} ...', flush=True)
    snapshot_download(repo_id=repo, local_dir=str(dest), allow_patterns=patterns, **kwargs)
    expected = 'model_index.json' if diffusers else 'model.safetensors'
    if not (dest / expected).is_file():
        raise RuntimeError(f'{repo}: missing expected {expected}; see docs/setup.md')
    if diffusers and not list(dest.rglob('*.fp16.safetensors')):
        raise RuntimeError(f'{repo}: FP16 weights not downloaded')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--minimal', action='store_true')
    parser.add_argument('--marigold', action='store_true')
    parser.add_argument('--sam3', action='store_true')
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    install_dependencies(args)
    pbrify()
    hf('openai/clip-vit-large-patch14', MODELS / 'clip-vit-large-patch14')
    if not args.minimal or args.sam3:
        for repo in ('IDEA-Research/grounding-dino-base', 'facebook/sam2.1-hiera-large', 'CIDAS/clipseg-rd64-refined'):
            hf(repo, MODELS / repo.split('/')[-1])
    if args.sam3:
        hf('facebook/sam3', MODELS / 'sam3')
    if args.marigold:
        for name in ('marigold-iid-appearance-v1-1', 'marigold-normals-v1-1'):
            hf('prs-eth/' + name, COMFY / 'models' / 'diffusers' / name, diffusers=True)
    print('Model setup complete.')


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(f'Setup failed: {exc}', file=sys.stderr)
        sys.exit(1)

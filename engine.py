"""
In-process GPU engine for pbr_batch: PBRify (spandrel) + optional Marigold (diffusers).

Measured on RTX 4070 SUPER, 2048x2048: PBRify SPAN fp32 9-13 s per model
(ComfyUI path), fp16 + cudnn.benchmark ~0.3 s. fp16 vs fp32 max abs
difference 0.004-0.012 (below 8-bit/DXT precision). Large images are tiled
(1024 px, feathered overlap) so VRAM never spills to shared memory.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

COMFY = Path(__file__).resolve().parent / "ComfyUI_windows_portable" / "ComfyUI"
UPSCALE_DIR = COMFY / "models" / "upscale_models"
DIFFUSERS_DIR = COMFY / "models" / "diffusers"


class Engine:
    def __init__(self, tile: int = 1024, overlap: int = 32):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU not available")
        torch.backends.cudnn.benchmark = True
        self.dev = torch.device("cuda")
        self.tile, self.overlap = tile, overlap
        self._models: dict = {}
        self._pipes: dict = {}

    # ------------------------------------------------------------- PBRify
    def _model(self, name: str):
        if name not in self._models:
            from spandrel import ModelLoader
            d = ModelLoader().load_from_file(str(UPSCALE_DIR / name))
            if d.supports_half:
                dtype = torch.float16
            elif d.supports_bfloat16:
                dtype = torch.bfloat16
            else:
                dtype = torch.float32
            m = d.model.to(self.dev).eval().to(dtype)
            self._models[name] = (m, dtype, d.scale)
        return self._models[name]

    @torch.inference_mode()
    def run(self, name: str, x: torch.Tensor) -> torch.Tensor:
        """x: (1,3,H,W) float in [0,1] on GPU -> model output float32 [0,1]."""
        m, dtype, s = self._model(name)
        # transformer upscalers are much heavier per pixel -> smaller tiles
        tile = self.tile if s == 1 else max(128, self.tile // 4)
        ov = self.overlap if s == 1 else 16
        _, _, H, W = x.shape
        if H <= tile and W <= tile:
            return m(x.to(dtype)).float().clamp_(0, 1)

        def starts(n, t):
            if n <= t:
                return [0]
            st, p = [], 0
            while True:
                st.append(min(p, n - t))
                if p + t >= n:
                    return st
                p += t - 2 * ov

        out = torch.zeros((1, 3, H * s, W * s), device=self.dev)
        wsum = torch.zeros((1, 1, H * s, W * s), device=self.dev)
        for y in starts(H, tile):
            for x0 in starts(W, tile):
                th, tw = min(tile, H), min(tile, W)
                pred = m(x[..., y:y + th, x0:x0 + tw].to(dtype)).float()
                wy = self._ramp(th * s, ov * s, y > 0, y + th < H)
                wx = self._ramp(tw * s, ov * s, x0 > 0, x0 + tw < W)
                w = (wy[:, None] * wx[None, :])[None, None]
                out[..., y * s:(y + th) * s, x0 * s:(x0 + tw) * s] += pred * w
                wsum[..., y * s:(y + th) * s, x0 * s:(x0 + tw) * s] += w
        return (out / wsum.clamp_min(1e-6)).clamp_(0, 1)

    def _ramp(self, n: int, ov: int, lo: bool, hi: bool) -> torch.Tensor:
        r = torch.ones(n, device=self.dev)
        edge = (torch.arange(2 * ov, device=self.dev) + 0.5) / (2 * ov)
        if lo:
            r[:2 * ov] = edge
        if hi:
            r[-2 * ov:] = edge.flip(0)
        return r

    # ------------------------------------------------------------ Marigold
    def _pipe(self, kind: str):
        if kind not in self._pipes:
            from diffusers import MarigoldIntrinsicsPipeline, MarigoldNormalsPipeline
            if kind == "iid":
                cls, folder = MarigoldIntrinsicsPipeline, "marigold-iid-appearance-v1-1"
            else:
                cls, folder = MarigoldNormalsPipeline, "marigold-normals-v1-1"
            path = DIFFUSERS_DIR / folder
            if not path.exists():
                raise RuntimeError(f"Marigold model missing: {path}")
            p = cls.from_pretrained(str(path), variant="fp16", torch_dtype=torch.float16).to(self.dev)
            p.set_progress_bar_config(disable=True)
            self._pipes[kind] = p
        return self._pipes[kind]

    @torch.inference_mode()
    def marigold(self, kind: str, x: torch.Tensor, steps: int, ensemble: int, res: int):
        """iid -> (albedo, material) each (1,3,H,W) [0,1];
        normals -> (1,3,H,W) in [-1,1], camera space Y+ (OpenGL-like)."""
        p = self._pipe(kind)
        g = torch.Generator(self.dev).manual_seed(123)
        o = p(x[0].float(), num_inference_steps=steps, ensemble_size=ensemble,
              processing_resolution=res, generator=g, output_type="pt")
        pred = o.prediction.float().to(self.dev)
        if pred.shape[-2:] != x.shape[-2:]:
            pred = F.interpolate(pred, size=x.shape[-2:], mode="bilinear", align_corners=False)
        if kind == "iid":
            return pred[0:1].clamp(0, 1), pred[1:2].clamp(0, 1)
        return pred[0:1]


CLIP_DIR = Path(__file__).resolve().parent / "models" / "clip-vit-large-patch14"


class Classifier:
    """CLIP ViT-L/14 zero-shot material classifier (prompt-ensembled)."""

    def __init__(self, dev, classes: dict):
        from transformers import CLIPModel, CLIPTokenizer
        if not (CLIP_DIR / "model.safetensors").exists():
            raise RuntimeError(f"CLIP model missing: {CLIP_DIR}")
        self.dev = dev
        self.model = CLIPModel.from_pretrained(str(CLIP_DIR), torch_dtype=torch.float16).to(dev).eval()
        tok = CLIPTokenizer.from_pretrained(str(CLIP_DIR))
        self.names, embs = [], []
        with torch.inference_mode():
            for name, c in classes.items():
                if not c["prompts"]:
                    continue
                texts = [f"a close-up texture of {p}" for p in c["prompts"]]
                t = tok(texts, padding=True, return_tensors="pt").to(dev)
                e = self._text_features(t)
                e = e / e.norm(dim=-1, keepdim=True)
                e = e.mean(0)
                embs.append(e / e.norm())
                self.names.append(name)
        self.text = torch.stack(embs)  # (C, D)
        self.scale = self.model.logit_scale.exp().float()
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=dev).view(1, 3, 1, 1)

    # projections called directly: transformers 5 get_*_features return output objects
    def _text_features(self, t) -> torch.Tensor:
        out = self.model.text_model(input_ids=t["input_ids"], attention_mask=t.get("attention_mask"))
        return self.model.text_projection(out.pooler_output)

    def _image_features(self, pixel_values) -> torch.Tensor:
        out = self.model.vision_model(pixel_values=pixel_values)
        return self.model.visual_projection(out.pooler_output)

    @torch.inference_mode()
    def features(self, x: torch.Tensor) -> torch.Tensor:
        """x: (1,3,H,W) [0,1] on GPU -> (2, D) unit image features: whole texture
        squashed to 224 (no crop) + a centre crop at native detail."""
        whole = F.interpolate(x, size=(224, 224), mode="bicubic", antialias=True, align_corners=False)
        h, w = x.shape[-2:]
        s = min(h, w, 512)
        crop = x[..., (h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
        crop = F.interpolate(crop, size=(224, 224), mode="bicubic", antialias=True, align_corners=False)
        batch = ((torch.cat([whole, crop]).clamp(0, 1) - self.mean) / self.std).half()
        f = self._image_features(batch).float()
        return f / f.norm(dim=-1, keepdim=True)

    @torch.inference_mode()
    def logits_from(self, f: torch.Tensor) -> dict:
        """f: (2, D) from features(); the two views' logits are averaged."""
        lg = (self.scale * f.to(self.dev).float() @ self.text.float().T).mean(0)
        return dict(zip(self.names, lg.tolist()))

    def logits(self, x: torch.Tensor) -> dict:
        return self.logits_from(self.features(x))


def softmax_over(logits: dict, pool: list[str]) -> dict:
    import math
    vals = [logits[c] for c in pool if c in logits]
    keys = [c for c in pool if c in logits]
    m = max(vals)
    ex = [math.exp(v - m) for v in vals]
    s = sum(ex)
    return {k: e / s for k, e in zip(keys, ex)}


def resize(t: torch.Tensor, size_wh: tuple[int, int]) -> torch.Tensor:
    w, h = size_wh
    if t.shape[-1] == w and t.shape[-2] == h:
        return t
    return F.interpolate(t, size=(h, w), mode="bicubic", antialias=True, align_corners=False)


def lowpass(t: torch.Tensor, radius: int) -> torch.Tensor:
    h, w = t.shape[-2:]
    small = F.interpolate(t, size=(max(1, h // radius), max(1, w // radius)), mode="area")
    return F.interpolate(small, size=(h, w), mode="bilinear", align_corners=False)

"""Per-pixel material masks and roughness / metallic maps.

All tensors (1,C,H,W) on the GPU, values 0..1.
"""
from pathlib import Path

import torch
import torch.nn.functional as F

SEG_DIR = Path(__file__).resolve().parent / "models" / "clipseg-rd64-refined"
TERRAIN_BASE, TERRAIN_K, TERRAIN_SLOPE = 0.88, 0.6, 0.32  # shared ground roughness scale and normal slope
R_GLASS, R_WALL, R_RUST, R_TYRE = 0.08, 0.78, 0.85, 0.85
PANE_FLATTEN = 1.0    # how much of the normals/height is removed on glass panes


class Segmenter:
    """CLIPSeg text-prompted mask (only 'glass' proved reliable on RoSA textures)."""

    def __init__(self, dev):
        from transformers import CLIPSegForImageSegmentation, CLIPTokenizer
        self.dev = dev
        self.model = CLIPSegForImageSegmentation.from_pretrained(str(SEG_DIR)).to(dev).eval()
        t = CLIPTokenizer.from_pretrained(str(SEG_DIR))(["glass", "a window pane"], padding=True, return_tensors="pt")
        self.ids, self.att = t["input_ids"].to(dev), t["attention_mask"].to(dev)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    def glass(self, x):
        i = F.interpolate(x.float(), size=(352, 352), mode="bicubic", antialias=True, align_corners=False).clamp(0, 1)
        i = ((i - self.mean) / self.std).expand(2, -1, -1, -1)
        with torch.no_grad():
            p = torch.sigmoid(self.model(pixel_values=i, input_ids=self.ids, attention_mask=self.att).logits)
        return p.float().mean(0)[None, None].clone()


def smooth(x, lo, hi):
    t = ((x - lo) / (hi - lo)).clamp(0, 1)
    return t * t * (3 - 2 * t)


def box(x, r):
    return F.avg_pool2d(F.pad(x, (r, r, r, r), mode="replicate"), 2 * r + 1, stride=1)


def hsv(x):
    mx, mn = x.max(1, keepdim=True)[0], x.min(1, keepdim=True)[0]
    d = mx - mn
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    dd = d.clamp(min=1e-5)
    h = torch.where(mx == r, ((g - b) / dd) % 6, torch.where(mx == g, (b - r) / dd + 2, (r - g) / dd + 4)) * 60
    return h, d / mx.clamp(min=1e-5), mx


def luma(x):
    return (x * torch.tensor([0.299, 0.587, 0.114], device=x.device).view(1, 3, 1, 1)).sum(1, keepdim=True)


def rust_mask(x):
    h, s, v = hsv(box(x, 1))
    return smooth(s, 0.38, 0.55) * smooth(h, 4, 10) * (1 - smooth(h, 30, 40)) * smooth(v, 0.08, 0.16) * (1 - smooth(v, 0.70, 0.85))


def rim_mask(x):
    """bright rim vs dark tyre/holes. Otsu threshold when there are two clear
    tones (tyres are often grey or bluish), else just the dark parts are cut."""
    L = box(luma(x), 1)
    v = L[L > 0.06]
    lo, hi = 0.10, 0.22
    if v.numel() > 256:
        hist = torch.histc(v, 64, 0, 1)
        c = (torch.arange(64, device=x.device) + 0.5) / 64
        w0 = hist.cumsum(0)
        m0 = (hist * c).cumsum(0)
        w1, m1 = w0[-1] - w0, m0[-1] - m0
        a, b = m0 / w0.clamp(min=1), m1 / w1.clamp(min=1)
        k = int((w0 * w1 * (a - b) ** 2).argmax())
        if float(a[k]) < 0.32 and float(b[k]) > 1.9 * float(a[k]):
            th = min(0.45, float(c[k]))
            lo, hi = th - 0.04, th + 0.08
    return smooth(L, lo, hi)


def zscore(t):
    return ((t - t.mean()) / t.std().clamp(min=1e-4)).clamp(-2.5, 2.5)


def roughness(x, cls, base, var, lum_w, pr, height, pane, terrain=False, dms_rough=None):
    """base +- var, shaped by cavities (low = rougher) and PBRify's signal.
    lum_w: weight and sign of PBRify's (brightness-like) signal; negative for
    metals, where stains are darker and rougher."""
    if terrain:
        # absolute scale shared by all ground textures (PBRify averages ~0.55): the same sand
        # gets the same roughness in every texture, so seams between them do not show
        rough = TERRAIN_BASE + 0.5 * (base - TERRAIN_BASE) + TERRAIN_K * (pr - 0.55) - 0.02 * zscore(height)
        return rough.clamp(0.04, 1)
    sig = lum_w * zscore(pr) - (1 - abs(lum_w)) * zscore(height)
    rough = base + var * zscore(sig)
    wall = R_WALL if cls in ("window", "facade", "sign") and pane is not None else base
    rough = rough + (wall - base)
    if dms_rough is not None and cls in ("facade", "window", "generic", "sign"):
        # per-region materials (brick, plaster, concrete, wood, tile...) from DMS
        ok = ~torch.isnan(dms_rough)
        rough = torch.where(ok, rough + (torch.nan_to_num(dms_rough) - wall) * 0.7, rough)
    if pane is not None:
        rough = rough * (1 - pane) + (R_GLASS + 0.10 * (rough - wall).clamp(-0.2, 0.4)) * pane
    if cls in ("metal_painted", "metal_bare", "wheel_rim"):
        r = rust_mask(x)
        if cls == "metal_bare" or float(r.mean()) < 0.5:  # a wholly brown surface is paint
            rough = rough * (1 - r) + (R_RUST + 0.3 * (rough - base)) * r
    if cls == "wheel_rim":
        t = 1 - rim_mask(x)
        rough = rough * (1 - t) + (R_TYRE + 0.3 * (rough - base)) * t
    if dms_rough is not None and cls in ("metal_painted", "metal_bare", "wheel_rim"):
        # non-metal parts DMS found on a metal texture (tyres, plastic trim, wood)
        ok = ~torch.isnan(dms_rough)
        rough = torch.where(ok, rough * 0.4 + torch.nan_to_num(dms_rough) * 0.6, rough)
    return rough.clamp(0.04, 1)


def metallic(x, cls, value, nonmetal=None):
    """per-pixel metal for a metal class: no rust, saturated paint or (wheels) tyre/holes.
    nonmetal: DMS mask of rubber/plastic/fabric/wood/paint parts (only when DMS trusts itself)"""
    _, s, _ = hsv(box(x, 1))
    h = hsv(box(x, 1))[0]
    warm = smooth(h, 34, 40) * (1 - smooth(h, 54, 60))  # brass/gold may be saturated
    m = (1 - rust_mask(x)) * (1 - smooth(s, 0.45, 0.65) * (1 - warm))
    if cls == "wheel_rim":
        m = m * rim_mask(x)
    if nonmetal is not None:
        m = m * (1 - nonmetal.clamp(0, 1))
    return m * value

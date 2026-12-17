"""Apple DMS46 dense material segmentation (models\\dms46\\DMS46_v1.pt, Apple
licence: personal use). Gives a material label per pixel; on GTA textures it is
reliable for glass, brick, plaster/paint, concrete, wood, tile and wheel metal,
not for flat chrome/steel sheets, so metal is never taken from it alone."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

PT = Path(__file__).resolve().parent / "models" / "dms46" / "DMS46_v1.pt"
IDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 18, 19, 20, 21, 23, 24, 26, 27, 29, 30, 32, 33, 34,
       35, 36, 37, 38, 39, 41, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 56]
GLASS = {20, 27, 33}           # glass, mirror, clear plastic
# roughness per DMS material (taxonomy.json ids); None = no opinion
ROUGH = {3: 0.85, 10: 0.90, 29: 0.80, 47: 0.80, 52: 0.70, 53: 0.85, 46: 0.35, 7: 0.30, 43: 0.85, 44: 0.30,
         12: 0.40, 13: 0.90, 5: 0.95, 16: 0.80, 41: 0.95, 36: 0.95, 56: 0.90, 34: 0.45, 35: 0.85, 24: 0.55,
         30: 0.90, 4: 0.90, 6: 0.85, 26: 0.45}


def available() -> bool:
    return PT.exists()


def snap(lab, img):
    """DMS regions are blobby and cross real edges. Re-cut them along the image's
    own edges: watershed regions on the colour gradient, each region takes its
    majority DMS label; tiny regions take their neighbour's (no speckle)."""
    from scipy import ndimage as ndi
    b = F.avg_pool2d(F.pad(img, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
    gx = F.pad(b[..., :, 2:] - b[..., :, :-2], (1, 1, 0, 0)).abs()
    gy = F.pad(b[..., 2:, :] - b[..., :-2, :], (0, 0, 1, 1)).abs()
    grad = (gx + gy).amax(1)[0].cpu().numpy()
    h, w = grad.shape
    seeds, n = ndi.label(grad < max(0.02, float(np.quantile(grad, 0.5))))
    sizes = np.bincount(seeds.ravel())
    small = sizes < max(6, h * w // 8000)
    small[0] = True
    seeds[small[seeds]] = 0
    if not seeds.any():
        return lab
    q = np.clip(grad / max(1e-3, float(np.quantile(grad, 0.98))) * 255, 0, 255).astype(np.uint8)
    reg = ndi.watershed_ift(q, seeds.astype(np.int32), structure=np.ones((3, 3)))
    L = lab.cpu().numpy()
    nreg = int(reg.max()) + 1
    # majority label per region (labels < 64)
    hist = np.zeros((nreg, 64), np.int64)
    np.add.at(hist, (reg.ravel(), np.clip(L.ravel(), 0, 63)), 1)
    out = hist.argmax(1)[reg]
    return torch.from_numpy(out).to(lab.device)


class DMS:
    def __init__(self, dev):
        self.dev = dev
        self.model = torch.jit.load(str(PT), map_location=dev).eval()
        self.lut = torch.tensor(IDS, device=dev)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    @torch.no_grad()
    def labels(self, x):
        """x (1,3,H,W) 0..1 -> (h,w) long tensor of taxonomy ids, long side 512"""
        H, W = x.shape[-2:]
        s = 512 / max(H, W)
        t = F.interpolate(x.float(), size=(max(8, round(H * s)), max(8, round(W * s))), mode="bicubic",
                          antialias=True, align_corners=False).clamp(0, 1)
        o = self.model((t - self.mean) / self.std)
        o = o[0] if isinstance(o, (tuple, list)) else o
        lab = self.lut[o.reshape(o.shape[-2:]).long().clamp(0, 45)]
        return snap(lab, t)


    def nonmetal(self, x, size):
        """-> (share of the texture DMS calls metal, mask of rubber/plastic/fabric/wood/
        leather/paint/paper at size). The mask is only meaningful when the share is
        high: on plain chrome sheets DMS guesses wallpaper or paint."""
        lab = self.labels(x)
        share = float((lab == 26).float().mean())
        nm = sum((lab == k).float() for k in (35, 34, 33, 13, 52, 53, 24, 29, 30, 4))
        m = F.interpolate(nm[None, None], size=(size[1], size[0]), mode="bilinear", align_corners=False)
        return share, m

    def maps(self, x, size):
        """-> (glass prob, roughness or nan) at size (w, h), softly blended at region edges"""
        lab = self.labels(x)
        glass = torch.zeros_like(lab, dtype=torch.float32)
        for g in GLASS:
            glass += (lab == g).float()
        rough = torch.full_like(glass, float("nan"))
        for k, v in ROUGH.items():
            rough = torch.where(lab == k, torch.tensor(v, device=lab.device), rough)
        have = (~torch.isnan(rough)).float()
        rough = torch.nan_to_num(rough)

        def up(t, mode="bilinear"):
            return F.interpolate(t[None, None], size=(size[1], size[0]), mode=mode,
                                 **({"align_corners": False} if mode == "bilinear" else {}))
        r, h = up(rough, "nearest"), up(have, "nearest")  # region edges stay where the image's edges are
        return up(glass), torch.where(h > 0.5, r, torch.full_like(r, float("nan")))

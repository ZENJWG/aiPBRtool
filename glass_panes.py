"""Glass panes in a texture: Grounding DINO finds windows and panes (text
prompts, also zoomed into each window), SAM 2.1 outlines them, CLIPSeg confirms
they look like glass. Shapes are filled, so curtains, posters and reflections
behind the glass don't punch holes in the mask."""
import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage as ndi
from scipy.spatial import ConvexHull, QhullError

MODELS = Path(__file__).resolve().parent / "models"
DINO, SAM = MODELS / "grounding-dino-base", MODELS / "sam2.1-hiera-large"
PROMPT = "a window pane. a glass door. a window."
PROMPT_ZOOM = "a glass pane. a window pane."
PROMPT_FRONT = "a balcony railing. a metal railing."
WORK = 1024
DEBUG = None


def available() -> bool:
    return (DINO / "model.safetensors").exists() and (SAM / "model.safetensors").exists()


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    i = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    return i / (barea(a) + barea(b) - i + 1e-6)


def barea(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def hull_fill(m):
    ys, xs = np.nonzero(m)
    if len(ys) < 10:
        return m
    edge = m & ~ndi.binary_erosion(m)
    ys, xs = np.nonzero(edge)
    try:
        h = ConvexHull(np.stack([xs, ys], 1))
    except (QhullError, ValueError):
        return m
    from PIL import ImageDraw
    im = Image.new("1", (m.shape[1], m.shape[0]))
    ImageDraw.Draw(im).polygon([(int(xs[v]), int(ys[v])) for v in h.vertices], fill=1, outline=1)
    return np.asarray(im).astype(bool)


def tidy(m, box, shape):
    """largest blob of a SAM mask, inside its box, filled and squared off"""
    x0, y0, x1, y1 = box
    pad = 4
    keep = np.zeros(shape, bool)
    keep[max(0, int(y0) - pad):int(y1) + pad, max(0, int(x0) - pad):int(x1) + pad] = True
    m = m & keep
    m = ndi.binary_opening(m, iterations=2)
    lab, n = ndi.label(ndi.binary_closing(np.pad(m, 8), iterations=6)[8:-8, 8:-8])
    if not n:
        return None
    m = lab == (np.bincount(lab.ravel())[1:].argmax() + 1)
    m = ndi.binary_fill_holes(m)
    ys, xs = np.nonzero(m)
    # robust rectangle: rows/columns that are mostly covered
    bx0, bx1, by0, by1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    cols, rows = m[by0:by1].sum(0), m[:, bx0:bx1].sum(1)
    c = np.nonzero(cols > 0.35 * np.quantile(cols[bx0:bx1], 0.9))[0]
    r = np.nonzero(rows > 0.35 * np.quantile(rows[by0:by1], 0.9))[0]
    rx0, rx1, ry0, ry1 = c[0], c[-1] + 1, r[0], r[-1] + 1
    ra = (rx1 - rx0) * (ry1 - ry0)
    inside = m[ry0:ry1, rx0:rx1].sum()
    if inside / ra > 0.88 and iou((rx0, ry0, rx1, ry1), box) > 0.6:
        out = np.zeros(shape, bool)
        out[ry0:ry1, rx0:rx1] = True
        return out
    h = hull_fill(m)
    return h if h.sum() < 1.35 * m.sum() else None  # rings and scraps are not panes


class PaneFinder:
    def __init__(self, dev, seg, dms=None):
        from transformers import AutoProcessor, GroundingDinoForObjectDetection, Sam2Model, Sam2Processor
        self.dev, self.seg, self.dms = dev, seg, dms
        self.gp = AutoProcessor.from_pretrained(str(DINO))
        self.gd = GroundingDinoForObjectDetection.from_pretrained(str(DINO)).to(dev).eval()
        self.sp = Sam2Processor.from_pretrained(str(SAM))
        self.sm = Sam2Model.from_pretrained(str(SAM)).to(dev).eval()
        self.cache: dict[str, np.ndarray | None] = {}

    def detect(self, im, text, thr):
        i = self.gp(images=im, text=text, return_tensors="pt").to(self.dev)
        with torch.inference_mode():
            o = self.gd(**i)
        r = self.gp.post_process_grounded_object_detection(o, i.input_ids, threshold=thr, text_threshold=0.18,
                                                           target_sizes=[(im.height, im.width)])[0]
        return list(zip(r["boxes"].float().cpu().numpy().tolist(), r["scores"].float().cpu().numpy().tolist()))

    def outline(self, im, boxes):
        out = []
        si = self.sp(images=im, input_boxes=[[list(map(float, b)) for b in boxes]], return_tensors="pt").to(self.dev)
        with torch.inference_mode():
            so = self.sm(**si, multimask_output=False)
        ms = self.sp.post_process_masks(so.pred_masks.float().cpu(), si["original_sizes"].cpu())[0]
        for q, b in enumerate(boxes):
            out.append((ms[q, 0].numpy() > 0, float(so.iou_scores[0, q, 0])))
        return out

    def mask(self, rgb, x, size):
        """rgb: source uint8 array (cache key, shared textures repeat across TXDs);
        x: the same image (1,3,H,W); -> (1,1,h,w) pane mask at size (w, h) or None"""
        key = hashlib.md5(rgb.tobytes()).hexdigest() + str(rgb.shape)
        if key not in self.cache:
            m = self(x)
            self.cache[key] = None if m is None else np.packbits(m)
        bits = self.cache[key]
        if bits is None:
            return None
        m = np.unpackbits(bits)[:WORK * WORK].reshape(WORK, WORK).astype(np.float32)
        t = torch.from_numpy(m).to(self.dev)[None, None]
        return F.interpolate(t, size=(size[1], size[0]), mode="bilinear", align_corners=False,
                             antialias=size[0] < WORK or size[1] < WORK).clamp(0, 1)

    def __call__(self, x):
        """x (1,3,H,W) 0..1 -> bool mask (WORK, WORK) or None. Work is done on a
        square resize: texture proportions are arbitrary anyway."""
        g = self.seg.glass(x)
        if float((g > 0.4).float().mean()) < 0.01:
            return None
        t = F.interpolate(x, size=(WORK, WORK), mode="bicubic", antialias=True, align_corners=False).clamp(0, 1)
        arr = (t[0].permute(1, 2, 0) * 255).byte().cpu().numpy()
        glass = F.interpolate(g, size=(WORK, WORK), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
        dglass = None
        if self.dms is not None:  # two opinions on "is this glass": CLIPSeg and DMS
            lab = self.dms.labels(x)
            dg = sum((lab == k).float() for k in (20, 27, 33))
            dglass = F.interpolate(dg[None, None], size=(WORK, WORK), mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
            clipg = glass
            glass = (glass + dglass) / 2  # both must lean towards glass
        im = Image.fromarray(arr)
        dets = [(b, s) for b, s in self.detect(im, PROMPT, 0.20)]
        if not dets:
            return None
        part = [d for d in dets if barea(d[0]) < 0.80 * WORK * WORK]
        # windows to zoom into: the outermost boxes
        tops = []
        for b, s in sorted(part, key=lambda d: -barea(d[0])):
            if barea(b) < 0.45 * WORK * WORK and not any(
                    barea((max(b[0], o[0]), max(b[1], o[1]), min(b[2], o[2]), min(b[3], o[3]))) > 0.6 * barea(b) for o in tops):
                tops.append(b)
        cands = []  # (mask, box, score)

        def add(img, boxes, place):
            if boxes:
                for (m, q), (b, s) in zip(self.outline(img, [b for b, _ in boxes]), boxes):
                    r = tidy(m, b, m.shape)
                    if r is not None and q > 0.5:
                        cands.append(place(r, s * q))
        add(im, dedupe(part or dets), lambda m, s: (m, s))
        for b in tops[:16]:
            mx, my = 0.12 * (b[2] - b[0]), 0.12 * (b[3] - b[1])
            cx0, cy0 = int(max(0, b[0] - mx)), int(max(0, b[1] - my))
            cx1, cy1 = int(min(WORK, b[2] + mx)), int(min(WORK, b[3] + my))
            if cx1 - cx0 < 24 or cy1 - cy0 < 24:
                continue
            k = 768 / max(cx1 - cx0, cy1 - cy0)
            cw, ch = max(64, round((cx1 - cx0) * k)), max(64, round((cy1 - cy0) * k))
            crop = im.crop((cx0, cy0, cx1, cy1)).resize((cw, ch), Image.LANCZOS)
            z = [(bb, s) for bb, s in self.detect(crop, PROMPT_ZOOM, 0.18) if barea(bb) < 0.80 * cw * ch]

            def place(m, s, cx0=cx0, cy0=cy0, cx1=cx1, cy1=cy1):
                full = np.zeros((WORK, WORK), bool)
                sm = Image.fromarray(m).resize((cx1 - cx0, cy1 - cy0), Image.BILINEAR)
                full[cy0:cy1, cx0:cx1] = np.asarray(sm) > 0
                return full, s
            add(crop, dedupe(z), place)
        if dglass is not None:  # glass DMS sees that no detection covers: outline it by its box
            have = np.logical_or.reduce([m for m, _ in cands]) if cands else np.zeros((WORK, WORK), bool)
            lab, n = ndi.label(ndi.binary_opening(dglass > 0.5, iterations=3))
            extra = []
            for i in range(1, n + 1):
                r = lab == i
                if r.sum() > 0.006 * r.size and (r & have).sum() < 0.3 * r.sum() and clipg[r].mean() > 0.35:
                    b = bbox(r)
                    extra.append(([float(v) for v in b], 0.4))
            if extra:
                add(im, extra[:24], lambda m, s: (m, s))
        kept = select(cands, glass, dglass)
        # a window found without panes: look for a clear inner shape (the sash) by points
        lone = [m for m, has in kept if not has and m.mean() < 0.5]
        for m in lone[:16]:
            for q in self.inner(im, m):
                cands.append((q, 0.5))
        if lone:
            kept = select(cands, glass, dglass)
        if DEBUG is not None:
            DEBUG.update(cands=cands, dets=dets)
        if not kept:
            return None
        out = np.logical_or.reduce([m for m, _ in kept])
        L = arr.astype(np.float32).mean(2) / 255
        lab, n = ndi.label(out)
        for i in range(1, n + 1):  # bars across a pane (sash rails, muntins)
            out &= ~bars(lab == i, L)
        # railings / grilles in front of the glass are not glass
        lab, n = ndi.label(out)
        boxes = [bbox(lab == i) for i in range(1, n + 1)]
        # glass window columns (panes stacked in one window share a column)
        wins = []
        for p in sorted(boxes, key=lambda q: q[1]):
            for w in wins:
                if min(w[2], p[2]) - max(w[0], p[0]) > 0.6 * min(w[2] - w[0], p[2] - p[0]) and p[1] - w[3] < 0.25 * (p[3] - p[1]):
                    w[:] = [min(w[0], p[0]), min(w[1], p[1]), max(w[2], p[2]), max(w[3], p[3])]
                    break
            else:
                wins.append(list(p))
        cuts = []  # (window, fraction of its height from the top where the rail starts)
        for b, sc in self.detect(im, PROMPT_FRONT, 0.30):
            x0, y0, x1, y1 = b
            for w in wins:  # a balcony rail covers the bottom of a window and hangs below it
                ow = min(x1, w[2]) - max(x0, w[0])
                hgt = w[3] - w[1]
                if ow > 0.6 * (w[2] - w[0]) and y1 > w[3] - 0.02 * hgt and w[1] + 0.55 * hgt < y0 < w[3]:
                    cuts.append((w, (y0 - w[1]) / hgt))
        for w in wins:  # repeated windows of the same size get the same railing
            same = [f for c, f in cuts if c is w] or [f for c, f in cuts
                                                     if abs((c[2] - c[0]) - (w[2] - w[0])) < 0.08 * (w[2] - w[0])
                                                     and abs((c[3] - c[1]) - (w[3] - w[1])) < 0.08 * (w[3] - w[1])]
            if same:
                y = int(round(w[1] + min(same) * (w[3] - w[1])))
                out[y:w[3] + 1, w[0]:w[2] + 1] = False
        out = ndi.binary_opening(out, iterations=2)
        return out if out.mean() > 0.005 else None

    def inner(self, im, m):
        b = bbox(m)
        w, h = b[2] - b[0], b[3] - b[1]
        pts = [[[float(b[0] + w * fx), float(b[1] + h * fy)]] for fy in (0.3, 0.5, 0.7) for fx in (0.3, 0.5, 0.7)]
        si = self.sp(images=im, input_points=[pts], input_labels=[[[1]] * len(pts)], return_tensors="pt").to(self.dev)
        with torch.inference_mode():
            so = self.sm(**si, multimask_output=True)
        ms = self.sp.post_process_masks(so.pred_masks.float().cpu(), si["original_sizes"].cpu())[0]
        out = []
        for q in range(ms.shape[0]):
            for k in range(ms.shape[1]):
                if float(so.iou_scores[0, q, k]) < 0.80:
                    continue
                r = ms[q, k].numpy() > 0
                a = r.sum()
                if a < 0.08 * m.sum() or a > 0.85 * m.sum() or (r & m).sum() < 0.9 * a:
                    continue
                c = bbox(r)
                inset = [(c[0] - b[0]) / w, (c[1] - b[1]) / h, (b[2] - c[2]) / w, (b[3] - c[3]) / h]
                if sum(v > 0.03 for v in inset) < 3:
                    continue
                t = tidy(r, c, r.shape)
                if t is not None:
                    out.append(t)
        return out


def bars(pane, L):
    """thin straight bands crossing a pane that are lighter or darker than both
    sides (a curtain edge differs on one side only)"""
    ys, xs = np.nonzero(pane)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    out = np.zeros_like(pane)
    for axis in (0, 1):
        sub = L[y0:y1, x0:x1] if axis == 0 else L[y0:y1, x0:x1].T
        msk = pane[y0:y1, x0:x1] if axis == 0 else pane[y0:y1, x0:x1].T
        n = sub.shape[0]
        k = max(2, round(0.025 * n))
        if n < 4 * k:
            continue
        sm = ndi.uniform_filter1d(sub, 3, axis=0)
        a, b, c = sm[:-2 * k], sm[k:-k], sm[2 * k:]
        d = b - (a + c) / 2
        sym = np.abs(a - c) < 0.5 * np.abs(d)
        m = msk[k:-k]
        cnt = m.sum(1).clip(min=1)
        frac = np.maximum(((d > 0.05) & sym & m).sum(1), ((d < -0.05) & sym & m).sum(1)) / cnt
        rows = np.zeros(n, bool)
        rows[k:-k] = frac > (0.70 if axis == 0 else 0.90)  # curtains hang vertically
        lab, cnt_b = ndi.label(rows)
        if cnt_b > 3:
            continue  # many parallel bands: blinds or shutters behind the glass, not sash bars
        for i in range(1, cnt_b + 1):
            idx = np.nonzero(lab == i)[0]
            if len(idx) <= 0.10 * n:
                lo, hi = max(0, idx[0] - 1), min(n, idx[-1] + 2)
                if axis == 0:
                    out[y0 + lo:y0 + hi, x0:x1] = True
                else:
                    out[y0:y1, x0 + lo:x0 + hi] = True
    return out & pane


def bbox(m):
    ys, xs = np.nonzero(m.any(1))[0], np.nonzero(m.any(0))[0]
    return (xs[0], ys[0], xs[-1] + 1, ys[-1] + 1)


def dedupe(dets, thr=0.85):
    out = []
    for b, s in sorted(dets, key=lambda d: -d[1]):
        if all(iou(b, o) < thr for o, _ in out):
            out.append((b, s))
    return out[:40]


def select(cands, glass, dglass=None):
    """-> [(mask, found panes?)]. Panes win over the window around them; parts of
    one pane (a blind, a reflection) give way to the whole pane."""
    c = []
    for m, s in sorted(cands, key=lambda q: -q[1]):
        a = int(m.sum())
        if a < 0.0008 * m.size or a > 0.92 * m.size or float(glass[m].mean()) < 0.25 \
                or (dglass is not None and float(dglass[m].mean()) < 0.15):  # DMS: clearly not glass
            continue
        if any((m & o).sum() / (m | o).sum() > 0.80 for o, _ in c):
            continue
        c.append((m, a))
    c.sort(key=lambda q: q[1])
    kept = []  # (mask, has been compared with panes inside)
    for m, a in c:  # small to large
        kids = [k for k in kept if (k[0] & m).sum() > 0.85 * k[0].sum()]
        if kids:
            cover = np.logical_or.reduce([k[0] for k in kids])
            frac = (cover & m).sum() / a
            b, u = bbox(m), bbox(cover)
            w, h = b[2] - b[0], b[3] - b[1]
            flush = sum((abs(u[0] - b[0]) < 0.03 * w, abs(u[2] - b[2]) < 0.03 * w,
                         abs(u[1] - b[1]) < 0.03 * h, abs(u[3] - b[3]) < 0.03 * h))
            if flush >= 3 and len(kids) <= 2 and frac < 0.88:
                pass                  # children are parts of this same pane
            elif frac >= 0.18:
                for q, k in enumerate(kept):
                    if any(k is z for z in kids):
                        kept[q] = (k[0], True)
                continue              # window frame around its panes
            kept = [k for k in kept if not any(k is z for z in kids)]
        kept.append((m, False))
    return kept


SAM3 = MODELS / "sam3"


def sam3_available() -> bool:
    return (SAM3 / "model.safetensors").exists()


class Sam3Panes(PaneFinder):
    """SAM 3 (Meta, text-prompted instance segmentation): finds every pane by
    itself, so no detector, zooming or frame cutting is needed. Each pane is
    hole-filled (reflections, shop lettering) and squared off; panes that are
    really carved panels or sit behind a railing are removed."""

    PANES = ("window pane", "glass")
    NOT = ("decorative wall panel", "balcony railing")

    def __init__(self, dev, seg, dms=None):
        from transformers import Sam3Model, Sam3Processor
        self.dev, self.seg, self.dms = dev, seg, dms
        self.proc = Sam3Processor.from_pretrained(str(SAM3))
        self.model = Sam3Model.from_pretrained(str(SAM3), torch_dtype=torch.bfloat16).to(dev).eval()
        self.cache = {}

    def instances(self, im, text, thr=0.4):
        inp = self.proc(images=im, text=text, return_tensors="pt").to(self.dev)
        inp["pixel_values"] = inp["pixel_values"].to(torch.bfloat16)
        with torch.inference_mode():
            out = self.model(**inp)
        r = self.proc.post_process_instance_segmentation(out, threshold=thr, mask_threshold=0.5,
                                                         target_sizes=inp.get("original_sizes").tolist())[0]
        return [m > 0 for m in r["masks"].cpu().numpy()]

    def __call__(self, x):
        t = F.interpolate(x.float(), size=(WORK, WORK), mode="bicubic", antialias=True, align_corners=False).clamp(0, 1)
        im = Image.fromarray((t[0].permute(1, 2, 0) * 255).byte().cpu().numpy())
        panes = [m for p in self.PANES for m in self.instances(im, p)]
        if not panes:
            return None
        no = [m for p in self.NOT for m in self.instances(im, p, 0.45)]
        out = np.zeros((WORK, WORK), bool)
        for m in panes:
            if m.sum() < 0.0008 * m.size or m.sum() > 0.92 * m.size:
                continue
            if any((m & q).sum() > 0.5 * m.sum() for q in no):
                continue  # a carved panel, or the railing in front of the glass
            m = ndi.binary_fill_holes(m)
            r = tidy(m, bbox(m), m.shape)
            out |= r if r is not None else m
        for q in no:  # railings cover the glass behind them
            out &= ~q
        out = ndi.binary_opening(out, iterations=1)
        return out if out.mean() > 0.005 else None

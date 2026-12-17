"""Rockstar's collision surface type per texture.

  python -I surface_scan.py <GTA SA folder> <out csv>

Reads gta3.img / gta_int.img (DFF + COL, read-only) and data\\surfinfo.dat. For
every map model, points sampled on the textured triangles are matched to the
collision face they lie on (parallel, close, inside); each texture collects
area-weighted votes for that face's surface type.

CSV: texture, models, area, coverage, level (share of area within ~53 deg of horizontal), top surface, share, all votes.
"""
import csv
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

MAX_DIST = 0.30      # metres between render surface and collision face
MIN_DOT = 0.90       # |normal . normal|
INSIDE = 0.03        # barycentric tolerance
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def img_entries(path):
    with open(path, "rb") as f:
        magic, n = struct.unpack("<4sI", f.read(8))
        assert magic == b"VER2", path
        d = f.read(n * 32)
    for i in range(n):
        off, size, _, name = struct.unpack_from("<IHH24s", d, i * 32)
        yield name.split(b"\0")[0].decode("latin1").lower(), off * 2048, size * 2048


# ---------------------------------------------------------------- COL
def box_tris(lo, hi):
    c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], np.float32)
    quads = [(0, 1, 3, 2), (4, 5, 7, 6), (0, 1, 5, 4), (2, 3, 7, 6), (0, 2, 6, 4), (1, 3, 7, 5)]
    return np.array([c[[q[0], q[1], q[2]]] for q in quads] + [c[[q[0], q[2], q[3]]] for q in quads], np.float32)


def parse_cols(b):
    """-> name, (N,3,3) triangles, (N,) surface ids"""
    p = 0
    while p + 32 <= len(b):
        magic, size = b[p:p + 4], struct.unpack_from("<I", b, p + 4)[0]
        if magic not in (b"COLL", b"COL2", b"COL3", b"COL4"):
            break
        name = b[p + 8:p + 30].split(b"\0")[0].decode("latin1").lower()
        tris, surf = [], []
        q = p + 72
        if magic == b"COLL":
            n, = struct.unpack_from("<I", b, q)
            q += 4 + n * 20
            n, = struct.unpack_from("<I", b, q)
            q += 4
            n, = struct.unpack_from("<I", b, q)
            q += 4
            boxes, boff = n, q
            q += n * 28
            nv, = struct.unpack_from("<I", b, q)
            v = np.frombuffer(b, "<f4", nv * 3, q + 4).reshape(-1, 3)
            q += 4 + nv * 12
            nf, = struct.unpack_from("<I", b, q)
            if nf:
                f = np.frombuffer(b, np.dtype([("i", "<u4", 3), ("m", "u1"), ("r", "u1", 3)]), nf, q + 4)
                tris.append(v[f["i"]])
                surf.append(f["m"])
        else:
            ns, boxes, nf, _, _, _, _, boff, _, voff, foff = struct.unpack_from("<HHHBBIIIIII", b, q)
            base = p + 4
            boff += base
            if nf:
                f = np.frombuffer(b, np.dtype([("i", "<u2", 3), ("m", "u1"), ("l", "u1")]), nf, base + foff)
                v = np.frombuffer(b, "<i2", (int(f["i"].max()) + 1) * 3, base + voff).reshape(-1, 3) / np.float32(128)
                tris.append(v[f["i"]].astype(np.float32))
                surf.append(f["m"])
        for k in range(boxes):
            vals = struct.unpack_from("<6fB", b, boff + k * 28)
            tris.append(box_tris(vals[:3], vals[3:6]))
            surf.append(np.full(12, vals[6], np.uint8))
        if tris:
            yield name, np.concatenate(tris), np.concatenate(surf)
        p += size + 8


# ---------------------------------------------------------------- DFF
def chunks(b, p, end):
    while p + 12 <= end:
        t, s, v = struct.unpack_from("<III", b, p)
        if t == 0 or p + 12 + s > end:
            return
        yield t, p + 12, p + 12 + s, v
        p += 12 + s


def version(v):
    return ((v >> 14 & 0x3FF00) + 0x30000 | (v >> 16 & 0x3F)) if v & 0xFFFF0000 else v << 8


def material_list(b, s, e):
    names, idx = [], []
    for t, cs, ce, _ in chunks(b, s, e):
        if t == 1:
            n, = struct.unpack_from("<I", b, cs)
            idx = list(struct.unpack_from(f"<{n}i", b, cs + 4))
        elif t == 7:
            tex = ""
            for t2, s2, e2, _ in chunks(b, cs, ce):
                if t2 == 6:
                    for t3, s3, e3, _ in chunks(b, s2, e2):
                        if t3 == 2:
                            tex = b[s3:e3].split(b"\0")[0].decode("latin1").lower()
                            break
            names.append(tex)
    out, k = [], 0
    for i in idx:
        if i < 0:
            out.append(names[k] if k < len(names) else "")
            k += 1
        else:
            out.append(out[i] if i < len(out) else "")
    return out


def parse_dff(b):
    """-> list of (triangles (N,3,3), texture index per triangle, texture names)"""
    res = []
    for t, s, e, _ in chunks(b, 0, len(b)):
        if t != 0x10:
            continue
        for t1, s1, e1, _ in chunks(b, s, e):
            if t1 != 0x1A:
                continue
            for t2, s2, e2, _ in chunks(b, s1, e1):
                if t2 != 0x0F:
                    continue
                geo = mats = None
                for t3, s3, e3, v3 in chunks(b, s2, e2):
                    if t3 == 1 and geo is None:
                        fl, nt, nv, _ = struct.unpack_from("<IIII", b, s3)
                        if fl & 0x01000000:
                            break
                        q = s3 + 16 + (12 if version(v3) < 0x34000 else 0)
                        if fl & 8:
                            q += nv * 4
                        uv = (fl >> 16) & 0xFF or (2 if fl & 0x80 else 1 if fl & 4 else 0)
                        q += uv * nv * 8
                        f = np.frombuffer(b, "<u2", nt * 4, q).reshape(-1, 4)
                        q += nt * 8 + 24
                        v = np.frombuffer(b, "<f4", nv * 3, q).reshape(-1, 3)
                        geo = (v[f[:, [1, 0, 3]]], f[:, 2])
                    elif t3 == 8:
                        mats = material_list(b, s3, e3)
                if geo is not None and mats:
                    res.append((geo[0], geo[1], mats))
        break
    return res


# ---------------------------------------------------------------- matching
def unit_normals(t):
    n = torch.linalg.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    l = n.norm(dim=1)
    return n / l.clamp(min=1e-9)[:, None], l / 2


BARY = torch.tensor([[1, 1, 1], [4, 1, 1], [1, 4, 1], [1, 1, 4]], dtype=torch.float32)
BARY = (BARY / BARY.sum(1, keepdim=True)).to(DEV)


def match(rt, ct):
    """rt (N,3,3), ct (M,3,3) -> per sample (N*4) collision index or -1, sample weight"""
    rn, ra = unit_normals(rt)
    cn, ca = unit_normals(ct)
    cn = torch.where(ca[:, None] > 1e-6, cn, torch.zeros_like(cn))
    pts = torch.einsum("sb,nbc->nsc", BARY, rt).reshape(-1, 3)
    pn = rn.repeat_interleave(4, 0)
    w = (ra / 4).repeat_interleave(4)
    e0, e1 = ct[:, 1] - ct[:, 0], ct[:, 2] - ct[:, 0]
    d00, d01, d11 = (e0 * e0).sum(1), (e0 * e1).sum(1), (e1 * e1).sum(1)
    den = (d00 * d11 - d01 * d01).clamp(min=1e-12)
    out = []
    step = max(1, 8_000_000 // max(1, len(ct)))
    for i in range(0, len(pts), step):
        p, n = pts[i:i + step], pn[i:i + step]
        r = p[:, None] - ct[None, :, 0]
        dist = (r * cn[None]).sum(2).abs()
        a, b = (r * e0[None]).sum(2), (r * e1[None]).sum(2)
        u, v = (d11 * a - d01 * b) / den, (d00 * b - d01 * a) / den
        ok = (dist < MAX_DIST) & ((n @ cn.T).abs() > MIN_DOT) & (u > -INSIDE) & (v > -INSIDE) & (u + v < 1 + INSIDE)
        dist = torch.where(ok, dist, torch.full_like(dist, 1e9))
        dm, k = dist.min(1)
        out.append(torch.where(dm < 1e8, k, torch.full_like(k, -1)))
    return torch.cat(out), w


def surface_names(p):
    return [l.split()[0] for l in p.read_text("latin1").splitlines() if l.strip() and not l.lstrip().startswith("#")]


def main():
    game, out = Path(sys.argv[1]), Path(sys.argv[2])
    names = surface_names(game / "data" / "surfinfo.dat")
    imgs = [game / "models" / n for n in ("gta3.img", "gta_int.img")]
    cols, bad = {}, Counter()
    for ip in imgs:
        with open(ip, "rb") as f:
            for n, off, size in img_entries(ip):
                if n.endswith(".col"):
                    f.seek(off)
                    for cn, t, s in parse_cols(f.read(size)):
                        cols[cn] = (t, s)
    print(f"{len(names)} surfaces, {len(cols)} collision models", flush=True)
    votes, area, models, flat = defaultdict(Counter), Counter(), defaultdict(set), Counter()
    nm = 0
    for ip in imgs:
        with open(ip, "rb") as f:
            for n, off, size in img_entries(ip):
                stem = n[:-4]
                if not n.endswith(".dff") or stem not in cols:
                    continue
                f.seek(off)
                try:
                    geos = parse_dff(f.read(size))
                except Exception as ex:  # noqa: BLE001
                    bad[type(ex).__name__] += 1
                    continue
                ct, cs = cols[stem]
                ct = torch.from_numpy(np.ascontiguousarray(ct)).to(DEV)
                nm += 1
                for rt, mi, mats in geos:
                    if not len(rt):
                        continue
                    k, w = match(torch.from_numpy(np.ascontiguousarray(rt)).to(DEV), ct)
                    k, w = k.cpu().numpy(), w.cpu().numpy()
                    m4 = np.repeat(mi, 4)
                    nrm = np.cross(rt[:, 1] - rt[:, 0], rt[:, 2] - rt[:, 0])
                    level = np.repeat(np.abs(nrm[:, 2]) > 0.6 * np.linalg.norm(nrm, axis=1), 4)
                    sid = np.where(k >= 0, cs[np.maximum(k, 0)].astype(int), -1)
                    for (m, s) in np.unique(np.stack([m4.astype(int), sid], 1), axis=0):
                        tex = mats[m] if m < len(mats) else ""
                        if not tex:
                            continue
                        a = float(w[(m4 == m) & (sid == s)].sum())
                        area[tex] += a
                        flat[tex] += float(w[(m4 == m) & (sid == s) & level].sum())
                        models[tex].add(stem)
                        if s >= 0:
                            votes[tex][int(s)] += a
                if nm % 2000 == 0:
                    print(nm, "models", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["texture", "models", "area", "coverage", "level", "surface", "share", "votes"])
        for tex in sorted(area):
            v, tot = votes[tex], sum(votes[tex].values())
            top = v.most_common()
            sn = lambda s: names[s] if s < len(names) else f"#{s}"
            wr.writerow([tex, len(models[tex]), f"{area[tex]:.1f}", f"{tot / max(area[tex], 1e-9):.2f}",
                         f"{flat[tex] / max(area[tex], 1e-9):.2f}",
                         sn(top[0][0]) if top else "", f"{top[0][1] / tot:.2f}" if tot else "",
                         " ".join(f"{sn(s)}:{a / tot:.2f}" for s, a in top[:6]) if tot else ""])
    print(f"done: {nm} models, {len(area)} textures, {sum(1 for t in area if votes[t])} with votes; errors {dict(bad)}")


if __name__ == "__main__":
    main()

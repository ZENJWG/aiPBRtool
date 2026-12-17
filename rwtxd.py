"""
Minimal RenderWare TXD (GTA SA, PC / D3D9 platform 9) reader and writer.

Reader: decodes mip 0 of DXT1/DXT3/DXT5, A8R8G8B8, X8R8G8B8, R5G6B5,
A1R5G5B5, A4R4G4B4 and 8/4-bit palettised textures to PIL RGBA images.
Writer: writes DXT1 / DXT5 textures (all mip levels) from DDS files, with the
same header values the SA Proper Shaders _ps TXDs use (RW 0x1803FFFF,
filter 6, wrap/wrap, raster 0x8200/0x8300 + mip flag, flags 8/9).
"""
from __future__ import annotations

import io
import struct
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

RW_VERSION = 0x1803FFFF
CH_STRUCT, CH_EXT, CH_TEXNATIVE, CH_TXD = 0x01, 0x03, 0x15, 0x16
RASTER_MIPMAP = 0x8000
RASTER_PAL8, RASTER_PAL4 = 0x2000, 0x4000
NAME_MAX = 31


@dataclass
class TxdTexture:
    name: str
    mask: str
    width: int
    height: int
    fmt: bytes          # FourCC or D3DFORMAT as 4 bytes
    raster: int
    depth: int
    levels: int
    flags: int
    filt: int
    addr: int
    data: bytes          # mip 0 pixel data
    palette: bytes | None = None

    def image(self) -> Image.Image:
        return decode(self)


def _chunks(buf: bytes, off: int, end: int):
    while off + 12 <= end:
        t, s, v = struct.unpack_from("<III", buf, off)
        yield t, off + 12, s, v
        off += 12 + s


def read_txd(path: str | Path) -> list[TxdTexture]:
    buf = Path(path).read_bytes()
    out: list[TxdTexture] = []
    for t, o, s, _ in _chunks(buf, 0, len(buf)):
        if t != CH_TXD:
            continue
        for t2, o2, s2, _ in _chunks(buf, o, o + s):
            if t2 != CH_TEXNATIVE:
                continue
            _, o3, _, _ = next(_chunks(buf, o2, o2 + s2))
            plat, filt, addr = struct.unpack_from("<IBB", buf, o3)
            if plat != 9:
                raise ValueError(f"{path}: platform {plat} is not PC/D3D9")
            name = buf[o3 + 8:o3 + 40].split(b"\0")[0].decode("latin1")
            mask = buf[o3 + 40:o3 + 72].split(b"\0")[0].decode("latin1")
            raster, d3dfmt = struct.unpack_from("<II", buf, o3 + 72)
            w, h, depth, levels, _rtype, flags = struct.unpack_from("<HHBBBB", buf, o3 + 80)
            p = o3 + 88
            pal = None
            if raster & RASTER_PAL8:
                pal, p = buf[p:p + 1024], p + 1024
            elif raster & RASTER_PAL4:
                pal, p = buf[p:p + 64], p + 64
            size = struct.unpack_from("<I", buf, p)[0]
            out.append(TxdTexture(name, mask, w, h, struct.pack("<I", d3dfmt), raster, depth,
                                  levels, flags, filt, addr, buf[p + 4:p + 4 + size], pal))
    return out


def _dds_header(fourcc: bytes, w: int, h: int, linear: int, mips: int = 1) -> bytes:
    return struct.pack("<4sIIIIIII44sII4sIIIIIIIIII", b"DDS ", 124, 0x1007 | 0x80000 | 0x20000, h, w,
                       linear, 0, mips, b"\0" * 44, 32, 0x4, fourcc, 0, 0, 0, 0, 0,
                       0x1000 | 0x400000 | 0x8, 0, 0, 0, 0)


def _unpack16(data: bytes, w: int, h: int, kind: str) -> Image.Image:
    import numpy as np
    v = np.frombuffer(data[:w * h * 2], dtype="<u2").reshape(h, w).astype(np.uint32)
    if kind == "565":
        r, g, b, a = (v >> 11) & 31, (v >> 5) & 63, v & 31, np.full_like(v, 255)
        r, g, b = r * 255 // 31, g * 255 // 63, b * 255 // 31
    elif kind == "1555":
        a, r, g, b = (v >> 15) * 255, ((v >> 10) & 31) * 255 // 31, ((v >> 5) & 31) * 255 // 31, (v & 31) * 255 // 31
    else:  # 4444
        a, r, g, b = ((v >> 12) & 15) * 17, ((v >> 8) & 15) * 17, ((v >> 4) & 15) * 17, (v & 15) * 17
    return Image.fromarray(np.dstack([r, g, b, a]).astype(np.uint8), "RGBA")


def decode(t: TxdTexture) -> Image.Image:
    w, h, f = t.width, t.height, t.fmt
    if f in (b"DXT1", b"DXT3", b"DXT5"):
        return Image.open(io.BytesIO(_dds_header(f, w, h, len(t.data)) + t.data)).convert("RGBA")
    code = struct.unpack("<I", f)[0]
    if t.palette is not None:
        pal = Image.frombytes("RGBA", (len(t.palette) // 4, 1), t.palette)
        if t.raster & RASTER_PAL4:
            idx = bytearray()
            for byte in t.data[:(w * h + 1) // 2]:
                idx += bytes((byte & 15, byte >> 4))
            idx = bytes(idx[:w * h])
        else:
            idx = t.data[:w * h]
        cols = list(pal.getdata())
        img = Image.new("RGBA", (w, h))
        img.putdata([cols[i] for i in idx])
        return img
    if code in (0x15, 0x16):  # A8R8G8B8 / X8R8G8B8
        img = Image.frombytes("RGBA", (w, h), t.data[:w * h * 4], "raw", "BGRA")
        if code == 0x16:
            img.putalpha(255)
        return img
    if code == 0x14:  # R8G8B8
        return Image.frombytes("RGB", (w, h), t.data[:w * h * 3], "raw", "BGR").convert("RGBA")
    if code == 0x17:
        return _unpack16(t.data, w, h, "565")
    if code in (0x18, 0x19):
        return _unpack16(t.data, w, h, "1555")
    if code == 0x1A:
        return _unpack16(t.data, w, h, "4444")
    raise ValueError(f"unsupported texture format {f!r} ({t.name})")


# ------------------------------------------------------------------- writing
@dataclass
class DdsTexture:
    name: str
    fourcc: bytes     # b"DXT1" or b"DXT5"
    width: int
    height: int
    levels: list[bytes]


def read_dds(path: str | Path, name: str) -> DdsTexture:
    b = Path(path).read_bytes()
    if b[:4] != b"DDS ":
        raise ValueError(f"{path}: not a DDS file")
    h, w = struct.unpack_from("<II", b, 12)
    mips = max(1, struct.unpack_from("<I", b, 28)[0])
    fourcc = b[84:88]
    if fourcc not in (b"DXT1", b"DXT5"):
        raise ValueError(f"{path}: {fourcc!r} not DXT1/DXT5 (write with -f BC1_UNORM/BC3_UNORM, no -dx10)")
    blk = 8 if fourcc == b"DXT1" else 16
    off, lv, cw, chh = 128, [], w, h
    for _ in range(mips):
        size = max(1, (cw + 3) // 4) * max(1, (chh + 3) // 4) * blk
        lv.append(b[off:off + size])
        off += size
        cw, chh = max(1, cw // 2), max(1, chh // 2)
    return DdsTexture(name, fourcc, w, h, lv)


def _chunk(kind: int, payload: bytes) -> bytes:
    return struct.pack("<III", kind, len(payload), RW_VERSION) + payload


def _native(t: DdsTexture) -> bytes:
    if len(t.name) > NAME_MAX:
        raise ValueError(f"texture name '{t.name}' longer than {NAME_MAX} chars")
    alpha = t.fourcc == b"DXT5"
    raster = (0x0300 if alpha else 0x0200) | (RASTER_MIPMAP if len(t.levels) > 1 else 0)
    flags = 0x8 | (0x1 if alpha else 0)
    s = struct.pack("<IBBH32s32sI4sHHBBBB", 9, 6, 0x11, 0,
                    t.name.encode("latin1"), b"", raster, t.fourcc,
                    t.width, t.height, 16, len(t.levels), 4, flags)
    for lv in t.levels:
        s += struct.pack("<I", len(lv)) + lv
    return _chunk(CH_TEXNATIVE, _chunk(CH_STRUCT, s) + _chunk(CH_EXT, b""))


def write_txd(path: str | Path, textures: list[DdsTexture]) -> None:
    body = _chunk(CH_STRUCT, struct.pack("<HH", len(textures), 2))
    body += b"".join(_native(t) for t in textures)
    body += _chunk(CH_EXT, b"")
    Path(path).write_bytes(_chunk(CH_TXD, body))

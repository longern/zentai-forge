"""Serialize the audited reference chart and the two grades into ZFSEW2."""

import gzip
import json
import struct
from pathlib import Path

import numpy as np
from fem import F, names
from grade import px, s0, y0


def topology(f):
    code = 2166136261
    for v in f.ravel():
        code = ((code ^ int(v)) * 16777619) & 0xFFFFFFFF
    return code


def label(s):
    return "ZF-Atlas-6" if "heel-L" in s.net["titles"] else "ZF-Atlas-6-straight"


def serialize(s, y, xy, balanced, file, scale):
    fid, origin, bary = s.mesh.project(y)
    # The binding stores only a displacement relative to an interpolated
    # vertex of the user's body. No reference design or texture is embedded.
    delta = y - origin
    pairs = s.net["pairs"]
    ids = s.net["ids"]
    runs = [dict(key=str(k), count=int((ids == i).sum())) for i, k in enumerate(s.net["titles"])]
    info = dict(
        id=label(s),
        paperNodes=len(s.w),
        sewnNodes=int(s.n),
        faces=len(s.t),
        runs=runs,
        panels=names,
        mmPerPixel=float(scale),
        topology=topology(F),
    )
    header = json.dumps(info, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    out = bytearray(b"ZFSEW2  ") + struct.pack("<I", len(header)) + header
    for field, fmt in (
        (s.uv, "f"),
        (xy, "f"),
        (balanced, "f"),
        (delta, "f"),
        (np.c_[fid, bary[:, 1:]], "f"),
        (s.ft, "H"),
        (s.w, "H"),
        (pairs, "H"),
        (s.panel, "B"),
    ):
        out.extend(np.asarray(field, dtype="<" + fmt).tobytes())
    block = gzip.compress(bytes(out), compresslevel=9, mtime=0)
    Path(file).write_bytes(block)
    print(file, len(block), len(out), info["topology"])


if __name__ == "__main__":
    balanced = np.load("balanced.npy")
    serialize(s0, y0, np.load("joint6.npy"), balanced, label(s0) + ".zfsew", px)

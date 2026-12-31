"""Rebuild the two spherical coordinate arrays for a fixed garment topology.

Run from the project root with the sewing environment and Node >= 22.
Only the resulting .zfmap is used by the browser.
"""

import argparse
import gzip
import struct
import subprocess
import sys
from ctypes import CDLL
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from couple import optimize, untangle
from sphere import det3, dot, sphere

HERE = Path(__file__).resolve().parent
CUTS = HERE.parents[2] / "public" / "cuts"
sys.path.insert(0, str(HERE.parent))
from block import decode
from verify import Shell, build_native


def topology(faces):
    code = 2166136261
    for i in faces.ravel().tolist():
        code = ((code ^ i) * 16777619) & 0xFFFFFFFF
    return code


def geometry(tmp, block):
    subprocess.run(
        ["node", "--experimental-strip-types", str(HERE / "reference.mjs")], check=True, cwd=tmp
    )
    pts = np.fromfile(tmp / "positions.bin", "<f4").reshape(-1, 3).astype(float) * 1000
    index = np.fromfile(tmp / "index.bin", "<u2").reshape(-1, 3)
    weld = np.fromfile(tmp / "weld.bin", "<u2").astype(int)
    body = np.empty((weld.max() + 1, 3))
    body[weld] = pts
    t = weld[index]
    if topology(t) != block["header"]["topology"]:
        raise ValueError("body topology mismatch")
    h = block["paperToSewn"][block["index"]].reshape(-1, 3).astype(int)
    p = block["triangleAndWeights"].reshape(-1, 3)
    w = np.c_[1 - p[:, 1] - p[:, 2], p[:, 1:]]
    shell = np.einsum("ij,ijk->ik", w, body[t[p[:, 0].astype(int)]]) + block["offsetXYZ"].reshape(
        -1, 3
    )
    for x, f in [(body, t), (shell, h)]:
        a, b = f.ravel(), np.roll(f, 1, axis=1).ravel()
        ids = a * len(x) + b
        if (
            len(f) != 2 * len(x) - 4
            or len(np.unique(ids)) != len(ids)
            or not np.isin(ids, b * len(x) + a).all()
        ):
            raise ValueError("expected a closed oriented sphere")
    return body, t, shell, h


def audit(u, t):
    a, b, c = u[t].transpose(1, 0, 2)
    d = det3(u, t)
    w = 1 + dot(a, b) + dot(b, c) + dot(c, a)
    if not np.all((d > 0) & (w > 0)) or not abs(2 * np.arctan2(d, w).sum() - 4 * np.pi) < 1e-8:
        raise ValueError("oriented cover is not one-to-one")


def generate(folder, block):
    def compile_lib(name, flags):
        path = folder / (name + ".so")
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++17",
                "-fPIC",
                "-shared",
                *flags,
                str(HERE / (name + ".cpp")),
                "-o",
                str(path),
            ],
            check=True,
        )
        return CDLL(str(path))

    relax = compile_lib("relax", [])
    loss = compile_lib("loss", ["-ffast-math", "-march=native"])
    x, t, y, h = geometry(folder, block)
    lib = build_native(folder, motion=False)
    body = Shell(lib, x, t)
    garment = Shell(lib, y, h)
    i, _, wx = garment.nearest(x)
    j, _, wy = body.nearest(y)
    hits = h[i], wx, t[j], wy
    u = sphere(x, t, relax, loss)
    z = untangle(x, t, y, h, u, hits)
    u, z = optimize(x, t, y, h, u, z, hits, loss)
    audit(u, t)
    audit(z, h)
    header = struct.pack(
        "<8s6I",
        b"ZFMAP2  ",
        len(x),
        len(y),
        topology(t),
        topology(h),
        topology(block["triangleAndWeights"].astype("<f4").view("<u4")),
        topology(block["offsetXYZ"].astype("<f4").view("<u4")),
    )
    payload = header + np.vstack([u, z]).astype("<f8").tobytes()
    return gzip.compress(payload, compresslevel=9, mtime=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--block", type=Path, default=CUTS / "ZF-Atlas-6.zfsew")
    parser.add_argument("--out", type=Path, default=CUTS / "ZF-Atlas-6.zfmap")
    args = parser.parse_args()
    with TemporaryDirectory() as work:
        result = generate(Path(work), decode(args.block))
    args.out.write_bytes(result)
    print(args.out, len(result), "bytes")

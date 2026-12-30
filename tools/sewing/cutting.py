"""Independently check an exported allowance, optional 254 ppi lab PNG included.

Use the mesh boundary, both orientations of segment-to-segment distance
and planar crossings. Neither the simulation nor the print atlas is changed.
The raster test samples paths and streams the actual file at native resolution.
"""

import argparse
import json
from pathlib import Path
import struct
import zlib

import numpy as np
from matplotlib.path import Path as Region

from envelope import boundary, gaps
from verify import near, norm, planar_audit, require


def edges(ids):
    return np.column_stack([ids, np.roll(ids, -1)])


def ordered(t):
    return sorted(tuple(sorted(e)) for e in t)


def distances(points, polygon):
    u = polygon
    v = np.roll(u, -1, 0) - u
    square = (v * v).sum(1)
    require(square.min() > 0.0, "zero boundary segment")
    out = []
    for part in np.array_split(points, 1 + len(points) // 96):
        r = part[:, None, :] - u
        t = np.clip((r * v).sum(2) / square, 0.0, 1.0)
        out.extend(norm(r - v * t[:, :, None]).min(1))
    return np.array(out)


def audit(data):
    cut, p = data["cutting"], data["paper"]
    require(
        cut["units"] == "mm"
        and cut["productionReady"] is False
        and cut["problems"] == [],
        "unresolved layout",
    )
    frame = np.array(cut["sheetMm"])
    near(
        frame,
        np.array([1200, 1600]) * data["report"]["mmPerPixel"],
        "changed trial size",
        1.0e-6,
    )
    w = cut["widthMm"]
    require(1.0 <= w <= 30.0, "unknown allowance")
    labels = p["panels"]
    require([c["name"] for c in cut["pieces"]] == labels, "missing or reordered panel")
    q = np.asarray(p["xy"], float).reshape(-1, 2)
    face = np.asarray(p["index"], int).reshape(-1, 3)
    marks = np.asarray(p["panelPerFace"])
    nets = []
    paths = []
    loops = []
    ids = []
    records = []
    for k, c in enumerate(cut["pieces"]):
        r = np.asarray(c["ids"])
        require(
            r.dtype.kind in "iu"
            and ordered(edges(r)) == ordered(boundary(face[marks == k], len(q))),
            "wrong stitch boundary",
        )
        net, poly, shift = [
            np.asarray(c[key], float) for key in ("net", "cut", "shift")
        ]
        require(
            np.array_equal(net, q[r])
            and poly.ndim == 2
            and poly.shape[1] == 2
            and len(poly) > 2
            and shift.shape == (2,)
            and np.isfinite(poly).all()
            and np.isfinite(shift).all(),
            "invalid allowance coordinates",
        )
        require(Region(poly).contains_points(net).all(), "stitch line outside cut")
        together = np.vstack([net, poly])
        check = planar_audit(
            np.vstack(
                [edges(np.arange(len(net))), edges(np.arange(len(net), len(together)))]
            ),
            together,
            np.zeros(len(together), int),
        )
        require(not any(check.values()), "stitch and cut cross")
        spacing = distances(net, poly)
        minimum = float(min(spacing.min(), distances(poly, net).min()))
        require(w <= minimum < w + 0.03, "wrong minimum clearance")
        near(minimum, c["minimumMm"], "minimum width", 1.0e-6)
        extra = np.flatnonzero(spacing > w + 1)
        require(
            [item["id"] for item in c["extra"]] == r[extra].tolist(),
            "missing trim marks",
        )
        if len(extra):
            near(
                np.asarray([item["clearanceMm"] for item in c["extra"]]),
                spacing[extra],
                "trim distances",
                1.0e-6,
            )
        records.append(
            dict(panel=c["name"], minimumMm=minimum, trimStations=len(extra))
        )
        start = sum(len(y) for y in paths)
        loops.append(edges(np.arange(len(poly)) + start))
        ids.extend([k] * len(poly))
        nets.append(net + shift)
        paths.append(poly + shift)
    x = np.vstack(paths)
    require(
        not any(planar_audit(np.vstack(loops), x, np.array(ids)).values()),
        "overlap after placement",
    )
    border = float(min(x.min(), (frame - x).min()))
    gap = gaps(x, loops, labels)[0]["gapMm"]
    clearance = min(c["minimumMm"] for c in records)
    require(gap >= 1.999 and border >= 1.999, "insufficient cutting clearance")
    for key, value in [
        ("gapMm", gap),
        ("borderMm", border),
        ("clearanceMm", clearance),
    ]:
        near(cut[key], value, key, 1.0e-6)
    return (
        dict(
            pieces=records,
            minimumMm=clearance,
            borderMm=border,
            betweenMm=gap,
            productionReady=False,
        ),
        nets,
        paths,
    )


def chunks(f):
    require(f.read(8) == b"\x89PNG\r\n\x1a\n", "wrong PNG")
    while True:
        n, key = struct.unpack(">I4s", f.read(8))
        require(n < 32 * 1024**2, "oversized chunk")
        blob = f.read(n)
        require(
            len(blob) == n
            and zlib.crc32(blob, zlib.crc32(key)) == int.from_bytes(f.read(4), "big"),
            "CRC",
        )
        yield key, blob
        if key == b"IEND":
            require(n == 0 and not f.read(1), "trailing data")
            return


def bands(png, w, h):
    stride = w * 4 + 1
    z = zlib.decompressobj()
    buf = b""
    count = 0
    seen = False
    with Path(png).open("rb") as f:
        it = chunks(f)
        require(
            next(it) == (b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)),
            "incorrect image size",
        )
        for key, data in it:
            if key == b"pHYs":
                require(
                    data == struct.pack(">IIB", 10000, 10000, 1) and not seen,
                    "missing 254 ppi",
                )
                seen = True
            if key != b"IDAT":
                continue
            while data:
                buf += z.decompress(data, stride * 64)
                data = z.unconsumed_tail
                n = len(buf) // stride
                if not n:
                    continue
                count += n
                require(count <= h, "extra rows")
                rows = np.frombuffer(buf, np.uint8, count=n * stride).reshape(n, stride)
                require((rows[:, 0] == 1).all(), "expected native Sub filter")
                yield rows[:, 1:].reshape(n, w, 4).cumsum(1, dtype=np.uint8)
                buf = buf[n * stride :]
    require(
        seen and count == h and z.eof and not z.unused_data and not buf,
        "incomplete PNG",
    )


def sample(paths):
    a = np.vstack(paths)
    v = np.vstack([np.roll(p, -1, 0) - p for p in paths])
    count = np.ceil(norm(v) / 0.75).astype(int)
    t = (
        np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count) + 0.5
    ) / np.repeat(count, count)
    points = np.repeat(a, count, 0) + t[:, None] * np.repeat(v, count, 0)
    return points[points[:, 1].argsort()] * 10


def raster(png, frame, nets, paths):
    w, h = np.rint(np.array(frame) * 10).astype(int)
    points = [sample(nets), sample(paths)]
    # A 1 mm gap in the dashed sewing line can be 0.5 mm from ink.
    radius = [0.7, 0.25]
    seen = [np.zeros(len(q), bool) for q in points]
    row = 0
    for pixels in bands(png, w, h):
        for k, q in enumerate(points):
            dist = radius[k] * 10
            lo, hi = np.searchsorted(q[:, 1], [row - dist, row + len(pixels) + dist])
            if lo == hi:
                continue
            a, b = q[lo:hi].T
            offsets = np.arange(-int(np.ceil(dist)), int(np.ceil(dist)) + 1)
            x = a.astype(int)[:, None] + offsets
            y = b.astype(int)[:, None] + offsets
            dx = (x + 0.5 - a[:, None]) ** 2
            dy = (y + 0.5 - b[:, None]) ** 2
            i, j, l = np.nonzero(
                (dy[:, :, None] + dx[:, None, :] <= dist**2)
                & (y[:, :, None] >= row)
                & (y[:, :, None] < row + len(pixels))
            )
            v = pixels[y[i, j] - row, x[i, l]]
            match = (v[:, 3] > 120) & ((v[:, 2] < 120) if k else (v[:, 2] > 145))
            seen[k][lo + i[match]] = True
        row += len(pixels)
    for k, ok in enumerate(seen):
        require(ok.all(), f"unprinted path {k} at {np.count_nonzero(~ok)} samples")
    return dict(
        ppi=254,
        size=[int(w), int(h)],
        stitchSamples=len(points[0]),
        cutSamples=len(points[1]),
        toleranceMm=radius,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trial", type=Path)
    cli.add_argument("png", type=Path, nargs="?")
    a = cli.parse_args()
    data = json.loads(a.trial.read_text())
    report, net, cut = audit(data)
    if a.png:
        report["png"] = raster(a.png, data["cutting"]["sheetMm"], net, cut)
    print(json.dumps(report, indent=2))

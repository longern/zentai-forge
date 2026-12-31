"""Conservative local clearance for a seam allowance lying flat on either piece.

A geodesic strip of width w in a panel is contained in its Euclidean w-neighborhood.
Use a circumscribed polygon (32 sides, <0.03 mm excess at 6 mm). Clip this cover
against each material triangle and push it through the welded, piecewise-affine map.
The fold follows the existing membrane strain. The test does not model
stitch bulk, allowance twist, additional prestress or displacement in a shoe.
"""

from argparse import ArgumentParser
from itertools import pairwise
import json
from pathlib import Path
import numpy as np
from foot_path import crossings, low_edges
from route_audit import foot
from verify import require, norm, xyz, index


def clip(poly, axes, limits):
    """Line parts from poly inside the convex shape axes @ x <= limits."""
    h = poly @ axes.swapaxes(-1, -2) - limits[:, None, :] - 1.0e-8
    end = np.roll(h, -1, 1)
    den = h - end
    r = np.zeros_like(h)
    np.divide(h, den, out=r, where=den != 0.0)
    lo = np.maximum(np.where(den > 0, r, 0.0).max(2), 0.0)
    hi = np.minimum(np.where(den < 0, r, 1.0).min(2), 1.0)
    valid = (hi >= lo - 1.0e-11) & ~((h > 0) & (end > 0)).any(2)
    a = poly[valid]
    b = np.roll(poly, -1, 1)[valid]
    q = np.stack([lo[valid], hi[valid]], axis=-1)
    return np.where(valid)[0], a[:, None, :] + q[:, :, None] * (b - a)[:, None, :]


def strip(paper, surface, path, w, steps=32):
    """Edges of the union of clipped convex cells; interior edges harmless."""
    require(w > 0 and steps % 4 == 0 and steps >= 8, "invalid fold width or discretization")
    require(
        np.isfinite(path).all() and np.min(norm(np.diff(path, axis=0))) > 1.0e-6,
        "degenerate seam segment",
    )
    # Candidate material triangles, conservatively over the whole chart.
    lip = np.stack([path[:-1], path[1:]], axis=1)
    high, low = paper.max(1), paper.min(1)
    radius = w / np.cos(np.pi / steps) + 1.0e-7
    hit = (
        (low[:, None, :] <= lip.max(1) + radius) & (high[:, None, :] >= lip.min(1) - radius)
    ).all(2)
    faces, segments = np.where(hit)
    uv = paper[faces]
    ab = lip[segments]
    require(len(faces) > 0, "empty seam neighborhood")
    x = ab[:, 1] - ab[:, 0]
    x /= norm(x)[:, None]
    basis = np.stack([x, x[:, ::-1] * [-1.0, 1.0]], axis=1)
    r = 2.0 * np.pi / steps
    half = (np.arange(steps) + 0.5) * r
    bb = np.stack([np.cos(half), np.sin(half)], axis=-1) @ basis
    corners = np.where((np.cos(half) > 0)[None, :, None], ab[:, 1:2], ab[:, :1]) + bb * (
        w / np.cos(r / 2)
    )
    d = np.arange(steps) * r
    a = np.stack([np.cos(d), np.sin(d)], axis=-1) @ basis
    limit = (a @ ab.transpose(0, 2, 1)).max(2) + w
    ids0, line = clip(uv, a, limit)
    # Each edge of the bounding polygon also contributes to the clipped cell.
    side = np.roll(uv, -1, 1) - uv
    require((np.linalg.det(side[:, :2]) < 0).all(), "clockwise paper cells required")
    n = side[:, :, ::-1] * [-1.0, 1.0]
    n /= norm(n)[:, :, None]
    ids1, arc = clip(corners, n, (n * uv).sum(2))
    ids = np.r_[ids0, ids1]
    faces = faces[ids]
    uv = uv[ids]
    sv = surface[faces]
    xy = np.concatenate((line, arc))
    coeff = np.linalg.solve(uv[:, 1:] - uv[:, :1], sv[:, 1:] - sv[:, :1])
    return sv[:, :1] + (xy - uv[:, :1]) @ coeff, segments[ids]


def floor_grid(edges, start, stop):
    """Upper bound on the lowest point in a slab using a spanning edge."""
    z = edges[:, :, 2]
    marks = np.unique(np.r_[start, z[(z > start) & (z < stop)], stop])
    lo, hi = z.min(1), z.max(1)
    floor = []
    for a, b in pairwise(marks):
        through = (lo <= a) & (hi >= b)
        require(through.any(), "missing floor")
        q = crossings(edges[through], a, b)
        floor.append(q[:, :, 1].max(1).min())
    return marks, np.array(floor)


def bound_strip(lines, ids, grid):
    """Use all clipped edges. Only the union, not connectivity, is needed."""
    marks, floor = grid
    z = lines[:, :, 2]
    lo, hi = z.min(1), z.max(1)
    lower = 1.0e99
    where = station = None
    for j, (a, b) in enumerate(pairwise(marks)):
        take = (lo <= b) & (hi >= a)
        if not take.any():
            continue
        q = crossings(lines[take], a, b)
        i, k = np.unravel_index(q[:, :, 1].argmin(), q.shape[:2])
        value = q[i, k, 1] - floor[j]
        if value < lower:
            lower = value
            where = ids[take][i]
            station = q[i, k, 2]
    require(where is not None, "strip missing")
    return dict(
        lowerMm=float(max(0.0, lower - 1.0e-6)), segment=int(where), stationMm=float(station)
    )


def metrics(trial, width=6.0):
    body = xyz(trial["contact"], "bodyXYZ")
    require(np.isfinite(width) and width > 0, "invalid width")
    v = xyz(trial["closed"], "xyz")
    t = index(trial["closed"])
    doc = trial["paper"]
    flat = index(doc)
    q = np.asarray(doc["xy"], float).reshape(-1, 2)
    w = np.array(doc["paperToSewn"])
    require(
        w.dtype.kind in "iu"
        and np.min(w) >= 0
        and np.max(w) < len(v)
        and len(w) == len(q)
        and flat.max() < len(q)
        and np.array_equal(w[flat], t),
        "paper to sewn triangle mismatch",
    )
    require(all(np.isfinite(a).all() for a in (q, body, v)), "nonfinite trial")
    records = {}
    seams = {d["key"]: np.array(d["pairedPaperIds"]).reshape(-1, 2) for d in doc["seams"]}
    for sign, side in [(-1, "L"), (1, "R")]:
        length, local = foot(body, sign)
        cap = length / 3
        mask = (sign * v[t, 0] > 0).all(1)
        surf = local(v)[t]
        low = surf[mask & (surf[:, :, 1].min(1) < cap)]
        edges = low_edges(low, cap)
        grid = floor_grid(edges, 0.20 * length, 0.84 * length)
        for direction in ("Outer", "Inner"):
            name = "foot" + direction + "-" + side
            result = []
            pair = seams[name]
            require(
                pair.dtype.kind in "iu"
                and len(pair) >= 2
                and pair.min() >= 0
                and pair.max() < len(w)
                and np.array_equal(w[pair[:, 0]], w[pair[:, 1]]),
                "incorrect pairing",
            )
            for lip in pair.T:
                lines, ids = strip(q[flat], surf, q[lip], width)
                stat = bound_strip(lines, ids, grid)
                stat["footFraction"] = stat["stationMm"] / length
                result.append(stat)
            records[name] = result
    return records


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("trial", type=Path, help="Verified standing *.trial.json")
    cli.add_argument("--width-mm", type=float, default=6.0)
    args = cli.parse_args()
    report = dict(
        widthMm=args.width_mm,
        rangeOfFootLength=[0.20, 0.84],
        assumption="A single layer lies flat in the paper metric. Bounds per lip, in pairedPaperIds order.",
        rails=metrics(json.loads(args.trial.read_text()), args.width_mm),
        productionReady=False,
    )
    print(json.dumps(report, allow_nan=False, indent=2))

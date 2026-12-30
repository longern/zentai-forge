"""Audit paired print landmarks through the actual two-stage seam geometry.

The nine annotation pairs are also used in fitting the pattern. The current
residual is a diagnostic, never an independent accuracy claim. Only the
mirrored material addresses are reflected. Both deformed sides are measured.
No vertex, seam address, UV or original pixel is edited.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from accept import write
from verify import dot, norm, require


def address(points, edge):
    """Closest polyline point for each reading, independently on the two lips."""
    d = np.diff(edge, axis=0)
    d2 = dot(d, d)
    require(np.min(d2) > 1.0e-13, "zero length edge on annotation chart")
    q = np.asarray(points) - edge[:-1]
    t = np.clip(dot(q, d) / d2, 0.0, 1.0)
    err = norm(q - t[..., None] * d)
    cols = np.arange(len(points))
    seg = err.argmin(0)
    return seg, t[seg, cols], err[seg, cols]


def minimax(points, edge):
    """Minimum common reading radius on the two reference polylines in px.

    For a given edge and its mate both material coordinates are affine in
    the weld parameter. The maximum of two squared distances is convex.
    Its minimum is at an endpoint, a stationary point of one quadratic,
    or a crossing of the two quadratics. Minimize over ALL paired edges.
    """
    edge = np.asarray(edge, dtype=float)
    e = edge[:-1] - np.asarray(points)
    d = np.diff(edge, axis=0)
    aa, bb, cc = dot(d, d), 2 * dot(e, d), dot(e, e)
    require(np.min(aa) > 1.0e-13, "cannot minimize on a degenerate segment")
    A, B, C = (v[:, 1] - v[:, 0] for v in (aa, bb, cc))
    disc = B * B - 4 * A * C
    # The signed root avoids loss of accuracy when B dominates.
    q = -0.5 * (B + np.copysign(np.sqrt(np.maximum(0.0, disc)), B))

    def div(a, b):
        return np.divide(a, b, out=np.zeros_like(b), where=(b != 0) & (disc >= 0))

    t = np.column_stack([np.zeros(len(A)), np.ones(len(A)), -bb / (2 * aa), div(q, A), div(C, q)])
    t = np.clip(t, 0.0, 1.0)
    dist = norm(e[:, None] + t[:, :, None, None] * d[:, None]).max(2)
    i, j = np.unravel_index(dist.argmin(), dist.shape)
    return int(i), float(t[i, j]), float(dist[i, j])


def windows(points, edge, arcs, radius):
    """Ranges of weld arclength for any hit within each closed pixel disk.

    Compute exact bounds on signed offset without discretising candidate
    stations. Compute the smallest absolute offset separately to allow gaps
    in the preimage when a curved edge enters a disk more than once.
    """
    d = np.diff(edge, axis=0)
    q = points - edge[:-1]
    a = dot(d, d)
    require(
        radius > 0 and a.min() > 1.0e-13 and np.all(np.diff(arcs) > 0), "invalid reading envelope"
    )
    t = dot(d, q) / a
    half = (radius**2 - dot(q - t[..., None] * d, q - t[..., None] * d)) / a
    root = np.sqrt(np.maximum(0, half))
    low = np.maximum(0.0, t - root)
    high = np.minimum(1.0, t + root)
    spans = []
    for k in range(2):
        ok = (low[:, k] <= high[:, k]) & (half[:, k] >= 0)
        if not np.any(ok):
            return None
        bounds = arcs[:-1, None] + np.column_stack([low[:, k], high[:, k]]) * np.diff(arcs)[:, None]
        spans.append(bounds[ok])
    a, b = spans
    left = a[:, None, 0] - b[None, :, 1]
    right = a[:, None, 1] - b[None, :, 0]
    gap = np.maximum(np.maximum(left, -right), 0.0)
    return dict(
        minOffsetMm=float(left.min()),
        maxOffsetMm=float(right.max()),
        nearestMm=float(gap.min()),
        possibleCoincidence=bool(gap.min() <= 1.0e-7),
    )


def residual(points, reference, paper, open_lips, sewn):
    """Compare labels on the same continuous stitch path in four domains."""
    lengths = norm(np.diff(sewn, axis=0))
    arcs = np.r_[0.0, np.cumsum(lengths)]
    require(lengths.min() > 1.0e-7 and len(arcs) == len(reference), "missing weld arclength")
    i, t, err = address(points, reference)
    k = np.arange(2)

    def lift(v):
        return (1 - t[:, None]) * v[i, k] + t[:, None] * v[i + 1, k]

    lip = lift(open_lips)
    xyz = sewn[i] + t[:, None] * (sewn[i + 1] - sewn[i])
    station = arcs[i] + t * lengths[i]
    j, u, r = minimax(points, reference)
    window = {str(h): windows(points, reference, arcs, h) for h in (2, 3, 5)}
    for h, w in window.items():
        if abs(float(h) - r) > 1.0e-7:
            require(
                bool(w and w["possibleCoincidence"]) == (float(h) > r), "disk/minimax disagreement"
            )
    return dict(
        readingsPx=points.tolist(),
        snappedPx=lift(reference).tolist(),
        distanceFromEdgePx=err.tolist(),
        netMm=lift(paper).tolist(),
        openMm=lip.tolist(),
        openStraightMm=float(norm(lip[1] - lip[0])),
        closedMm=xyz.tolist(),
        pairedEdge=i.tolist(),
        fractions=t.tolist(),
        arcMm=station.tolist(),
        signedArcOffsetMm=float(station[0] - station[1]),
        closedChordMm=float(norm(xyz[1] - xyz[0])),
        radiusForCoincidencePx=r,
        commonArcMm=float(arcs[j] + u * lengths[j]),
        nearestJointReadingsPx=((1 - u) * reference[j] + u * reference[j + 1]).tolist(),
        readingDisksPx=window,
    )


def evaluate(case, observations, axis):
    p = case["paper"]
    seams = {s["key"]: np.asarray(s["pairedPaperIds"]).reshape(-1, 2) for s in p["seams"]}
    raw = np.asarray(p["referencePx"]).reshape(-1, 2)
    paper = np.asarray(p["xy"]).reshape(-1, 2)
    welding = np.asarray(p["paperToSewn"])
    parted = np.asarray(case["open"]["xyz"]).reshape(-1, 3)
    closed = np.asarray(case["closed"]["xyz"]).reshape(-1, 3)
    checks = []
    for number, (name, group, a, b) in enumerate(observations):
        for side in ("L", "R"):
            key = f"{name}-{side}"
            points = np.array([a, b], float)
            if side == "R":
                points[:, 0] = 2 * axis - points[:, 0]
            ids = seams[key]
            require(np.array_equal(welding[ids[:, 0]], welding[ids[:, 1]]), "unpaired " + key)
            test = residual(points, raw[ids], paper[ids], parted[ids], closed[welding[ids[:, 0]]])
            checks.append(dict(observation=number, group=group, seam=key, **test))
    return dict(
        template=case["report"]["template"],
        mode=case["report"]["mode"],
        backing=case["report"]["backingKPaPerMm"],
        observedPairs=len(observations),
        groups=len(set(v[1] for v in observations)),
        mirrorAxisPx=axis,
        paths=checks,
        maxArcOffsetMm=max(abs(v["signedArcOffsetMm"]) for v in checks),
        maxRadiusForCoincidencePx=max(v["radiusForCoincidencePx"] for v in checks),
        usedForPairing=True,
        independentConfirmation=False,
        artworkModified=False,
        productionReady=False,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prefix", type=Path, nargs="+")
    cli.add_argument("--observations", type=Path, default=Path(__file__).with_name("observed.json"))
    cli.add_argument("--mirror-axis", type=float, default=587.0)
    args = cli.parse_args()
    values = json.loads(args.observations.read_text())
    for prefix in args.prefix:
        case = json.loads(Path(str(prefix) + ".trial.json").read_text())
        result = evaluate(case, values, args.mirror_axis)
        write(Path(str(prefix) + ".joins.json"), result)
        print(
            prefix,
            result["observedPairs"],
            result["maxArcOffsetMm"],
            result["maxRadiusForCoincidencePx"],
            flush=True,
        )

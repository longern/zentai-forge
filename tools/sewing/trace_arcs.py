"""Separate a mismatch of the traced arcs from a chord approximation.

Reconstruct the piece boundary solely from the hand traces and the assumed
finger curves. Locate every seam station by position on its own chart. Each
arc is then integrated through all intervening vertices. Do not use the FEM
feed values, the correspondence optimizer, or the stress result for this.
This is a geometric sensitivity check. It never changes a solver decision.
"""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from accept import write
from pattern import contours, Rim
from verify import norm, near, require, index


def panel_rims(traces, names):
    arcs, _ = contours(traces)

    def mirror(a):
        return a * [-1, 1] + [1174.0, 0.0]

    out = {}
    for name in names:
        v = arcs[name[0]].pts
        if name == "M":
            v = np.vstack([v, mirror(v[::-1])])
        elif name.endswith("-R"):
            v = mirror(v)
        near(v[0], v[-1], "open paper curve")
        out[name] = Rim(v)
    return out


def chart(rim, points, epsilon=0.0002, paired=None):
    """Map stations in either orientation, including the parametrization cut."""
    u = np.array([rim.pos(p) for p in points])
    residual = norm(rim(u) - points)
    if paired is not None:
        other, mate = paired
        residual = np.maximum(residual, norm(other(np.array([other.pos(p) for p in mate])) - mate))
    direct = np.flatnonzero(residual < epsilon)
    require(len(direct) > 1 and direct[0] == 0 and direct[-1] == len(u) - 1, "trace endpoint missing")
    # Registration can bisect the two straight FEM edges together. Such
    # a midpoint is not on the contour. Accept only paired, collinear,
    # dyadic subdivisions and lift their common fractions back to arclength.
    for a, b in zip(direct[:-1], direct[1:]):
        if b == a + 1:
            continue
        require(paired is not None, "unpaired trace subdivision")
        edges = np.stack([points[a : b + 1], mate[a : b + 1]], axis=1)
        delta = edges[-1] - edges[0]
        length2 = (delta**2).sum()
        require(length2 > 1.0e-10, "zero chord")
        fractions = np.sum(delta * (edges - edges[0]), axis=(1, 2)) / length2
        fractions = np.rint(fractions * 256) / 256
        require(
            np.all(np.diff(fractions) > 0)
            and norm(edges - edges[0] - fractions[:, None, None] * delta).max() < epsilon,
            "seam station is neither a trace point nor an exact paired subdivision",
        )
        length = (u[b] - u[a] + rim.L / 2) % rim.L - rim.L / 2
        u[a + 1 : b] = (u[a] + length * fractions[1:-1]) % rim.L
    snap = norm(rim(u) - points).max()
    steps = (np.diff(u) + rim.L / 2) % rim.L - rim.L / 2
    require((steps > 0).all() or (steps < 0).all(), "arc backtracking")
    chord = norm(np.diff(points, axis=0))
    require(chord.min() > 0.0001 and (abs(steps) + 2 * epsilon >= chord).all(), "invalid interval")
    return u, steps, chord, float(snap)


def subarc(rim, a, delta):
    require(0 < abs(delta) < rim.L * 0.5, "ambiguous trace interval")
    # The norm of an affine function on a straight segment is convex.
    # Visiting every internal knot also suffices for the maximum deviation
    # from the chord at the corresponding arclength fraction.
    s = ((rim.s[:-1] - a) * np.sign(delta)) % rim.L
    q = np.r_[0.0, np.sort(s[(s > 1.0e-8) & (s < abs(delta) - 1.0e-8)]), abs(delta)]
    return q / abs(delta), rim((a + q * np.sign(delta)) % rim.L)


def coverage(segments, length):
    """Certify one cover, rather than just checking a perimeter sum."""
    spans = []
    for start, step in segments:
        lo = min(start, start + step) % length
        hi = lo + abs(step)
        spans.append((lo, min(hi, length)))
        if hi > length:
            spans.append((0.0, hi - length))
    end = 0.0
    for a, b in sorted(spans):
        near(a, end, "uncovered or overlapped trace", 1.0e-6)
        end = b
    near(end, length, "incomplete trace perimeter", 1.0e-6)


def ratio(x):
    return np.max(x, axis=-1) / np.min(x, axis=-1) - 1.0


def walk(curves, readings):
    """Walk two relaxed seam lines from the same end, before fitting the body.

    Marks are closest-point readings on the *two curves separately*. The
    assigned seam pairing inside the arc must not decide their stations.
    Report a crossed/repeated reading instead of silently reordering side B.
    """
    rims = [Rim(v) for v in curves]
    length = np.array([r.L for r in rims])
    require(len(length) == 2 and min(length) > 0, "two nonempty seam curves required")
    marks = []
    for number, group, points in readings:
        at = np.array([r.pos(p) for r, p in zip(rims, points, strict=True)])
        dist = [norm(r(u) - p) for r, u, p in zip(rims, at, points, strict=True)]
        marks.append(
            dict(
                observation=number,
                group=group,
                stationPx=at.tolist(),
                distanceToCurvePx=dist,
                # If we feed at the full-length ratio throughout, where
                # will we pass this mark on B when A reaches its own mark?
                uniformFeedOffsetOnBPx=float(at[0] * length[1] / length[0] - at[1]),
            )
        )
    marks.sort(key=lambda m: m["stationPx"][0])
    intervals = np.diff(
        np.vstack([np.zeros(2), *(m["stationPx"] for m in marks), length]), axis=0
    )
    ordered = bool((intervals > 1.0e-7).all())
    return dict(
        lengthPx=length.tolist(),
        lengthMismatch=float(ratio(length)),
        marks=marks,
        ordered=ordered,
        spansPx=intervals.tolist(),
        spanMismatch=ratio(intervals).tolist() if ordered else None,
    )


def measure(trial, traces, observations=()):
    p = trial["paper"]
    require(trial["report"]["mode"] == "reference", "requires the ungraded reference")
    points = np.asarray(p["referencePx"]).reshape(-1, 2)
    names = p["panels"]
    rims = panel_rims(traces, names)
    owners = np.empty(len(points), int)
    owners[index(p)] = np.array(p["panelPerFace"])[:, None]
    routes = {k: [] for k in names}
    intervals = []
    snap = 0.0
    paths = []
    marks = {}
    # Only walk the observed side. Mirroring would duplicate the evidence.
    for n, (path, group, a, b) in enumerate(observations):
        marks.setdefault(path + "-L", []).append((n, group, [a, b]))
    for seam in p["seams"]:
        ids = np.array(seam["pairedPaperIds"]).reshape(-1, 2)
        traces2 = []
        curves = []
        for side, path in enumerate(ids.T):
            require(len(set(owners[path])) == 1, "crossed chart")
            part = names[owners[path[0]]]
            rim = rims[part]
            x = points[path]
            other = ids[:, 1 - side]
            at, d, chord, err = chart(rim, x, paired=(rims[names[owners[other[0]]]], points[other]))
            snap = max(snap, err)
            routes[part].extend(zip(at[:-1], d, strict=True))
            parts = []
            curve = []
            for j, (a, delta) in enumerate(zip(at[:-1], d, strict=True)):
                u, z = subarc(rim, a, delta)
                curve.extend(z if j == 0 else z[1:])
                lin = x[j] + u[:, None] * (x[j + 1] - x[j])
                near(norm(np.diff(z, axis=0)).sum(), abs(delta), "arc length changed", 1.0e-6)
                parts.append(
                    dict(
                        panel=part,
                        arcPx=abs(delta),
                        chordPx=chord[j],
                        maxDeviationPx=float(norm(z - lin).max()),
                        startPx=x[j].tolist(),
                        endPx=x[j + 1].tolist(),
                    )
                )
            traces2.append(parts)
            curves.append(np.asarray(curve))
        for i, pair in enumerate(zip(*traces2, strict=True)):
            A = [node["arcPx"] for node in pair]
            C = [node["chordPx"] for node in pair]
            intervals.append(
                dict(path=seam["key"], edge=i, arcFeed=ratio(A), chordFeed=ratio(C), sides=list(pair))
            )
        sewing = walk(curves, marks.pop(seam["key"], ()))
        arc_lengths = [sum(a["arcPx"] for a in z) for z in traces2]
        near(sewing["lengthPx"], arc_lengths, "seam walk changed curve length", 1.0e-5)
        paths.append(
            dict(
                path=seam["key"],
                arcPx=arc_lengths,
                chordPx=[sum(a["chordPx"] for a in z) for z in traces2],
                relaxedWalk=sewing,
            )
        )
    require(not marks, "unmatched seam observations")
    for k, rim in rims.items():
        coverage(routes[k], rim.L)
    peak = max(intervals, key=lambda v: v["chordFeed"])
    arc = max(intervals, key=lambda v: v["arcFeed"])
    near(peak["chordFeed"], trial["report"]["seams"]["maxFeed"], "mesh feed changed", 2.0e-5)
    return dict(
        panelPerimeterPx={k: v.L for k, v in rims.items()},
        stationMaxErrorPx=snap,
        maxChordDeviationPx=max(w["maxDeviationPx"] for v in intervals for w in v["sides"]),
        peakEdge=peak,
        peakArc=arc,
        paths=paths,
        edges=intervals,
        source="hand tracings plus inferred contours",
        traceCoverage=1,
        affectsAcceptance=False,
        productionReady=False,
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--observations", type=Path, default=Path(__file__).with_name("observed.json"))
    parser.add_argument("prefix", nargs="+", type=Path)
    args = parser.parse_args()
    for f in args.prefix:
        report = measure(
            json.loads(Path(str(f) + ".trial.json").read_text()),
            args.traces,
            json.loads(args.observations.read_text()),
        )
        write(Path(str(f) + ".arcs.json"), report)
        print(
            f,
            len(report["edges"]),
            "chord",
            report["peakEdge"]["chordFeed"],
            "arc",
            report["peakArc"]["arcFeed"],
            "max representation error",
            report["maxChordDeviationPx"],
        )

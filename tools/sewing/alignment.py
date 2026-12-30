"""Track the *same material* on every seam under refinement and release.

No rigid alignment and no closest-point search. Propagate the baseline
positions through the original subdivision maps. This permits integration
along every child interval without discarding newly created vertices.
"""

import argparse
from pathlib import Path
import numpy as np
from accept import read, write
from verify import require, norm, dot, xyz, near
from resolution import interp


def fractions(a, b, limit):
    """Length fraction inside a radius of zero along a line segment in 3D."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    d = b - a
    w = dot(d, d)
    l = dot(a, d)
    h = dot(a, a) - limit**2
    moving = w > 1.0e-24
    # Orthogonal projection of the origin, plus/minus the half chord.
    center = -np.divide(l, w, out=np.zeros_like(w), where=moving)
    foot = a + center[:, None] * d
    chord = limit**2 - dot(foot, foot)
    radius = np.sqrt(np.maximum(0, np.divide(chord, w, out=np.zeros_like(w), where=moving)))
    part = np.minimum(1.0, center + radius) - np.maximum(0.0, center - radius)
    return np.where(moving, np.maximum(0.0, part), h <= 0.0)


def error(ends, other, full=False):
    """Both lines use the same material parameter. Weight by base 3D arclength."""
    ends, other = np.asarray(ends, float), np.asarray(other, float)
    require(
        ends.shape == other.shape and ends.ndim == 3 and ends.shape[1:] == (2, 3) and len(ends),
        "different spans",
    )
    base = norm(ends[:, 1] - ends[:, 0])
    after = norm(other[:, 1] - other[:, 0])
    require(
        base.min() > 0 and after.min() > 0 and np.isfinite(base + after).all(), "invalid seam span"
    )
    delta = other - ends
    a, b = delta.transpose(1, 0, 2)
    # The norm of an affine function is convex. Its maximum is at an end.
    worst = float(norm(delta).max())
    w = base / base.sum()
    square = (dot(a, a) + dot(a, b) + dot(b, b)) / 3
    summary = dict(
        lengthMm=float(base.sum()),
        resolvedMm=float(after.sum()),
        rmsMm=float(np.sqrt(w @ square)),
        maxMm=worst,
        outside3mm=float(max(0.0, 1.0 - w @ fractions(a, b, 3.0))),
    )
    if full:
        for k, threshold in (("medianMm", 0.5), ("p95Mm", 0.95)):
            lo, hi = 0.0, worst
            for _ in range(45):
                mid = 0.5 * (lo + hi)
                if w @ fractions(a, b, mid) >= threshold:
                    hi = mid
                else:
                    lo = mid
            summary[k] = hi
    return summary


def position(q):
    """Keep material, vertex correspondence and coordinates in separate arrays."""
    paper = q["paper"]
    n = np.asarray(paper["paperToSewn"], int)
    rows = [np.asarray(s["pairedPaperIds"], int).reshape(-1, 2) for s in paper["seams"]]
    closed = xyz(q["closed"], "xyz")
    require(
        n.min() >= 0
        and n.max() < len(closed)
        and all(len(line) > 1 and line.min() >= 0 and line.max() < len(n) for line in rows),
        "seam index outside mesh",
    )
    curves = [n[line] for line in rows]
    require(all(np.array_equal(v[:, 0], v[:, 1]) for v in curves), "seam sides differ")
    return dict(
        names=[s["key"] for s in paper["seams"]],
        labels=[s["name"] for s in paper["seams"]],
        curves=[v[:, 0] for v in curves],
        rows=rows,
        closed=closed,
        sheet=np.asarray(paper["xy"], float).reshape(-1, 2),
    )


def split(indices, edges, offset):
    """Expected ordering for a branch, including every new material address."""
    edge_id = {tuple(sorted(edge)): i + offset for i, edge in enumerate(edges)}
    require(
        len(edge_id) == len(edges) and edges.min() >= 0 and edges.max() < offset, "bad parent edge"
    )

    def subdivide(line):
        points = [line[0]]
        for u, v in zip(line, line[1:]):
            point = edge_id.get(tuple(sorted((u, v))))
            if point is not None:
                points.append(point)
            points.append(v)
        return np.asarray(points)

    return [subdivide(v) for v in indices]


def compare(source, target, refinements=()):
    require(source["names"] == target["names"], "different seam lists")
    x = source["closed"]
    uv = source["sheet"]
    order = source["curves"]
    lips = [c for row in source["rows"] for c in row.T]
    for root in refinements:
        with np.load(root / "correspondence.npz", allow_pickle=False) as z:
            order = split(order, z["sewnEdges"], len(x))
            lips = split(lips, z["paperEdges"], len(uv))
            x = interp(x, z["sewnEdges"])
            uv = interp(uv, z["paperEdges"])
    require(
        x.shape == target["closed"].shape and uv.shape == target["sheet"].shape,
        "wrong branch dimensions",
    )
    residual = norm(uv - target["sheet"])
    require(residual.max() < 0.0005, "different paper")
    checks = []
    spans = []
    for k, v in enumerate(target["curves"]):
        before = source["curves"][k]
        require(np.array_equal(v, order[k]), "lost or reordered seam vertex")
        v0 = target["rows"][k]
        require(all(np.array_equal(v0[:, i], lips[2 * k + i]) for i in (0, 1)), "lip order")
        edge = np.column_stack([v[:-1], v[1:]])
        near(
            norm(np.diff(source["closed"][before], axis=0)).sum(),
            norm(x[v[1:]] - x[v[:-1]]).sum(),
            "subdivision changed material length",
            1.0e-7,
        )
        motion = error(x[edge], target["closed"][edge])
        hot = int(np.argmax(norm(x[v] - target["closed"][v])))
        checks.append(
            dict(
                key=target["names"][k],
                name=target["labels"][k],
                atMm=float(norm(np.diff(x[v[: hot + 1]], axis=0)).sum()),
                node=int(v[hot]),
                pairedPaperIds=v0[hot].tolist(),
                intervals=len(edge),
                **motion,
            )
        )
        spans.append(edge)
    e = np.concatenate(spans)
    require(len(np.unique(np.sort(e, axis=1), axis=0)) == len(e), "a seam edge was measured twice")
    total = error(x[e], target["closed"][e], True)
    worst = max(checks, key=lambda t: t["maxMm"])
    near(worst["maxMm"], total["maxMm"], "worst seam")
    return dict(
        intervals=len(e), paperDeltaMm=float(residual.max()), lines=checks, largest=worst, all=total
    )


def check(base, study):
    first = None
    mesh = {}
    for label, root, chain in [
        ("base", base, []),
        ("junctions1", study / "level1", [study / "level1"]),
        ("junctions2", study / "level2", [study / "level1", study / "level2"]),
        ("uniform", study / "uniform", [study / "uniform"]),
    ]:
        samples = {k: position(read(root, k)) for k in ("balanced", "free")}
        if first is None:
            first = samples
        record = dict(release=compare(samples["balanced"], samples["free"]))
        if chain:
            record.update({k: compare(first[k], sample, chain) for k, sample in samples.items()})
        mesh[label] = record
    report = dict(
        levels=mesh,
        weighting="base arc length of each comparison",
        registered=False,
        usesClosestPoint=False,
        physicalFit=False,
        productionReady=False,
    )
    write(study / "alignment.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("study", type=Path)
    cmd = parser.parse_args()
    for label, record in check(cmd.base, cmd.study)["levels"].items():
        for test, values in record.items():
            total = values["all"]
            print(
                label,
                test,
                len(values["lines"]),
                "P95",
                round(total["p95Mm"], 3),
                "max",
                round(total["maxMm"], 3),
                values["largest"]["name"],
                "length beyond 3 mm",
                round(total["outside3mm"], 4),
            )

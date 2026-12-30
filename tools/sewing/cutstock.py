"""A clearance experiment for the existing layout, with translations only.

No notch, bleed, cutting allowance or proposed path is added to the paper.
The width is an example, never an inference about the original roll.
"""

import argparse
from itertools import permutations
from pathlib import Path
import json

import numpy as np
from scipy.optimize import linprog, minimize

from accept import write
from envelope import boundary, gaps
from verify import require, near, norm, planar_audit


def constraints(x, rims, minimum, limit):
    """Per-vertex support planes. Disjoint initial polygons stay disjoint.

    For vertex p on A and an edge of B, let q be its nearest point on
    that segment and n=(p-q)/|p-q|. The entire edge is behind the line at
    q with normal n. Moving both parts by u_A,u_B leaves separation at
    least |p-q|+n.(u_A-u_B). Enforce both vertex/edge directions. This
    sufficient test may conservatively reject a feasible translation.
    """
    sets = []
    for i, j in permutations(range(len(rims)), 2):
        # Component-wise bounds of the largest permitted relative move.
        a = x[rims[i][:, 0]]
        edge = x[rims[j]]
        reach = minimum + np.sqrt(8.0) * limit
        if (np.maximum(a.min(0) - edge.max((0, 1)), edge.min((0, 1)) - a.max(0)) > reach).any():
            continue
        b = edge[:, 0]
        v = edge[:, 1] - b
        r = a[:, None] - b[None, :]
        h = np.clip((r * v).sum(2) / np.sum(v * v, 1), 0.0, 1.0)
        residual = r - h[:, :, None] * v
        gap = norm(residual)
        require(np.min(gap) > 1.0e-8, "touching initial pattern")
        use = gap < reach
        if not use.any():
            continue
        d = gap[use]
        n = residual[use] / d[:, None]
        keep = d - minimum < 2.0 * limit * np.abs(n).sum(1)
        if keep.any():
            sets.append((i, j, n[keep], d[keep] - minimum))
    return sets


def tighten(groups, step):
    added = []
    delta = step.reshape(-1, 2)
    for i, j, n, b in groups:
        # Store only the strongest violated cut for each ordered pair at
        # each iteration. Recheck the entire system after every solve.
        v = delta[j] - delta[i]
        e = v[0] * n[:, 0] + v[1] * n[:, 1] - b
        k = int(e.argmax())
        if e[k] > 1.0e-7:
            row = np.zeros_like(delta)
            row[i] = -n[k]
            row[j] = n[k]
            added.append((row.ravel(), float(b[k])))
    return added


def closest_shift(bounds, planes):
    """L2-smallest displacements within the conservative constraints."""
    lo, hi = bounds.T
    if np.any(lo > hi + 1.0e-9):
        return None
    hi = np.maximum(hi, lo)
    a = np.clip(np.zeros(len(lo)), lo, hi)
    if len(planes) == 0:
        return a
    A, b = map(np.asarray, zip(*planes))
    if (A @ a <= b + 1.0e-8).all():
        return a
    limits = list(zip(lo, hi))
    feasible = linprog(np.zeros(len(a)), A_ub=A, b_ub=b, bounds=limits, method="highs")
    if not feasible.success:
        return None
    # Scaling the objective helps control absolute SLSQP tolerances.
    f = lambda x: (0.0005 * (x @ x), 0.001 * x)
    q = minimize(
        f,
        feasible.x,
        jac=True,
        method="SLSQP",
        bounds=limits,
        constraints=dict(type="ineq", fun=lambda x: b - A @ x, jac=lambda x: -A),
        options={"ftol": 1.0e-11, "maxiter": 200},
    )
    if np.max(A @ q.x - b) < 1.0e-7 and q.success:
        return q.x
    return feasible.x


def translate(x, rims, clearance, margin, width, limit, groups):
    lo = np.stack([x[e[:, 0]].min(0) for e in rims])
    hi = np.stack([x[e[:, 0]].max(0) for e in rims])
    lower_height = float((hi - lo)[:, 1].max() + 2.0 * margin)
    frame = np.array([width, lower_height])
    # One change of origin for the entire design is immaterial.
    origin = (frame - lo.min(0) - hi.max(0)) * 0.5
    lb = np.maximum(margin - (lo + origin), -limit)
    ub = np.minimum((frame - margin) - (hi + origin), limit)
    bounds = np.column_stack((lb.ravel(), ub.ravel()))
    planes = []
    for _ in range(80):
        u = closest_shift(bounds, planes)
        if u is None:
            return None
        new = tighten(groups, u)
        if not new:
            step = u.reshape(-1, 2)
            return step + origin, step, frame, len(planes)
        planes.extend(new)
    return None


def evaluate(x, t, owner, rims, labels, shift, step, frame, planes, clearance, margin):
    y = x + shift[owner]
    rim = np.concatenate(rims)
    inspection = planar_audit(rim, y, owner)
    require(not any(inspection.values()), "packing introduced a crossing")
    near(y[t] - y[t[:, :1]], x[t] - x[t[:, :1]], "changed triangle while packing", 1.0e-8)
    lo, hi = y.min(0), y.max(0)
    border = float(min(np.min(lo), np.min(frame - hi)))
    require(border >= margin - 1.0e-6, "margin outside fabric")
    links = gaps(y, rims, labels)
    gap = links[0]["gapMm"]
    require(gap >= clearance - 1.0e-6, "insufficient sheet clearance")
    spans = [np.ptp(y[border[:, 0], 1]) for border in rims]
    near(max(spans) + 2.0 * margin, frame[1], "orientation lower bound", 1.0e-6)
    return dict(
        feasible=True,
        widthMm=float(frame[0]),
        lengthMm=float(frame[1]),
        areaM2=float(np.prod(frame) * 1.0e-6),
        gapMm=gap,
        limitingPair=[links[0]["start"], links[0]["end"]],
        borderMm=border,
        relativeMaxShiftMm=float(norm(step).max()),
        constraints=planes,
        panelOffsetMm={name: v.tolist() for name, v in zip(labels, shift)},
        heightLimitingPanel=labels[int(np.argmax(spans))],
        shortestForFixedOrientation=True,
        contours=inspection,
    )


def plan(paper, widths, clearance, margin, limit=135.0):
    labels = paper["panels"]
    x = np.reshape(np.asarray(paper["xy"], dtype=float), (-1, 2))
    t = np.reshape(paper["index"], (-1, 3))
    tags = np.asarray(paper["panelPerFace"])
    owner = np.full(len(x), -1)
    owner[t] = tags[:, None]
    require(np.all(owner >= 0) and np.all(owner[t] == tags[:, None]), "inconsistent panel")
    require(
        np.all(np.isfinite(widths))
        and min(widths) > 2.0 * margin
        and min(limit, clearance, margin) > 0,
        "invalid fabric experiment",
    )
    rims = [boundary(t[tags == i], len(x)) for i in range(len(labels))]
    require(
        not any(planar_audit(np.concatenate(rims), x, owner).values()), "initial pattern overlaps"
    )
    groups = constraints(x, rims, clearance, limit)
    outputs = []
    for width in widths:
        result = translate(x, rims, clearance, margin, width, limit, groups)
        if result is None:
            outputs.append(dict(widthMm=width, feasible=False, infeasibilityProved=False))
            continue
        out = evaluate(x, t, owner, rims, labels, *result, clearance, margin)
        outputs.append(out)
    return dict(
        widths=outputs,
        targetsMm=dict(gap=clearance, border=margin, translationPerAxis=limit),
        rotated=False,
        changedShape=False,
        productionReady=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, nargs="+")
    parser.add_argument("--clearance", type=float, default=22.0)
    parser.add_argument("--margin", type=float, default=12.0)
    parser.add_argument("--widths", type=float, nargs="+", default=[1500.0, 1600.0, 1800.0])
    cli = parser.parse_args()
    for case in cli.cases:
        p = json.loads(case.with_suffix(".trial.json").read_text())["paper"]
        result = plan(p, cli.widths, cli.clearance, cli.margin)
        write(case.with_suffix(".packing.json"), result)
        for row in result["widths"]:
            print(case, row["widthMm"], row["feasible"], row.get("lengthMm"), row.get("gapMm"))

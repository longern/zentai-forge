"""Trace the material on each side of the fold back to the paper.

An unprinted region may be cropped, obscured or folded over in a photograph.
Negative controls provide a consistency check, not independent confirmation.
The sparse windows never enter the grading or pose solve.
"""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np

from accept import write
from verify import require, norm, near, index
from layout import audit_layout


def by_material(p, d):
    """Split-corner indices suitable for drawing in flat material space.

    A welded vertex may refer to distinct addresses even on one panel
    (e.g. the two lips of a cut dart). Use both original paper support
    and split vertex to identify the address, never position rounding.
    """
    original = index(p)[d["parents"]]
    active = np.where(d["M"] > 1.0e-10, original[:, None, :], -1)
    support = np.sort(active.reshape(-1, 3), axis=1)
    require((support[:, -1] >= 0).all(), "split vertex has no material address")
    _, which, reverse = np.unique(
        np.c_[d["T"].ravel(), support], axis=0, return_index=True, return_inverse=True
    )
    corner = which[reverse].reshape(-1, 3)
    for field in ("R", "U"):
        require(
            norm(d[field].reshape(-1, 2)[corner] - d[field]).max() < 1.0e-6, "torn material address"
        )
    edges = np.stack([corner, np.roll(corner, -1, axis=1)], axis=2).reshape(-1, 2)
    _, incident = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
    require(incident.max() <= 2, "non-manifold chart")
    return corner


def double_area(v):
    return abs(np.linalg.det(v[:, 1:] - v[:, :1]))


def inside_rectangle(tri, centre, r):
    """Exact area of a union of non-overlapping triangles in an axis-aligned box."""
    a, b = centre - r, centre + r
    candidate = ((tri.max(1) > a) & (tri.min(1) < b)).all(1)
    total = 0.0
    for t in tri[candidate]:
        poly = list(t)
        for axis in range(2):
            for sign, pos in ((1, a[axis]), (-1, b[axis])):
                if not poly:
                    break
                z = []
                previous = poly[-1]
                for point in poly:
                    origin = sign * (previous[axis] - pos)
                    target = sign * (point[axis] - pos)
                    if (origin >= 0) != (target >= 0):
                        z.append(previous + (point - previous) * (origin / (origin - target)))
                    if target >= 0:
                        z.append(point)
                    previous = point
                poly = z
        if len(poly) >= 3:
            x, y = (np.asarray(poly) - centre).T
            total += abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) * 0.5
    return total


def score(trial, d, windows):
    audit_layout(trial, d)
    p = trial["paper"]
    by_material(p, d)
    owner = np.asarray(p["panels"])[np.asarray(p["panelPerFace"])[d["parents"]]]
    front = d["s"] > 0
    material = double_area(d["U"]) * 0.5
    original = double_area(d["R"]) * 0.5
    out = {}
    for name in p["panels"]:
        here = owner == name
        out[name] = dict(
            areaMm2=float(material[here].sum()),
            frontByMaterial=float(material[here & front].sum() / material[here].sum()),
            frontByReference=float(original[here & front].sum() / original[here].sum()),
        )
    hints = []
    for m in windows["areas"]:
        for side in ["L", "R"] if m["paired"] else [""]:
            name = m["part"] + ("-" + side if side and m["part"] != "M" else "")
            here = owner == name
            centre = np.array(m["center"], float)
            if side == "R":
                centre[0] = 2 * windows["mirrorAxisPx"] - centre[0]
            r = np.array(m["halfSize"], float)
            require(r.min() > 0 and here.any(), "unknown material patch")
            bounds = []
            triangles = [d["R"][here & a] for a in [front, ~front]]
            for shift in [[0, 0], [5, 0], [-5, 0], [0, 5], [0, -5]]:
                u, v = [inside_rectangle(t, centre + shift, r) / (4 * np.prod(r)) for t in triangles]
                require(u + v <= 1.0 + 1.0e-7, "window double counted")
                bounds.append(
                    dict(
                        shift=shift,
                        front=float(u),
                        back=float(v),
                        out=float(max(1.0 - u - v, 0.0)),
                        frontShare=float(u / (u + v)) if u + v > 1.0e-6 else None,
                    )
                )
            # A mark may straddle the inferred seam line. Preserve the
            # outside share, never reassign it to a visible chart.
            require(bounds[0]["frontShare"] is not None, "window misses net: " + m["key"])
            hints.append(
                dict(
                    key=m["key"],
                    name=m["name"],
                    panel=name,
                    side=side,
                    centrePx=centre.tolist(),
                    halfSizePx=r.tolist(),
                    seen=m["seen"],
                    samples=bounds,
                )
            )
    near(
        sum(x["areaMm2"] for x in out.values()),
        trial["report"]["closed"]["area"],
        "material areas",
        0.001,
    )
    return dict(panels=out, patches=hints)


def evaluate(prefix, rolls):
    case = json.loads(Path(str(prefix) + ".trial.json").read_text())
    windows = json.loads(Path(__file__).with_name("window-marks.json").read_text())
    tests = {}
    for suffix, angle in [("", 0)] + ([(".turn-minus", -15), (".turn-plus", 15)] if rolls else []):
        with np.load(str(prefix) + suffix + ".layer.npz", allow_pickle=False) as f:
            t = score(case, dict(f), windows)
        tests[str(angle)] = t
    result = dict(
        template=case["report"]["template"],
        mode=case["report"]["mode"],
        tests=tests,
        observation=windows["description"],
        usedForFit=False,
        exactPhotoMatch=False,
        productionReady=False,
    )
    write(Path(str(prefix) + ".visibility.json"), result)
    print(
        prefix,
        len(tests),
        "layouts",
        len(t["panels"]),
        "panels",
        len(t["patches"]),
        "windows",
        flush=True,
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path, nargs="+")
    parser.add_argument("--rolls", action="store_true")
    args = parser.parse_args()
    for prefix in args.prefix:
        evaluate(prefix, args.rolls)

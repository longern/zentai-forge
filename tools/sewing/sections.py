"""Cross-sectional diagnostics for the torso and paired limb loops.

Stand in the plane of the GNM measurement guide, or at the verified height
of a torso ring. The convex-hull perimeter describes a taut in-plane string
with no normal adhesion. It is a comparison, not a contact or pressure law.
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull

from accept import root, write
from pose_bound import distances, sampled
from ring_load import moving_arcs, tension
from verify import index, near, norm, require, section_segments, xyz


LIMBS = ("bicep", "elbow", "forearm", "wrist", "thigh", "midThigh", "knee", "calf", "ankle")


def frame(points):
    """Origin inside the guide loop. Normal from the least variance axis."""
    a = points
    b = np.roll(a, -1, axis=0)
    mass = norm(b - a)
    origin = np.average(0.5 * (a + b), axis=0, weights=mass)
    require(np.isfinite(origin).all(), "bad guide")
    D = a - origin
    _, r, v = np.linalg.svd(D * np.sqrt(mass)[:, None], full_matrices=False)
    require(r[1] > 1.0 and r[1] > 2.0 * r[-1], "guide is not a section")
    n = v[2]
    if n[1] < 0.0:
        n = -n
    x = np.cross(n, [0.0, 0.0, 1.0])
    if norm(x) < 0.01:
        x = np.cross(n, [0.0, 1.0, 0.0])
    x /= norm(x)
    return origin, np.column_stack((x, n, np.cross(x, n)))


def plane_series(trial, body):
    yield from planes(body, trial["report"]["rings"])


def planes(body, rings=()):
    keys = json.loads((root / "src/engine/landmarks.json").read_text())["landmarks"]

    def loop(key):
        a, b, t = np.asarray(keys[key]).T
        return body[a.astype(int)] * (1.0 - t[:, None]) + body[b.astype(int)] * t[:, None]

    for q in rings:
        name = q["key"]
        centre, axes = frame(loop(name))
        centre[1] = q["level"]
        yield name, centre, np.eye(3), q
    yield "neck", *frame(loop("neck")), None
    for name in LIMBS:
        for side in (-1, 1):
            points = loop(name)
            points[:, 0] *= side * np.sign(points[:, 0].mean())
            yield name + ("-L" if side < 0 else "-R"), *frame(points), None


def outline(points):
    require(len(points) > 3 and points.shape[1] == 2, "insufficient perimeter")
    hull = ConvexHull(points)
    return points[hull.vertices], float(hull.area)


def chamber(skin, cloth):
    """Mean support difference follows from Cauchy's perimeter identity."""
    inner, b = outline(skin)
    outer, w = outline(cloth)
    require(b > 1.0 and w > 1.0, "empty ring")
    hull = ConvexHull(outer)
    inside = (inner @ hull.equations[:, :2].T + hull.equations[:, 2]).max() <= 1.0e-5

    def path(x):
        return [np.vstack([x, x[0]])]

    points = sampled(path(skin), 0.5)[:-1]
    observed = distances(path(cloth), points)
    bridge = distances(path(inner), points)
    return dict(
        bodyHullMm=b,
        clothHullMm=w,
        bodyHullInside=bool(inside),
        meanSupportExcessMm=float((w - b) / (2 * np.pi)),
        maxInPlaneGapMm=float(observed.max()),
        maxHullBridgeMm=float(bridge.max()),
        maxPlanarGapErrorBoundMm=0.25,
        bodyHull=inner.tolist(),
        clothHull=outer.tolist(),
    )


def compare_report(report, name, centre, axes, skin, body, worn, rest, extension, gauges):
    """Check the web gauge, including which side is shown and the traced body."""
    from scipy.optimize import linear_sum_assignment

    key, _, side = name.partition("-")
    rows = [r for r in report["bands"] if r["key"] == key and r["side"] == side]
    require(len(rows) == 1 and rows[0]["level"] == 0.0, "missing oblique gauge " + name)
    a = rows[0]
    plane = a["plane"]
    near(centre, plane["origin"], name + " centre", 1.0e-6)
    near(axes.T, [plane[k] for k in ("horizontal", "normal", "forward")], name + " frame", 1.0e-7)
    near(
        [body, worn, rest, extension],
        [a["body"], a["worn"], a["relaxed"], a["extension"]],
        name + " integrated section",
        1.0e-6,
    )
    for mm, g in gauges.items():
        h = a["local"]["mm" + mm]
        near(
            [g["minExtension"], g["maxExtension"]],
            [h["min"], h["max"]],
            name + " moving gauge",
            1.0e-6,
        )
    # The UI uses a different traversal order. Match every displayed
    # body edge once, allowing reversal but not omission or duplication.
    shown = np.array(a["skin"])
    require(shown.shape == (len(skin), 4), name + " body segments")
    m = skin[:, :, [0, 2]]
    mismatch = np.minimum(
        *(norm(shown[:, None] - p.reshape(-1, 4)[None, :]) for p in (m, m[:, ::-1]))
    )
    i, j = linear_sum_assignment(mismatch)
    require(mismatch[i, j].max() < 1.0e-6, name + " incorrect display curve")


def measure(trial, brief=False, *, additional_pose=None):
    report = trial["report"]
    body = xyz(trial["contact"], "bodyXYZ")
    bodytri = index(trial["contact"], "bodyIndex")
    compare = additional_pose is None
    garment = xyz(trial["closed"], "xyz") if compare else additional_pose
    tri = index(trial["closed"])
    paper = trial["paper"]
    reference = index(paper)
    rest = np.array(paper["xy"]).reshape(-1, 2)
    owners = np.asarray(paper["panelPerFace"])
    law = report["materialNPerM"]
    output = {}
    for name, origin, axes, torso in plane_series(trial, body):
        if brief and torso:
            continue
        u = (body - origin) @ axes
        v = (garment - origin) @ axes
        _, bare, _ = section_segments(u, bodytri, u, bodytri, 0.0, through=[0.0, 0.0])
        faces, space, material = section_segments(v, tri, rest, reference, 0.0, through=[0.0, 0.0])
        near(space[:, 1], np.roll(space[:, 0], -1, axis=0), "broken garment cross-section", 1.0e-6)
        near(bare[:, 1], np.roll(bare[:, 0], -1, axis=0), "broken body cross-section", 1.0e-6)
        y = v[tri[faces]]
        q = rest[reference[faces]]
        d = space[:, 1] - space[:, 0]
        span = norm(d)
        raw = norm(material[:, 1] - material[:, 0])
        gradient = np.linalg.solve(q[:, 1:] - q[:, :1], y[:, 1:] - y[:, :1])
        near(
            (material[:, 1:] - material[:, :1]) @ gradient, d[:, None], "wrong material gauge", 1.0e-6
        )
        keep = span > 1.0e-7
        line = tension(gradient[keep], d[keep] / span[keep, None], law)
        delta = span.sum() / raw.sum() - 1
        if compare and torso:
            near(delta, torso["extension"], "different torso gauge", 1.0e-5)
        gauges = {str(n): moving_arcs(span[keep], raw[keep], line, n) for n in (30, 60)}
        relaxed = float(raw.sum())
        circumference = float(norm(bare[:, 1] - bare[:, 0]).sum())
        if compare and not torso and "bands" in report:
            compare_report(
                report,
                name,
                origin,
                axes,
                bare,
                circumference,
                float(span.sum()),
                relaxed,
                delta,
                gauges,
            )
        if brief:
            output[name] = dict(
                extension=float(delta),
                wornMm=float(span.sum()),
                relaxedMm=relaxed,
                skinMm=circumference,
            )
            continue
        cross = chamber(bare[:, 0][:, [0, 2]], space[:, 0][:, [0, 2]])
        record = dict(
            **cross,
            originMm=origin.tolist(),
            basis=axes.tolist(),
            relaxedMm=relaxed,
            wornMm=float(span.sum()),
            extension=float(delta),
            skinMm=circumference,
            hullExtension=cross["bodyHullMm"] / relaxed - 1.0,
            tensionNPerM=float(np.average(line, weights=span[keep])),
            gauges=gauges,
            body=bare[:, 0][:, [0, 2]].tolist(),
            sewn=space[:, 0][:, [0, 2]].tolist(),
            face=faces.tolist(),
            panels=[paper["panels"][k] for k in owners[faces]],
            restSegments=material.tolist(),
        )
        output[name] = record
    scope = {k: v for k, v in output.items() if "-" in k or k == "neck"}
    require(len(scope) == 19, "incomplete oblique gauges")
    tight = []
    current = trial.get("format") in ("ZF-SEWN-3", "ZF-SEWN-4")
    if current:
        tight = [k[-1] for k in ("ankle-L", "ankle-R") if 0.18 < scope[k]["extension"] <= 0.5]
    failures = [
        k
        for k, r in scope.items()
        if not 0.03 <= r["extension"] <= (0.5 if current and k in ("ankle-L", "ankle-R") else 0.18)
    ]
    if current and compare:
        require(report.get("tightAnkles") == tight, "incorrect tight ankle declaration")
    if compare and ("bands" in report or "bandPass" in report):
        require(
            len(report["bands"]) == 19 and report["bandPass"] == (not failures),
            "incorrect band screen",
        )
    if brief:
        return dict(rows=scope, failed=failures, tightAnkles=tight, passed=not failures)
    return dict(
        template=report["template"],
        sections=output,
        labels=paper["panels"],
        failed=failures,
        tightAnkles=tight,
        browserCompared=compare and "bands" in report,
        passed=not failures,
        bodyContainedInAllHulls=all(q["bodyHullInside"] for q in output.values()),
        pressureVerified=False,
        productionReady=False,
    )


def process(prefix):
    path = Path(prefix + ".trial.json")
    data = measure(json.loads(path.read_text()))
    write(Path(prefix + ".sections.json"), data)
    for side in ("L", "R"):
        a = data["sections"]["ankle-" + side]
        print(
            prefix,
            side,
            "ankle",
            round(a["extension"] * 100, 2),
            "%, hull",
            round(a["hullExtension"] * 100, 2),
            "%, mean support difference",
            round(a["meanSupportExcessMm"], 2),
            "mm",
            flush=True,
        )


if __name__ == "__main__":
    for prefix in sys.argv[1:]:
        process(prefix)

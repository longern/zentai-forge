"""Compare hand-read front marks to independent surface projections.

The image measurements are observations in the two source coordinate
systems. The browser never gets these data. Visibility is tested with
orthographic rays on each solved mesh, not inferred on the photograph.
"""

import json
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent


def norm(v):
    return np.linalg.norm(v, axis=-1)


def registration(p, d):
    u = p.mean(0)
    v = d.mean(0)
    a = p - u
    b = d - v
    # Orientation preserving similarity. No local warp or homography.
    m = (a * b).sum()
    h = (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum()
    M = np.array([[m, h], [-h, m]]) / (a * a).sum()
    return M, v - u @ M


def closest(points, target):
    delta = np.diff(points, axis=0)
    t = np.clip(
        ((target - points[:-1]) * delta).sum(1) / np.maximum(1e-12, (delta * delta).sum(1)), 0, 1
    )
    projected = points[:-1] + delta * t[:, None]
    shift = norm(target - projected)
    i = shift.argmin()
    return float(i + t[i]), float(shift[i]), projected[i]


def ray_test(faces, names):
    """+Z is towards the viewer. A back face is not a visible match."""
    p = faces[:, 0]
    d = faces[:, 1:] - p[:, None, :]
    cross = np.cross(d[:, 0], d[:, 1])
    cosine = cross[:, 2] / np.maximum(norm(cross), 1e-14)
    valid = np.flatnonzero(np.abs(cross[:, 2]) > 1e-10)
    inv = np.linalg.inv(d[valid, :, :2])
    lo, hi = faces[valid, :, :2].min(1), faces[valid, :, :2].max(1)

    def cast(face, bary):
        q = bary @ faces[face]
        ix = np.flatnonzero(((lo - 1e-7 <= q[:2]) & (q[:2] <= hi + 1e-7)).all(1))
        f = valid[ix]
        u = np.einsum("ki,kij->kj", q[:2] - p[f, :2], inv[ix])
        w = np.c_[1 - u.sum(1), u]
        z = (faces[f, :, 2] * w).sum(1)
        obstruct = np.flatnonzero((w.min(1) > -1e-7) & (z > q[2] + 1e-4))
        top = obstruct[z[obstruct].argmax()] if len(obstruct) else None
        return dict(
            face=int(face),
            bary=bary.tolist(),
            positionMm=q.tolist(),
            frontCosine=float(cosine[face]),
            occluder=names[f[top]] if top is not None else None,
            occlusionMm=float(z[top] - q[2]) if top is not None else 0,
            visible=bool(cosine[face] > 0 and top is None),
        )

    return cast


def trunk_frame(torso):
    """Local right/down axes. Free lays can translate and turn on the table."""
    top, base = np.asarray(torso)
    down = base - top
    if not np.isfinite(down).all() or norm(down) < 1.0e-7:
        raise ValueError("coincident trunk anchors")
    u, v = down / norm(down)
    return base, np.array([[v, u], [-u, v]])


def hip_axes(torso, cloth):
    """Intersect the front panel at a fixed distance above the crotch.

    Use the actual edge crossings, without a density-weighted cloud of
    vertices or an implicit symmetry axis fixed to the camera origin.
    """
    centre, A = trunk_frame(torso)
    x = (cloth - centre) @ A
    h = -77.5
    i, j = np.nonzero((x[:, :, 1] < h) != (np.roll(x[:, :, 1], -1, axis=1) < h))
    q = x[i, j]
    d = x[i, (j + 1) % 3] - q
    xs = q[:, 0] + (h - q[:, 1]) * d[:, 0] / d[:, 1]
    if not len(xs) or not xs.min() < 0.0 < xs.max():
        raise ValueError("no hip section through the trunk")
    return np.array([[0.5 * xs.min(), h], [0.5 * xs.max(), h]]) @ A.T + centre


def reference_points(trial, plate, observations):
    paper = trial["paper"]
    sheets = paper["panels"]
    owners = np.array(paper["panelPerFace"])
    triangles = np.array(paper["index"]).reshape(-1, 3)
    material = np.array(paper["referencePx"]).reshape(-1, 2)
    mapping = np.array(paper["paperToSewn"])
    v = np.array(plate["xyz"]).reshape(-1, 3)[mapping]
    visibility = ray_test(v[triangles], np.asarray(sheets)[owners])
    xy = v[:, :2] * [1, -1]
    seams = {s["key"]: np.array(s["pairedPaperIds"]).reshape(-1, 2) for s in paper["seams"]}

    def end(tag, i):
        return xy[seams[tag][i]].mean(0)

    sh = [end("frontArm-" + s, 0) for s in "LR"]
    fork = end("seat", -1)
    axes = {"torso": np.vstack((np.mean(sh, 0), fork))}
    hip = hip_axes(axes["torso"], xy[triangles[owners == sheets.index("M")]])
    for i, side in enumerate("LR"):
        axes["arm" + side] = np.vstack((sh[i], end("finger4-" + side, -1)))
        axes["leg" + side] = np.vstack((hip[i], end("footOuter-" + side, -1)))
    transforms = {
        k: registration(ab, np.array(observations["segments"][k])) for k, ab in axes.items()
    }
    # Interpolate by actual paper face, without jumping across a seam.
    by_panel = {}

    def locate(name, point, check=False):
        if name not in by_panel:
            ids = np.flatnonzero(owners == sheets.index(name))
            face = triangles[ids]
            q = material[face]
            by_panel[name] = face, q, np.linalg.inv(q[:, 1:] - q[:, :1]), ids
        face, q, inv, ids = by_panel[name]
        uv = np.einsum("ki,kij->kj", point - q[:, 0], inv)
        w = np.c_[1 - uv.sum(1), uv]
        j = w.min(1).argmax()
        if w[j].min() < -0.001:
            raise ValueError((name, point, "outside sheet"))
        point = w[j] @ xy[face[j]]
        return (point, visibility(ids[j], w[j])) if check else point

    rows = []
    for o in observations["landmarks"]:
        name, x, y = o["paper"]
        position, ray = locate(name, [x, y], True)
        M, t = transforms[o["region"]]
        pred = position @ M + t
        target = np.array(o["photo"])
        entry = dict(
            **o,
            flat=position.tolist(),
            expected=pred.tolist(),
            delta=(pred - target).tolist(),
            error=float(norm(pred - target)),
            ray=ray,
        )
        if "crossBand" in o:
            a, c, b = np.array(o["crossBand"])
            points = np.vstack([np.linspace(a, c, 29), np.linspace(c, b, 29)[1:]])
            samples = [locate(name, pt, True) for pt in points]
            path = np.array([pt for pt, _ in samples]) @ M + t
            _, dist, near = closest(path, target)
            valid = [r["visible"] for _, r in samples]
            shown = [
                closest(path[i : i + 2], target)
                for i in range(len(path) - 1)
                if valid[i] and valid[i + 1]
            ]
            entry.update(
                bandProjection=path.tolist(),
                bandFaces=[r["face"] for _, r in samples],
                bandBary=[r["bary"] for _, r in samples],
                bandVisible=valid,
                distanceToVisibleBand=min(m[1] for m in shown) if shown else None,
                nearestVisible=min(shown, key=lambda v: v[1])[2].tolist() if shown else None,
                distanceToBand=dist,
                nearest=near.tolist(),
            )
        rows.append(entry)
    primary = [r for r in rows if r["primary"]]
    raw = np.array([r["flat"] for r in primary])
    ref = np.array([r["photo"] for r in primary])
    M, t = registration(raw, ref)
    for r in rows:
        q = np.array(r["flat"]) @ M + t
        r.update(globalProjection=q.tolist(), globalError=float(norm(q - r["photo"])))

    def describe(values):
        return dict(zip(("median", "p95", "max"), np.percentile(values, [50, 95, 100]).tolist()))

    return dict(
        landmarks=rows,
        count=len(primary),
        visible=sum(r["ray"]["visible"] for r in primary),
        referenceAxes=observations["segments"],
        originalAxes={k: q.tolist() for k, q in axes.items()},
        scale={k: float(np.linalg.det(u) ** 0.5) for k, (u, b) in transforms.items()},
        pose=describe([r["error"] for r in primary]),
        visiblePose=describe([r["error"] for r in primary if r["ray"]["visible"]])
        if any(r["ray"]["visible"] for r in primary)
        else None,
        allMarks=describe([r["error"] for r in rows]),
        globalFitted=describe([r["globalError"] for r in primary]),
        movement=plate["history"],
    )


def tip_projections(xyz, faces, panel, paper, tips):
    """True nearest point on each triangle, including the edge projections."""
    q = xyz[faces]
    basis = q[:, 1:] - q[:, :1]
    inverse = np.linalg.inv(basis @ basis.transpose(0, 2, 1)) @ basis
    output = []
    for tip in tips:
        u = np.einsum("fij,fj->fi", inverse, tip - q[:, 0])
        bary = np.c_[1 - u.sum(1), u]

        def candidate(w):
            x = (w[:, :, None] * q).sum(1)
            distance = norm(x - tip)
            distance[w.min(1) < -1e-8] = np.inf
            j = distance.argmin()
            return float(distance[j]), int(j), w[j]

        candidates = [candidate(bary)]
        for i in range(3):
            j = (i + 1) % 3
            d = q[:, j] - q[:, i]
            t = np.clip(((tip - q[:, i]) * d).sum(1) / (d * d).sum(1), 0, 1)
            w = np.zeros_like(bary)
            w[:, i] = 1 - t
            w[:, j] = t
            candidates.append(candidate(w))
        distance, f, w = min(candidates, key=lambda r: r[0])
        output.append(
            dict(panel=panel[f], face=f, referencePx=(w @ paper[f]).tolist(), gapMm=distance)
        )
    return output


def paper_checks(trial):
    paper = trial["paper"]
    raw = np.array(paper["referencePx"]).reshape(-1, 2)
    current = np.array(paper["xy"]).reshape(-1, 2)
    mapping = np.array(paper["paperToSewn"])
    xyz = np.array(trial["closed"]["xyz"]).reshape(-1, 3)
    seams = {s["key"]: np.array(s["pairedPaperIds"]).reshape(-1, 2) for s in paper["seams"]}
    result = []

    def measure(key, label, a, b, kind):
        pair = seams[key]
        first, second = pair.T
        u, d, _ = closest(raw[first], a)
        v, e, _ = closest(raw[second], b)
        seq = np.arange(len(pair))

        def at(x, i):
            return np.array([np.interp(i, seq, z) for z in x.T])

        def distance(x):
            arc = np.r_[0, norm(np.diff(x[second], axis=0)).cumsum()]
            return abs(float(np.interp(u, seq, arc) - np.interp(v, seq, arc)))

        surface = xyz[mapping[first]]
        result.append(
            dict(
                key=key,
                group=label,
                source=kind,
                a=a,
                b=b,
                missPx=distance(raw),
                maxSnapPx=max(d, e),
                missMm=distance(current),
                distance3dMm=float(norm(at(surface, u) - at(surface, v))),
                placed=at(surface, u).tolist(),
                opposite=at(raw[second], u).tolist(),
            )
        )

    for side in "LR":

        def reflect(q):
            return [1174 - q[0], q[1]] if side == "R" else q

        for tag, label, a, b in json.loads((root / "observed.json").read_text()):
            measure(
                tag + "-" + side,
                label,
                reflect(a),
                reflect(b),
                "calibration" if side == "L" else "mirrored",
            )
        for j, (a, b) in enumerate(
            [
                ([134, 650], [322, 540]),
                ([154, 666], [341, 517]),
                ([176, 674], [365, 509]),
                ([199, 663], [393, 525]),
            ]
        ):
            measure(
                "finger" + str(j * 2) + "-" + side,
                "tip" + str(j),
                reflect(a),
                reflect(b),
                "structural",
            )
    for i, a in enumerate([[107, 1075], [104, 1148], [101, 1177], [99, 1264]]):
        measure("spine", "spine" + str(i), a, [1174 - a[0], a[1]], "symmetry")
    body = np.array(trial["contact"]["bodyXYZ"]).reshape(-1, 3)
    tips = json.loads((root / "../../src/engine/fingertips.json").read_text())
    labels = ["thumb", "finger6", "finger4", "finger2", "finger0"]
    nodes = [seams[labels[t["finger"]] + "-" + t["side"]][-1, 0] for t in tips]
    dist = norm(xyz[mapping[nodes], None] - body[[t["vertex"] for t in tips]])
    labels = [paper["panels"][i] for i in paper["panelPerFace"]]
    projections = tip_projections(
        xyz,
        np.array(trial["closed"]["index"]).reshape(-1, 3),
        labels,
        raw[np.array(paper["index"]).reshape(-1, 3)],
        body[[t["vertex"] for t in tips]],
    )
    return dict(
        checks=result,
        tipProjections=projections,
        seamEndToTipMm=np.diag(dist).tolist(),
        tipNearestMatch=(dist.argmin(1) == np.arange(len(nodes))).tolist(),
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Specify case file prefix without .trial.json")
    prefix = sys.argv[1]
    trial = json.loads(Path(prefix + ".trial.json").read_text())
    plate = json.loads(Path(prefix + ".plate.json").read_text())
    observations = json.loads((root / "front.json").read_text())
    report = reference_points(trial, plate, observations)
    report["standing"] = reference_points(
        trial, dict(xyz=trial["closed"]["xyz"], history=[]), observations
    )
    report.update(paper_checks(trial))
    Path(prefix + ".photo.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(
        "18 marks",
        report["pose"],
        "visible (plate, standing)",
        report["visible"],
        report["standing"]["visible"],
        "tip-to-fabric gaps (mm)",
        np.round([p["gapMm"] for p in report["tipProjections"]], 2),
    )
    for row in report["landmarks"]:
        if "distanceToBand" in row:
            print(row["name"], round(row["error"], 2), round(row["distanceToBand"], 2))

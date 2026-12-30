"""Is the paper rim even covered by the original illustration?

The coloured outline is a reference drawing, not an approved cutting edge.
Two tests are deliberately separate. One samples the actual signed inset
of the net in the same registration. The second is a necessary condition
that holds even after translating each part independently. No uniform
seam allowance, production scale or artwork correction is assumed.
"""

import argparse
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, cKDTree
from matplotlib.path import Path as Path2D

from accept import write, root
from envelope import boundary
from verify import require, norm, index, near


def polygon(path, tolerance=0.01):
    """Flatten absolute cubic subpaths with a uniform pointwise bound in px.

    Subtract the degree-raised chord from the Bezier. By convexity the
    largest control difference bounds the error at every parameter.
    """
    require(0 < tolerance <= 1.0, "invalid outline tolerance")
    words = iter(path.split())

    def point():
        a = np.array([float(next(words)), float(next(words))])
        require(np.isfinite(a).all(), "invalid path")
        return a

    require(next(words) == "M", "not a single outline")
    result = [point()]

    def cubic(a, b, c, d, depth=0):
        require(depth < 32, "invalid cubic")
        if max(norm(b - (2 * a + d) / 3), norm(c - (a + 2 * d) / 3)) <= tolerance:
            result.append(d)
            return
        ab, bc, cd = (a + b) / 2, (b + c) / 2, (c + d) / 2
        x, y = (ab + bc) / 2, (bc + cd) / 2
        m = (x + y) / 2
        cubic(a, ab, x, m, depth + 1)
        cubic(m, y, cd, d, depth + 1)

    for op in words:
        if op == "L":
            result.append(point())
        elif op == "C":
            cubic(result[-1], point(), point(), point())
        elif op == "Z":
            require(next(words, None) is None, "multiple outlines")
            break
        else:
            raise ValueError("unsupported reference command " + op)
    else:
        raise ValueError("unclosed illustration")
    if np.array_equal(result[-1], result[0]):
        result.pop()
    pts = np.array(result)
    require(
        len(pts) >= 3 and np.all(norm(pts - np.roll(pts, 1, axis=0)) > 0), "bad diagram perimeter"
    )
    return pts


def signed_distances(points, outline):
    """Positive inside the illustration. Measured on the flattened outline."""
    u = outline
    v = np.roll(u, -1, axis=0) - u
    d = np.sum(v * v, axis=1)
    answer = []
    for chunk in np.array_split(points, max(1, (len(points) + 127) // 128)):
        delta = chunk[:, None] - u
        t = np.clip((delta * v).sum(-1) / d, 0.0, 1.0)
        answer.extend(np.sqrt(np.sum((delta - v * t[:, :, None]) ** 2, axis=-1).min(1)))
    return np.where(Path2D(outline).contains_points(points), 1.0, -1.0) * answer


def translation_bound(x, outline, error):
    """Maximum possible constant inset, using only necessary support planes.

    For each outward unit n, any permitted translation t and inset r have
    n.t+r <= max(n.outline) + error - max(n.x). A nonnegative combination
    of these inequalities that cancels t remains valid for every translation.
    Convexification ignores concavities so a positive bound is inconclusive.
    """
    faces = ConvexHull(outline).equations
    normals = faces[:, :2]
    near(norm(normals), 1.0, "non-unit support", 1.0e-9)
    rhs = (outline @ normals.T).max(0) + error - (x @ normals.T).max(0)
    A = np.c_[normals, np.ones(len(normals))]
    opt = linprog([0.0, 0.0, -1.0], A_ub=A, b_ub=rhs, bounds=[(None, None)] * 3, method="highs")
    require(opt.success and np.max(A @ opt.x - rhs) < 1.0e-6, "uncertain translation bound")
    weight = -opt.ineqlin.marginals
    keep = np.flatnonzero(weight > 0.0)
    return certify(
        x,
        outline,
        error,
        dict(normals=normals[keep].tolist(), weights=weight[keep].tolist(), candidate=opt.x.tolist()),
    )


def certify(x, outline, error, proof):
    """Re-evaluate all directions, without using a linear program."""
    n = np.asarray(proof["normals"], float)
    weight = np.asarray(proof["weights"], float)
    candidate = np.asarray(proof["candidate"], float)
    require(
        weight.ndim == 1
        and len(weight) >= 2
        and np.all(weight > 0.0)
        and n.shape == (len(weight), 2)
        and np.isfinite(candidate).all()
        and candidate.shape == (3,),
        "bad dual certificate",
    )
    near(norm(n), 1.0, "normalization", 1.0e-9)
    near(weight.sum(), 1.0, "translation sum", 1.0e-9)
    near(weight @ n, 0.0, "translation equilibrium", 1.0e-9)
    rhs = (outline @ n.T).max(0) + error - (x @ n.T).max(0)
    dual = float(weight @ rhs / weight.sum())
    near(candidate[2], dual, "translation bound", 1.0e-5)
    # Bound roundoff of the weighted translation term too. With the
    # inset at least candidate[2], any admissible t is bounded by the
    # two sketches' extents and the magnitude of this lower estimate.
    radius = float(norm(outline).max() + norm(x).max() + abs(candidate[2]) + error + 1.0)
    upper = dual + radius * norm(weight @ n) / weight.sum() + 1.0e-6
    return dict(upperMm=float(upper), requiresNewOutline=bool(upper < 0), dual=proof)


def samples(line, step):
    length = norm(line[:, 1] - line[:, 0])
    require(length.min() > 0 and step > 0, "empty paper edge")
    count = np.ceil(length / step).astype(int)
    idx = np.repeat(np.arange(len(count)), count)
    at = np.arange(len(idx)) - np.repeat(count.cumsum() - count, count)
    t = (at + 0.5) / count[idx]
    dm = length[idx] / count[idx]
    points = line[idx, 0] + (line[idx, 1] - line[idx, 0]) * t[:, None]
    return points, dm


def halves(a, b):
    # Binary tree with a fixed reconstruction rule. Each leaf records a
    # *single* paper witness. Replay can discard the numerical search.
    axis = np.argmax(b - a)
    p = a.copy()
    q = b.copy()
    p[axis] = q[axis] = (a[axis] + b[axis]) / 2
    return ((a, q), (p, b))


def translation_search(line, outer, error, guess, step=0.3, cap=800):
    """Cover the complete translation box, including concave regions.

    A negative signed distance at one point excludes an entire disk of
    translations. A positive example needs a *lower* bound over the full
    paper perimeter. Neither result licenses a different print registration.
    """
    a = outer.min(0) - error - line[:, 0].min(0)
    b = outer.max(0) + error - line[:, 0].max(0)
    if np.any(b < a):
        return dict(result="excluded", tree=[], stepMm=step)
    points, dm = samples(line, step)
    grid = 0.18
    tree = cKDTree(samples(np.stack([outer, np.roll(outer, -1, axis=0)], axis=1), grid)[0])
    margin = error + grid / 2 + 1.0e-6
    # Only a distance accelerator. Every claimed result is checked with
    # exact point-to-segment distances on the reference polygon below.
    path = Path2D(outer)

    def score(y):
        return np.where(path.contains_points(y), 1.0, -1.0) * tree.query(y)[0]

    best = -np.inf
    best_t = None
    active = set()

    def consider(c):
        nonlocal best, best_t
        d = score(points + c)
        i = int(d.argmin())
        active.add(i)
        value = float((d - dm / 2).min())
        if value > best:
            best = value
            best_t = c
        return i, d[i]

    for t in (np.zeros(2), np.asarray(guess), (a + b) / 2):
        consider(t)
    stack = [(a, b)]
    records = []
    excluded = []
    while best <= margin and stack and len(records) < cap:
        lo, hi = stack.pop()
        c = (lo + hi) / 2
        width = norm(hi - lo) / 2
        ids = sorted(active)
        v = score(points[ids] + c)
        k = int(v.argmin())
        i, d = ids[k], v[k]
        if d + margin + width >= 0.0:
            i, d = consider(c)
        if d + margin + width < 0.0:
            records.append(i)
            excluded.append(float(-d - margin - width))
        else:
            if width < margin:
                break
            records.append(-1)
            stack.extend(halves(lo, hi))
    if best > margin:
        return dict(result="example", stepMm=step, translationMm=best_t.tolist())
    if not stack and len(records) == 2 * len(excluded) - 1:
        return dict(result="excluded", tree=records, stepMm=step)
    return dict(result="unresolved", stepMm=step)


def verify_search(line, outer, error, record):
    step = record["stepMm"]
    require(0.0 < step <= 0.5 and 0.0 <= error < 0.1, "invalid resolution")
    points, dm = samples(line, step)
    if record["result"] == "example":
        p = np.asarray(record["translationMm"], float)
        require(p.shape == (2,) and np.isfinite(p).all(), "invalid translation")
        d = signed_distances(points + p, outer)
        bound = float((d - 0.5 * dm - error).min())
        require(bound > 0.0, "paper rim not contained")
        return {**record, "minimumGuaranteedMm": bound}
    if record["result"] == "unresolved":
        return record
    require(record["result"] == "excluded", "invalid certificate")
    a = outer.min(0) - error - line[:, 0].min(0)
    b = outer.max(0) + error - line[:, 0].max(0)
    stack = [] if np.any(b < a) else [(a, b)]
    trials = []
    radii = []
    for i in record["tree"]:
        require(type(i) is int and -1 <= i < len(points) and len(stack) > 0, "invalid witness")
        lo, hi = stack.pop()
        if i < 0:
            stack.extend(halves(lo, hi))
        else:
            trials.append(points[i] + (lo + hi) / 2)
            radii.append(norm(hi - lo) / 2)
    require(not stack, "incomplete translation proof")
    if trials:
        worst = signed_distances(np.asarray(trials), outer) + error + np.asarray(radii)
        require(worst.max() < -1.0e-7, "non-excluding cell")
    return {**record, "excludedBoxes": len(trials)}


def panel(x, edges, outer, error, step):
    line = x[edges]
    points, dm = samples(line, step)
    gap = signed_distances(points, outer)
    # Each arc is a straight paper interval. Signed distance changes by
    # at most its length. Include the cubic flattening tolerance too.
    tolerance = error + 0.5 * dm
    lower = gap - tolerance
    upper = gap + tolerance
    outside = [float(dm[upper < 0].sum()), float(dm[lower < 0].sum())]
    minimum = int(np.argmin(gap))
    bound = translation_bound(x[np.unique(edges)], outer, error)
    if lower.min() > 0.0:
        moved = dict(
            result="example",
            minimumGuaranteedMm=float(lower.min()),
            translationMm=[0.0, 0.0],
            stepMm=step,
        )
    else:
        record = translation_search(line, outer, error, bound["dual"]["candidate"][:2])
        moved = verify_search(line, outer, error, record)
    return dict(
        rimMm=float(dm.sum()),
        outsideMm=outside,
        translatedRim=moved,
        minimumMm=[float(lower.min()), float(gap.min() + error)],
        criticalMm=points[minimum].tolist(),
        translation=bound,
    )


def outline_test(trial, paths, step=0.5, tolerance=0.01):
    p = trial["paper"]
    scale = trial["report"]["mmPerPixel"]
    original = np.array(p["referencePx"]).reshape(-1, 2) * scale
    actual = np.array(p["xy"]).reshape(-1, 2)
    t = index(p)
    labels = p["panels"]
    part = np.asarray(p["panelPerFace"])
    require(set(labels) == set(paths) and len(labels) == len(paths) == 11, "unmatched regions")
    results = {}
    for i, name in enumerate(labels):
        edges = boundary(t[part == i], len(actual))
        outer = polygon(paths[name], tolerance) * scale
        results[name] = {
            k: panel(x, edges, outer, scale * tolerance, step)
            for k, x in (("source", original), ("graded", actual))
        }
    return dict(
        template=trial["report"]["template"],
        mmPerPx=scale,
        stepMm=step,
        tolerancePx=tolerance,
        pieces=results,
        artworkRotated=False,
        seamAllowanceAssumed=False,
        cuttingLineVerified=False,
        productionReady=False,
    )


def audit_report(trial, report, path):
    """Replay the witness addresses on the actual paper without optimizing."""
    require(report["regionsSHA256"] == sha256(path.read_bytes()).hexdigest(), "stale illustration")
    paths = json.loads(path.read_text())
    p = trial["paper"]
    scale = trial["report"]["mmPerPixel"]
    require(
        report["mmPerPx"] == scale
        and report["template"] == trial["report"]["template"]
        and report["tolerancePx"] == 0.01
        and report["stepMm"] == 0.5
        and not report["seamAllowanceAssumed"]
        and not report["artworkRotated"]
        and not report["cuttingLineVerified"]
        and not report["productionReady"],
        "extent assumptions",
    )
    require(
        set(paths) == set(p["panels"]) == set(report["pieces"]) and len(paths) == 11, "missing piece"
    )
    material = {
        "source": np.array(p["referencePx"]).reshape(-1, 2) * scale,
        "graded": np.array(p["xy"]).reshape(-1, 2),
    }
    summary = {}
    for k, x in material.items():
        reviewed = {"excluded": [], "example": [], "unresolved": []}
        outside = np.zeros(2)
        total = 0.0
        for i, name in enumerate(p["panels"]):
            edges = boundary(index(p)[np.array(p["panelPerFace"]) == i], len(x))
            outer = polygon(paths[name], 0.01) * scale
            row = report["pieces"][name][k]
            item = row["translatedRim"]
            r = verify_search(x[edges], outer, scale * 0.01, item)
            if item["result"] == "example":
                near(
                    r["minimumGuaranteedMm"],
                    item["minimumGuaranteedMm"],
                    "translation margin",
                    1.0e-9,
                )
            if item["result"] == "excluded":
                require(
                    r.get("excludedBoxes") == item.get("excludedBoxes"),
                    "incomplete translation certificate",
                )
            hull = certify(x[np.unique(edges)], outer, scale * 0.01, row["translation"]["dual"])
            require(hull == row["translation"], "support records")
            if item["result"] == "example":
                require(hull["upperMm"] >= r["minimumGuaranteedMm"], "impossible translation")
            span = norm(x[edges[:, 1]] - x[edges[:, 0]]).sum()
            lo, hi = row["outsideMm"]
            require(0 <= lo <= hi <= span + 1.0e-6, "invalid protrusion")
            near(span, row["rimMm"], "rim length", 1.0e-6)
            points, dm = samples(x[edges], 0.5)
            dist = signed_distances(points, outer)
            e = scale * 0.01
            lower = dist - (e + dm / 2)
            upper = dist + (e + dm / 2)
            near(row["outsideMm"], [dm[upper < 0].sum(), dm[lower < 0].sum()], "uncovered rim")
            near(row["minimumMm"], [lower.min(), dist.min() + e], "signed inset")
            near(row["criticalMm"], points[dist.argmin()], "location of narrowest margin")
            total += span
            outside += row["outsideMm"]
            reviewed[item["result"]].append(name)
        summary[k] = dict(**reviewed, rimMm=float(total), outsideMm=outside.tolist())
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix", type=Path, nargs="+")
    args = parser.parse_args()
    path = root / "src/engine/regions.json"
    drawings = json.loads(path.read_text())
    for item in args.prefix:
        report = outline_test(json.loads(item.with_suffix(".trial.json").read_text()), drawings)
        report["regionsSHA256"] = sha256(path.read_bytes()).hexdigest()
        write(item.with_suffix(".extent.json"), report)
        for tag in ("source", "graded"):
            z = [q[tag] for q in report["pieces"].values()]
            print(
                item,
                tag,
                "outside mm",
                np.sum([v["outsideMm"] for v in z], axis=0).round(1),
                "requiring changes even after translation",
                sum(v["translatedRim"]["result"] == "excluded" for v in z),
            )

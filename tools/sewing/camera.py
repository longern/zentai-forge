"""Can camera perspective alone reconcile a fixed table pose with the photograph?

Grant an *arbitrary* linear projective camera and positive depth at each
landmark. Intrinsics, foreshortening, and which side of the cloth would
be visible are deliberately unrestricted. The camera gets to see all
targets. A failed test rules out that particular rigid pose for those
material addresses. It cannot rule out another lay, a different point
identification, or non-projective lens distortion.

For homogeneous points X and image targets u, any such camera gives
numerators N and depths d in col(X). Let each column of (v,h) lie in
ker(X'). Then sum v_i . (N_i-u_i*d_i) = sum d_i*(h_i-u_i . v_i).
If every h_i-u_i . v_i > r*||v_i||, at least one miss exceeds r.
Use a cutting-plane LP to search for a witness. Only small rational
matrix operations and inequalities are needed to verify it.
"""

from fractions import Fraction
from itertools import combinations
from pathlib import Path
import json

import numpy as np
from scipy.linalg import qr
from scipy.optimize import linprog

from accept import write
from verify import require, norm


def exact_rows(X):
    return [[Fraction(float(v)) for v in row] for row in X]


def complete(X, chosen, values):
    """Four rational pivot rows recover the nullspace entries exactly."""
    rows = exact_rows(X)
    data = exact_rows(values)
    n, m = X.shape
    k = values.shape[1]
    require(
        len(chosen) == len(set(chosen)) == m and set(chosen) <= set(range(n)),
        "invalid certificate basis",
    )
    other = [i for i in range(n) if i not in chosen]
    a = [
        [rows[i][j] for i in chosen]
        + [-sum(rows[i][j] * data[i][f] for i in other) for f in range(k)]
        for j in range(m)
    ]
    for j in range(m):
        pivot = max(range(j, m), key=lambda i: abs(a[i][j]))
        require(a[pivot][j] != 0, "singular certificate basis")
        a[j], a[pivot] = a[pivot], a[j]
        a[j] = [q / a[j][j] for q in a[j]]
        for i in range(m):
            if j != i:
                a[i] = [q - a[i][j] * r for q, r in zip(a[i], a[j])]
    for i, row in zip(chosen, a):
        # The pivot values are redundant. Check their supplied approximation, too.
        require(
            max(abs(float(u - v)) for u, v in zip(data[i], row[m:])) < 1.0e-7,
            "wrong nullspace coordinates",
        )
        data[i] = row[m:]
    return data


def lower(X, u, radius, certificate):
    """No call to the numerical optimizer is required for this check."""
    q = np.asarray(certificate["null"], float)
    require(q.shape == (len(u), 3) and np.isfinite(q).all() and radius > 0.0, "invalid witness")
    w = complete(X, certificate["basis"], q)
    r = Fraction(float(radius))
    for (a, b, c), (x, y) in zip(w, exact_rows(u), strict=True):
        s = c - a * x - b * y
        require(s > 0 and s * s > r * r * (a * a + b * b), "inconclusive camera bound")


def upper(X, u, radius, camera):
    P = np.asarray(camera, float)
    require(P.shape == (3, X.shape[1]) and np.isfinite(P).all() and radius >= 0.0, "wrong camera")
    p = exact_rows(P)
    r = Fraction(float(radius))
    for row, (x, y) in zip(exact_rows(X), exact_rows(u), strict=True):
        a, b, d = [sum(v * w for v, w in zip(row, k)) for k in p]
        require(d > 0 and (a - d * x) ** 2 + (b - d * y) ** 2 <= (d * r) ** 2, "camera misses target")


def basis(x, u):
    require(
        x.ndim == 2
        and x.shape[1] in (2, 3)
        and len(x) >= x.shape[1] + 1
        and u.shape == (len(x), 2)
        and np.isfinite(x).all()
        and np.isfinite(u).all(),
        "unexpected point data",
    )
    X = np.c_[x, np.ones(len(x))]
    scale = X.std(0)
    scale[-1] = 1.0
    require(min(scale) > 0.0, "point set has a constant axis")
    B = np.diag(1.0 / scale)
    B[-1, :-1] = -x.mean(0) / scale[:-1]
    q = X @ B
    Q, R = np.linalg.qr(q)
    require(np.abs(R.diagonal()).min() > 1.0e-8, "projective rank deficiency")
    base = qr(q.T, pivoting=True)[2][: X.shape[1]].tolist()
    return X, Q, B @ np.linalg.inv(R), base


def search(x, u, *, accuracy=0.025):
    X, Q, inverse, base = basis(x, u)
    offset = u.mean(0)
    size = max(1.0, float(u.std()))
    target = (u - offset) / size
    n, m = X.shape
    # Average depth one fixes the homogeneous scale. A positive margin
    # for opposing directions already implies positive depths.
    average = np.r_[np.zeros(2 * m), Q.mean(0), 0.0]
    directions = np.vstack([np.eye(2), -np.eye(2)])
    angle = np.repeat(directions, n, axis=0)
    ids = np.tile(np.arange(n), 4)
    lo = 0.0
    hi = float(norm(u - offset).max() + 0.001)
    camera = np.zeros((3, m))
    camera[:, -1] = [*offset, 1.0]
    proof = None
    for attempt in range(84):
        if hi - lo < accuracy:
            break
        r = 0.5 * (lo + hi)
        # A linear relaxation is sufficient to *exclude* the midpoint.
        # An achievable upper bound uses actual Euclidean reprojection.
        c = -np.sum(angle * target[ids], 1) - r / size
        rows = np.c_[
            angle[:, 0, None] * Q[ids],
            angle[:, 1, None] * Q[ids],
            c[:, None] * Q[ids],
            np.ones(len(c)),
        ]
        result = linprog(
            np.r_[np.zeros(3 * m), -1.0],
            rows,
            np.zeros(len(c)),
            average[None],
            np.ones(1),
            bounds=(None, None),
            method="highs",
            options={"dual_feasibility_tolerance": 1.0e-9, "primal_feasibility_tolerance": 1.0e-9},
        )
        require(result.success, "camera feasibility search failed")
        P = result.x[:-1].reshape(3, m)
        s = Q @ P.T
        d = s[:, 2]
        z = s[:, :2] - d[:, None] * target
        radius = norm(z)
        if d.min() > 1.0e-7:
            miss = float((size * radius / d).max()) + 1.0e-6
            if miss < hi:
                camera = P @ inverse.T
                camera[:2] = camera[:2] * size + offset[:, None] * camera[2]
                hi = miss
        if result.fun > 1.0e-9:
            multiplier = np.maximum(0.0, -result.ineqlin.marginals)
            v = np.zeros((n, 2))
            np.add.at(v, ids, angle * multiplier[:, None])
            h = np.sum(v * u, axis=1) + r * np.bincount(ids, weights=multiplier, minlength=n)
            w = np.c_[v, h]
            w -= Q @ (Q.T @ w)
            candidate = dict(null=w.tolist(), basis=base)
            # The arithmetic check, not HiGHS' status, authorizes this update.
            lower(X, u, r, candidate)
            lo, proof = r, candidate
        elif hi > r + accuracy * 0.04:
            violated = radius > d * r / size + 1.0e-10
            active = np.where(violated & (radius > 1.0e-14))[0]
            require(len(active) > 0, "undetermined camera at zero depth")
            ids = np.r_[ids, active]
            angle = np.r_[angle, z[active] / radius[active, None]]
    require(0 <= lo <= hi and hi - lo <= accuracy, "camera bracket not closed")
    upper(X, u, hi, camera)
    return dict(
        axes=x.shape[1],
        lowerPx=lo,
        upperPx=hi,
        camera=camera.tolist(),
        witness=proof,
        iterations=attempt + 1,
    )


def trials(marks):
    # Count omitted addresses as unknown in *both* the image and the material.
    xyz = np.asarray([m["ray"]["positionMm"] for m in marks], float)
    observed = np.asarray([m["photo"] for m in marks], float)
    require(
        len(marks) == 18 and len(set(m["name"] for m in marks)) == len(marks),
        "photo evidence changed",
    )
    for dim, excluded in ((2, 0), (3, 0), (3, 1), (3, 2)):
        for ids in combinations(range(len(marks)), excluded):
            take = [k for k in range(len(marks)) if k not in ids]
            context = dict(omitted=list(ids), omittedNames=[marks[k]["name"] for k in ids])
            yield context, xyz[take, :dim], observed[take]


def solve(marks):
    rows = []
    for tag, x, u in trials(marks):
        rows.append(dict(**tag, **search(x, u, accuracy=0.075)))
    return dict(
        optimistic=True, marksUsedForCamera=True, poseVaried=False, calibratedCamera=False, sets=rows
    )


def certify(marks, record):
    """Read both witnesses from file. No re-fitting, even for omitted marks."""
    require(
        record["optimistic"]
        and record["marksUsedForCamera"]
        and not record["poseVaried"]
        and not record["calibratedCamera"],
        "changed camera test",
    )
    sizes = {}
    for (tag, x, u), test in zip(trials(marks), record["sets"], strict=True):
        dim = x.shape[1]
        require(
            dim == test["axes"] and all(v == test[k] for k, v in tag.items()), "missing camera subset"
        )
        X = np.c_[x, np.ones(len(x))]
        lo, hi = test["lowerPx"], test["upperPx"]
        require(0.0 <= lo <= hi and hi - lo <= 0.075, "incomplete perspective bounds")
        if lo:
            lower(X, u, lo, test["witness"])
        upper(X, u, hi, test["camera"])
        name = "plane" if dim == 2 else f"space{len(u)}"
        sizes.setdefault(name, []).append(test)
    summary = {}
    for key, group in sizes.items():
        best = min(group, key=lambda m: m["upperPx"])
        summary[key] = dict(
            count=len(group),
            lowerPx=min(s["lowerPx"] for s in group),
            upperPx=best["upperPx"],
            exampleOmissions=best["omittedNames"],
        )
    return summary


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, nargs="+")
    parser.add_argument("--audit-only", action="store_true")
    options = parser.parse_args()
    for c in options.cases:
        table = json.loads(c.with_suffix(".table.json").read_text())
        points = [r for r in table["photo"]["marks"] if r["primary"]]
        out = c.with_suffix(".camera.json")
        if not options.audit_only:
            write(out, solve(points))
        summary = certify(points, json.loads(out.read_text()))
        print(c, {k: round(v["lowerPx"], 3) for k, v in summary.items()}, flush=True)

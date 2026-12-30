"""Test the raw table pose with and without using the artwork as evidence.

For a prediction, infer ONE similarity from the available body axes. Do
not move individual limbs. For a separate impossibility test even let the
similarity see the held-out targets. A dual witness gives a lower bound
without trusting an optimizer status. This concerns the chosen static
fold, identifiable landmarks and an orthographic camera only.
"""

from pathlib import Path
import json
import sys

import numpy as np

from accept import write
from layout import root
from photo import registration, norm
from verify import require


def stats(d):
    require(len(d) > 0 and np.isfinite(d).all(), "no distances")
    return dict(zip(("median", "p95", "max"), map(float, np.percentile(d, [50, 95, 100]))))


def sampled(paths, step=0.75):
    """Uniform arclength sample locations, including both ends of every path."""
    out = []
    for path in paths:
        lengths = norm(np.diff(path, axis=0))
        distances = np.r_[0.0, np.cumsum(lengths)]
        require(distances[-1] > 0, "zero outline")
        n = int(np.ceil(distances[-1] / step))
        s = np.linspace(0.0, distances[-1], n + 1)
        out.append(np.array([np.interp(s, distances, axis) for axis in path.T]).T)
    return np.concatenate(out)


def distances(paths, q):
    """Exact unsigned point-to-polyline distances, no connecting cropped arcs."""
    x = np.vstack([p[:-1] for p in paths])
    y = np.vstack([p[1:] for p in paths])
    d = y - x
    r = np.sum(d * d, axis=-1)
    u = np.divide(d, r[:, None], out=np.zeros_like(d), where=r[:, None] > 0)
    res = []
    for i in range(0, len(q), 96):
        z = q[i : i + 96, None] - x[None]
        t = np.einsum("hki,ki->hk", z, u)
        z -= np.clip(t, 0.0, 1.0)[:, :, None] * d[None]
        res.append(np.sqrt(np.einsum("hki,hki->hk", z, z).min(1)))
    return np.concatenate(res)


def diagnostic(x, loop, axes, observed, outline, primary):
    """Fixed-pose projection independent of every interior design feature."""
    require(set(axes) == set(observed), "different body axes")
    basis = list(axes)
    u, v = (np.vstack([q[key] for key in basis]) for q in (axes, observed))
    M, t = registration(u, v)
    require(np.linalg.det(M) > 0, "degenerate axis registration")
    scale = float(np.linalg.det(M) ** 0.5)
    paths = [np.asarray(p, float) for p in outline["paths"]]
    curve = x[np.r_[loop, loop[0]]] * [1, -1] @ M + t
    source = sampled([curve])
    keep = ((source >= 0.0) & (source <= [outline["width"] - 1, outline["height"] - 1])).all(1)
    target = sampled(paths)
    inward = distances([curve], target)
    outward = distances(paths, source[keep])
    points = []
    for row in primary:
        r = np.asarray(row["ray"]["positionMm"])
        q = r[:2] * [1, -1] @ M + t
        points.append(
            dict(
                name=row["name"],
                visible=row["visible"],
                positionMm=r.tolist(),
                photo=row["photo"],
                expected=q.tolist(),
                error=float(norm(q - row["photo"])),
            )
        )

    def angle(w):
        p = w[1] - w[0]
        return np.arctan2(p[1], p[0])

    differences = {}
    for k in basis:
        a = np.asarray(axes[k]) @ M + t
        b = np.asarray(observed[k])
        delta = (angle(a) - angle(b) + np.pi) % (2.0 * np.pi) - np.pi
        differences[k] = dict(
            angleDeg=float(np.degrees(delta)),
            lengthDeltaPx=float(norm(a[1] - a[0]) - norm(b[1] - b[0])),
            endpointsErrorPx=norm(a - b).tolist(),
        )
    return dict(
        scalePxPerMm=scale,
        matrix=M.tolist(),
        translation=t.tolist(),
        axes=differences,
        marks=points,
        errorsPx=stats([m["error"] for m in points]),
        usedMarksForFit=False,
        usedOutlineForFit=False,
        outlineToModelPx=stats(inward),
        inFrameModelToOutlinePx=stats(outward),
        projectedOutsideFrameFraction=float(1 - keep.mean()),
        samplingMaxStepPx=0.75,
        outlineToModelMaxBoundPx=[float(inward.max()), float(inward.max() + 0.375)],
    )


def rows_for(p):
    """Rows of the orientation-preserving similarity acting on centred points."""
    require(
        p.ndim == 2 and p.shape[1] == 2 and len(p) >= 2 and np.isfinite(p).all(),
        "invalid similarity data",
    )
    p = p - p.mean(0)
    scale = np.sqrt(np.sum(p * p) / len(p))
    require(scale > 1.0e-7, "coincident similarity data")
    x, y = (p / scale).T
    a = np.tile(np.eye(2, 4, k=2), (len(p), 1, 1))
    a[:, :, 0] = np.c_[x, y]
    a[:, :, 1] = np.c_[-y, x]
    return a.reshape(-1, 4), scale


def certify(p, q, estimate, witness):
    """Bound the maximum Euclidean error of *every* similarity.

    Let A c be the fitted point pairs. A dual vector y has sum of point
    norms at most 1. Then max |A c - q| >= |y.q| - |A' y| |c|. For any
    solution at least as good as our feasible one, |c| is bounded by the
    smallest singular value of A, which is nonzero for distinct points.
    """
    A, _ = rows_for(p)
    q0 = (q - q.mean(0)).ravel()
    require(
        estimate.shape == (4,) and q.shape == p.shape == witness.shape and np.isfinite(witness).all(),
        "invalid witness",
    )
    y = witness.ravel()
    dual = float(norm(witness).sum())
    require(0 <= dual <= 1.0, "invalid dual norm")
    fitted = (A @ estimate - q0).reshape(-1, 2)
    upper = float(norm(fitted).max())
    singular = np.linalg.svd(A, compute_uv=False).min()
    size = (np.linalg.norm(q0) + np.sqrt(len(q)) * upper) / singular
    drift = np.linalg.norm(A.T @ y)
    # This is a double precision certificate with a conservative guard,
    # not interval arithmetic.
    lower = max(0.0, float(abs(y @ q0) - size * drift) - 1.0e-7)
    require(np.isfinite(upper) and lower <= upper + 1.0e-8, "invalid lower bound")
    return dict(
        lowerPx=lower,
        upperPx=upper,
        dualNorm=dual,
        coefficientBound=float(size),
        constraintResidual=float(drift),
        predicted=(fitted + q).tolist(),
    )


def minimum_miss(p, q):
    from cvxopt import matrix, solvers

    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    A, scale = rows_for(p)
    target = q - q.mean(0)
    # Variables are the centred 2D similarity and the largest miss.
    objective = matrix([0.0, 0.0, 0.0, 0.0, 1.0])
    G = np.zeros((len(p), 3, 5))
    G[:, 0, -1] = -1.0
    G[:, 1:, :4] = -A.reshape(-1, 2, 4)
    h = np.c_[np.zeros(len(p)), -target]
    dims = dict(l=0, q=[3] * len(p), s=[])
    out = solvers.conelp(
        objective,
        matrix(G.reshape(-1, 5)),
        matrix(h.ravel()),
        dims,
        options=dict(show_progress=False, abstol=1.0e-8, reltol=1.0e-9, feastol=1.0e-8, maxiters=120),
    )
    require(out.get("x") is not None and out.get("z") is not None, "no cone solution")
    estimate = np.asarray(out["x"]).ravel()[:4]
    y = np.asarray(out["z"]).reshape(-1, 3)[:, 1:].flatten()
    y -= A @ np.linalg.lstsq(A, y, rcond=None)[0]
    y = y.reshape(-1, 2)
    y /= max(1.0, norm(y).sum()) * (1.0 + 1.0e-12)
    result = certify(p, q, estimate, y)
    require(result["upperPx"] - result["lowerPx"] < 0.0001, "similarity bound unresolved")
    return dict(
        **result,
        estimate=estimate.tolist(),
        dual=y.tolist(),
        fittedScalePxPerMm=float(np.linalg.norm(estimate[:2]) / scale),
    )


def bounds(primary):
    points = np.array([m["ray"]["positionMm"][:2] for m in primary]) * [1, -1]
    coords = np.asarray([m["photo"] for m in primary])
    groups = {}
    for i, m in enumerate(primary):
        groups.setdefault(m["region"], []).append(i)
    output = {}
    for name, ids in {"all": list(range(len(primary))), **groups}.items():
        test = minimum_miss(points[ids], coords[ids])
        output[name] = dict(**test, ids=ids, names=[primary[i]["name"] for i in ids])
    return output


def compare(x, loop, measured, points):
    primary = [m for m in points if m["primary"]]
    require(len(primary) >= 2, "missing shared photo marks")
    source = json.loads((root / "outline.json").read_text())
    direct = diagnostic(x, loop, measured["originalAxes"], measured["referenceAxes"], source, primary)
    fit = bounds(primary)
    return dict(
        globalPose=direct,
        optimisticBounds=fit,
        usedMarksForBounds=True,
        independentPartLowerPx=max(q["lowerPx"] for k, q in fit.items() if k != "all"),
        usedMarksForRelaxation=False,
        physicalDrapeVerified=False,
    )


def inspect(prefix):
    with np.load(prefix + ".table.npz", allow_pickle=False) as a:
        x = a["xyz"]
    with np.load(prefix + ".layer.npz", allow_pickle=False) as a:
        d = dict(a)
    trial = json.loads(Path(prefix + ".trial.json").read_text())
    from layout import projection
    from table import chart

    measured = projection(trial, chart(d, x), x)
    data = json.loads(Path(prefix + ".table.json").read_text())
    return compare(x[:, :2], d["b"], measured, data["photo"]["marks"])


if __name__ == "__main__":
    for prefix in sys.argv[1:]:
        out = inspect(prefix)
        write(Path(prefix + ".pose-bound.json"), out)
        print(
            "Free lay",
            prefix,
            out["globalPose"]["errorsPx"],
            "best max by part",
            out["independentPartLowerPx"],
            flush=True,
        )

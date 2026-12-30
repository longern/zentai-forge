"""Independent verification of a separated, pre-positioned opening.

This kinematic state is generated *after* the static solve. Only a straight
motion to the measured independent-lip state is claimed. The numerical seed
and earlier optimizer iterates are not interpreted as admissible motion.
"""

import numpy as np

from motion import PathCheck, bind, compare, minima, orientation, sweep
from verify import dot, near, norm, require, xyz


def closing_gaps(seams, x, u):
    """Check the sign of the derivative for every station and between them.

    In reverse time t the gap at fraction s on a pair of edges is g(s)+t*d(s).
    Its squared length has derivative 2(g·d+t*d·d), minimized at t=0.
    g and d are affine in s, so the complete edge minimum is quadratic.
    """
    ids = [np.asarray(p["pairedPaperIds"], int).reshape(-1, 2) for p in seams]
    i, j = np.vstack(ids).T
    a, b = np.vstack([v[:-1] for v in ids]).T
    c, d = np.vstack([v[1:] for v in ids]).T
    origin = x[a] - x[b]
    end = x[c] - x[d]
    step = u - x
    left = step[a] - step[b]
    right = step[c] - step[d]
    score = minima(dot(left, origin), 0.5 * (dot(left, end) + dot(right, origin)), dot(right, end))
    separate = i != j
    i, j = i[separate], j[separate]
    gap = x[i] - x[j]
    magnitude = norm(gap)
    require(len(gap) > 0 and (magnitude > 0).all(), "missing independent station")
    width = norm(u[i] - u[j])
    return dict(
        stations=len(i),
        minMm=float(width.min()),
        medianMm=float(np.sort(width)[(len(width) - 1) // 2]),
        overOneMm=int((width > 1).sum()),
        maxMm=float(width.max()),
        minGainMm=float((width - magnitude).min()),
        minDirectionalMm=float((dot(gap, step[i] - step[j]) / magnitude).min()),
        reversingIntervals=int((score < -1.0e-9).sum()),
        worstDotMm2=float(score.min(initial=0.0)),
    )


def relative_gradient(base, other):
    # Whiten each initial 3D metric, then SVD of the resulting difference
    # gives the maximum relative displacement over all tangent directions.
    g = base @ base.transpose(0, 2, 1)
    rate = np.linalg.solve(np.linalg.cholesky(g), other - base)
    return np.linalg.svd(rate, compute_uv=False)[:, 0]


def confirm_opening(data, lib, checker=None):
    claimed = data["report"].get("opening")
    require(isinstance(claimed, dict), "missing opening report")
    audit = checker or PathCheck(bind(lib), data)
    raw = data["open"].get("partedXYZ")
    require(isinstance(raw, list) and len(raw) == 3 * len(audit.x), "missing parted lips")
    x, f, w = audit.x, audit.f, audit.w
    q = xyz(data["open"], "partedXYZ")
    require(np.isfinite(q).all(), "nonfinite separated pose")
    inside = np.bincount(w)[w] == 1
    require(np.array_equal(q[inside], x[inside]), "moved interior node")
    gap = closing_gaps(data["paper"]["seams"], x, q)
    require(
        gap["minGainMm"] > 0
        and gap["minDirectionalMm"] > 0
        and gap["medianMm"] >= 1
        and gap["reversingIntervals"] == 0,
        "unproven contraction",
    )
    for k, value in gap.items():
        near(value, claimed["gaps"][k], "opening " + k, 1.0e-9)
    result = sweep(audit.lib, x, f, q, np.arange(len(x)), audit.body)
    a = x[f[:, 1:]] - x[f[:, :1]]
    b = q[f[:, 1:]] - q[f[:, :1]]
    sig = relative_gradient(a, b)
    margin = orientation(x[f], q[f], audit.reference) * audit.factor
    initial = dot(np.cross(a[:, 0], a[:, 1]), audit.reference) * audit.factor
    dist = np.maximum(norm(x - audit.reforigin[w]), norm(q - audit.reforigin[w]))

    def elong(v):
        return np.maximum(0.0, np.linalg.svd(audit.B @ v, compute_uv=False)[:, 0] - 1.0)

    peak = np.maximum(elong(a), elong(b))
    invalid = ~(
        (margin > 1.0e-9)
        & (margin >= 0.4 * initial)
        & (sig <= 0.5)
        & (peak <= 0.5)
        & (dist[f].max(1) < 15.0)
    )
    result.update(
        minReferenceAreaRatio=float(margin.min()),
        peak=float(peak.max()),
        travelMaxMm=float(dist.max()),
        invalidFaces=int(invalid.sum()),
        passed=not (invalid.any() or result["self"]["unresolved"] or result["body"]["unresolved"]),
    )
    require(result["passed"], "unproven opening path")
    normalized = compare(result, claimed)
    near(sig.max(), claimed["openingGradient"], "opening gradient", 1.0e-9)
    return dict(normalized, gaps=gap, openingGradient=float(sig.max()))

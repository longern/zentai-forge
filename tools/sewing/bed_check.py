"""An independent nonpenetration check for two triangulated discs.

On any projected triangle intersection the height difference is affine.
The minimum occurs at an input vertex or at a crossing of projected edges.
Check both sets explicitly, independently of the polygon integration.
The proof needs the orientation and simple-boundary tests in audit_layout.
"""

import numpy as np
from scipy.spatial import cKDTree
from verify import require


def det(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def boxes(a, b, tol=1.0e-8):
    """Conservative box search without the contact solver's uniform grid."""
    u0, u1 = a.min(1), a.max(1)
    v0, v1 = b.min(1), b.max(1)
    radius = (u1 - u0).max(1) * 0.5 + (v1 - v0).max() * 0.5 + tol
    neighbors = cKDTree((v0 + v1) * 0.5).query_ball_point((u0 + u1) * 0.5, radius, p=np.inf)
    i = np.repeat(np.arange(len(a)), np.fromiter(map(len, neighbors), int, len(a)))
    j = np.concatenate(neighbors).astype(int)
    keep = ((u0[i] <= v1[j] + tol) & (v0[j] <= u1[i] + tol)).all(1)
    return i[keep], j[keep]


def opposite(z, thickness, ids, faces, sign, rows=None):
    i, j = boxes(z[ids, None, :2], z[faces, :2])
    who = ids[i]
    p = z[faces[j], :2]
    u, v = (p[:, 1:] - p[:, :1]).transpose(1, 0, 2)
    q = z[who, :2] - p[:, 0]
    denom = det(u, v)
    require(np.all(abs(denom) > 1.0e-13), "vertical triangle in the height check")
    x = det(q, v) / denom
    y = det(u, q) / denom
    w = np.c_[1.0 - x - y, x, y]
    ok = (w >= -1.0e-9).all(1)
    require(len(np.unique(who[ok])) == len(ids), "upper and lower domains differ")
    at = faces[j[ok]]
    nodes = who[ok]
    gap = sign * (z[nodes, 2] - np.sum(w[ok] * z[at, 2], 1))
    target = thickness[nodes] + np.sum(w[ok] * thickness[at], 1)
    if rows is not None:
        rows.append((np.c_[nodes, at], sign * np.c_[np.ones(len(at)), -w[ok]], target))
    return gap, target


def crossings(z, thickness, top, bottom, rows=None):
    def edges(t):
        pair = np.sort(np.stack((t, np.roll(t, 1, axis=1)), axis=-1).reshape(-1, 2), axis=1)
        values, count = np.unique(pair, axis=0, return_counts=True)
        require(np.isin(count, [1, 2]).all(), "non-manifold layer")
        return values[count == 2]

    A, B = edges(top), edges(bottom)
    i, j = boxes(z[A, :2], z[B, :2])
    a, b = A[i].T
    c, d = B[j].T
    u = z[b, :2] - z[a, :2]
    v = z[d, :2] - z[c, :2]
    w = z[c, :2] - z[a, :2]
    den = det(u, v)
    # Coincident boundaries and collinear overlaps have already been
    # checked at the contained endpoints. Their gap varies linearly.
    use = den != 0
    x = det(w[use], v[use]) / den[use]
    y = det(w[use], u[use]) / den[use]
    good = (x > 1.0e-10) & (x < 1.0 - 1.0e-10) & (y > 1.0e-10) & (y < 1.0 - 1.0e-10)
    i, j = i[use][good], j[use][good]
    x, y = x[good], y[good]

    def blend(value, edge, t):
        return value[edge[:, 0]] * (1.0 - t) + value[edge[:, 1]] * t

    gap = blend(z[:, 2], A[i], x) - blend(z[:, 2], B[j], y)
    total = blend(thickness, A[i], x) + blend(thickness, B[j], y)
    if rows is not None:
        rows.append((np.c_[A[i], B[j]], np.c_[1.0 - x, x, y - 1.0, -y], total))
    return gap, total


def height_constraints(z, tri, sign, thickness, bottom, ground):
    """Linear inequalities on heights only with the XY projection frozen."""
    upper, lower = tri[sign > 0], tri[sign < 0]
    u, v = np.unique(upper), np.unique(lower)
    rim = np.intersect1d(u, v)
    rows = []
    opposite(z, thickness, np.setdiff1d(u, rim), lower, 1.0, rows)
    opposite(z, thickness, np.setdiff1d(v, rim), upper, -1.0, rows)
    crossings(z, thickness, upper, lower, rows)
    weights = np.zeros((len(bottom), 4))
    weights[:, 0] = 1.0
    rows.append((np.tile(bottom[:, None], 4), weights, np.full(len(bottom), ground)))
    return [np.concatenate(values) for values in zip(*rows)]


def nonpenetration(z, tri, sign, thickness, ground, minimum_fraction=0.0):
    limit = minimum_fraction + (1.0 - minimum_fraction) / 4096.0
    require(np.isfinite(z).all() and np.min(z[:, 2]) >= ground * limit, "penetrated table")
    upper, lower = tri[sign > 0], tri[sign < 0]
    require(len(upper) and len(lower), "missing layer")
    u, v = np.unique(upper), np.unique(lower)
    rim = np.intersect1d(u, v)
    require(len(rim) > 2 and np.all(thickness[rim] == 0.0), "incorrect fold thickness")
    points = np.setdiff1d(u, rim), np.setdiff1d(v, rim)
    samples = [
        opposite(z, thickness, points[0], lower, 1.0),
        opposite(z, thickness, points[1], upper, -1.0),
        crossings(z, thickness, upper, lower),
    ]
    gaps, target = (np.concatenate(a) for a in zip(*samples))
    require(np.all(np.isfinite(gaps)) and np.all(gaps >= -1.0e-8), "layers penetrated")
    relevant = target > 1.0e-8
    fraction = gaps[relevant] / target[relevant]
    require(len(fraction) and np.min(fraction) >= limit - 1.0e-7, "insufficient interior gap")
    return dict(
        interiorVertices=[len(p) for p in points],
        edgeIntersections=len(samples[-1][0]),
        foldVertices=len(rim),
        tableMinMm=float(z[:, 2].min()),
        minGapIncludingFoldMm=min(0.0, float(gaps.min())),
        minGapFraction=float(min(1.0, fraction.min())),
        minInteriorVertexGapMm=float(min(a.min() for a, b in samples[:2])),
        samplesChecked=len(gaps),
        passed=True,
    )


def oblique(table, z):
    """Bound *all* normalized Euclidean clearances up to the search radius.

    A feasible pair of material points gives an upper bound. Conversely a
    unit axis with n.(x_i-y_j) >= d (h_i+h_j) at all nine pairs of corners
    certifies distance >= d times local thickness, by bilinearity. The
    primal/dual test also applies to edges shared along a tapered fold.
    This does not assume that the C++ candidate generator minimized anything.
    """
    t = table.t
    h = table.thickness
    radius = table.config.radial_reach
    strength = table.config.radial_strength
    a, b = t[table.s > 0], t[table.s < 0]
    i, j = boxes(z[a], z[b], 2.0 * radius * h.max() + 1.0e-7)
    pair = np.ascontiguousarray(np.c_[a[i], b[j]], dtype=np.int32)
    pair = pair[(h[pair] > 0.0).any(1)]
    require(len(pair) > 0, "no finite thickness pairs")
    coords = np.ascontiguousarray(z, dtype=np.float64)
    weights = np.empty(pair.shape, dtype=np.float64)

    def witnesses(p, out, eps):
        reach = table.lib.radialWitnesses(len(p), *[v.ctypes.data for v in (p, coords, h, out)], eps)
        require(reach == len(p), "unresolved contact witness")

    witnesses(pair, weights, 0.0)
    signs = np.array([1.0, 1.0, 1.0, -1.0, -1.0, -1.0])
    w = weights * signs
    H = h[pair]
    require(
        np.isfinite(w).all()
        and np.all(w >= 0.0)
        and np.max(np.abs(np.sum(H * w, axis=1) - 1.0)) < 1.0e-8
        and np.max(np.abs(weights.sum(1))) < 1.0e-8,
        "infeasible spacing witnesses",
    )
    # Recenter at each first node to avoid origin-dependent cancellation.
    local = coords[pair] - coords[pair[:, :1]]
    diff = (weights[:, :, None] * local).sum(1)
    dist = np.linalg.norm(diff, axis=1)
    require(np.isfinite(dist).all() and dist.min() > 0.0, "zero Euclidean spacing")
    axis = diff / dist[:, None]
    q = (axis[:, None, :] * local).sum(-1) - np.minimum(dist, radius)[:, None] * H * signs
    slack = q[:, :3].min(1) - q[:, 3:].max(1)
    worst = int(slack.argmin())
    require(slack[worst] > -1.0e-7, f"invalid separating axis at {pair[worst]} slack {slack[worst]}")
    idx = int(dist.argmin())
    # Independently verify the quadratic minimizer. At a constrained
    # optimum the smallest reduced directional derivatives on the two
    # simplices sum to zero. Equivalently, moving any positive amount
    # towards a corner pair or a zero-thickness ray cannot improve it.
    eps = table.config.witness_radius
    near = dist < radius
    small = pair[near]
    a = np.zeros((len(small), 6), dtype=float)
    witnesses(small, a, eps)
    p = signs * a
    require(
        np.isfinite(a).all()
        and np.all(p >= -1.0e-10)
        and np.all(abs((p * H[near]).sum(1) - 1.0) < 1.0e-8)
        and np.all(abs(a.sum(1)) < 1.0e-8),
        "infeasible regularized spacing witness",
    )
    offsets = (a[:, :, None] * local[near]).sum(1)
    obj = (offsets**2).sum(1) + eps**2 * (a**2).sum(1)
    grad = signs * (local[near] * offsets[:, None, :]).sum(2) + eps**2 * p - H[near] * obj[:, None]
    descent = grad[:, :3].min(1) + grad[:, 3:].min(1)
    error = np.max(np.abs(descent), initial=0.0)
    require(
        error < 1.0e-7 and np.all(obj >= dist[near] ** 2 - 1.0e-9),
        f"uncertified regularized distance, directional gap {error}",
    )
    gap = np.maximum(radius / np.sqrt(obj) - 1.0, 0.0)
    return dict(
        testedPairs=len(pair),
        lowerBoundForUntested=radius,
        axisToleranceMm=1.0e-7,
        minimumAxisSlackMm=float(slack.min()),
        minimumFractionCapped=float(min(radius, dist[idx])),
        closestIds=pair[idx].tolist() if dist[idx] < radius else [],
        closestBarycentric=(w[idx] / w[idx, :3].sum()).reshape(2, 3).tolist()
        if dist[idx] < radius
        else [],
        witnessErrorMm=float(error),
        regularizationMm=eps,
        active=int((gap > 0).sum()),
        energyMilliNmm=float(0.5 * strength * (gap @ gap)),
    )

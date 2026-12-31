"""Two-disk diagnostic layout of a sewn shell. No photo input to the solve.

This is a piecewise-planar correspondence check. It is not a model of
gravity, friction or piling folds. Reorient wrists and feet from the seam
geometry, split along a regularized silhouette, minimize distortion on
both disks sharing their fold. Reject overlapping disks (within a layer),
reversed faces, or changes to the parent triangles and their rest area.
"""

import ctypes as c
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import scipy.ndimage as ndi
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from scipy.optimize import minimize
from optimize import minim, norm
from forearm import frame
from photo import reference_points, root


def unit(x):
    return x / np.linalg.norm(x)


def rotate(x, p, n, angle):
    # Rodrigues with per-vertex angles.
    a = x - p
    c = np.cos(angle)[:, None]
    s = np.sin(angle)[:, None]
    return p + c * a + np.cross(n, a) * s + (a @ n)[:, None] * n * (1 - c)


def smooth(x):
    q = np.clip(x, 0, 1)
    return q * q * (3 - 2 * q)


def straighten_foot(y, side, toe):
    """Estimate a smooth neutral axis from the lower-leg tube and footprint.

    The proximal end of a heel seam can lie well above the anatomical
    heel. Do not use it as the pivot. Unbend the tube around a quarter
    arc in the sagittal plane; use only this guide to find a silhouette,
    never as the material coordinates in the planar optimizer.
    """
    subset = np.flatnonzero(y[:, 0] * side > 0)
    foot = y[subset]
    low = foot[:, 1].min()
    size = np.ptp(foot[:, 1])
    plantar = foot[foot[:, 1] - low < size * 0.017][:, [0, 2]]
    require(len(plantar) >= 10, "insufficient sole positions")
    long = np.linalg.eigh(np.cov(plantar.T))[1][:, -1]
    if (toe[[0, 2]] - plantar.mean(0)) @ long < 0:
        long = -long
    span = np.ptp(plantar @ long)
    require(span > 0.05 * size, "invalid footprint")
    section = []
    for station in np.linspace(0.48, 1.15, 9):
        ids = np.abs(foot[:, 1] - low - station * span) < 0.045 * span
        q = foot[ids]
        require(len(q) > 5, "missing lower-leg section")
        section.append((q.min(0) + q.max(0)) * 0.5)
    section = np.asarray(section)
    center = section.mean(0)
    d = unit(
        np.r_[
            -np.polyfit(section[:, 1], section[:, 0], 1)[0],
            -1.0,
            -np.polyfit(section[:, 1], section[:, 2], 1)[0],
        ]
    )
    origin = center + d * ((low + 0.14 * span - center[1]) / d[1])
    v = np.array([long[0], 0.0, long[1]])
    v = unit(v - (v @ d) * d)
    frame = np.array([d, v, np.cross(d, v)])
    a, l, w = ((foot - origin) @ frame.T).T
    R = 0.36 * span
    pick = a > -R
    require(np.all(l[~pick & (a > -R * 1.8)] < R), "ambiguous ankle bend")
    z = a[pick] + R
    h = R - l[pick]
    inside = np.maximum(0.0, h)
    length = R * (np.arctan2(z, inside) - 1.0) + np.maximum(0.0, -h)
    forward = R - np.hypot(z, inside)
    moved = np.c_[length, forward, w[pick]] @ frame + origin
    target = unit([0, 0, 1] - d[2] * d)
    turn = np.arctan2(np.cross(v, target) @ d, v @ target)
    y[subset[pick]] = rotate(moved, origin, d, turn * smooth((length + R) / (2 * R)))


def realign(data, y, t, *, roll=0.0, diagnostics=None):
    y = y.copy()
    paper = data["paper"]
    panels = np.asarray(paper["panels"])[np.array(paper["panelPerFace"])]
    mapping = np.array(paper["paperToSewn"])
    seams = {s["key"]: mapping[s["pairedPaperIds"][::2]] for s in paper["seams"]}
    for i, side in enumerate("LR"):

        def line(key):
            return y[seams[key + "-" + side]]

        xsign = i * 2 - 1

        cuff = line("cuff").mean(0)
        span = 0.5 * norm(line("sleeve")[-1] - line("sleeve")[0])
        tube = frame(t[panels == "A-" + side], y, cuff, line("finger4")[-1] - cuff, span)
        axis = tube.direction
        # Rotate thumb out into plane of garment; use index-to-pinky direction
        # with its component on the wrist axis removed.
        d = line("finger6")[-1] - line("finger0")[-1]
        d = unit(d - (d @ axis) * axis)
        edge = xsign * unit(np.cross([0, 0, 1], axis))
        turn = np.arctan2(np.cross(d, edge) @ axis, d @ edge) - xsign * np.deg2rad(roll)
        pick = np.unique(t[np.isin(panels, [l + "-" + side for l in "ACD"])])
        weight = tube.twist(y[pick])
        if diagnostics is not None:
            diagnostics[side] = dict(
                tube.guide, turnDeg=float(np.rad2deg(turn)), extraRollDeg=float(roll)
            )
        y[pick] = rotate(y[pick], tube.origin, axis, turn * weight)
        straighten_foot(y, xsign, line("footOuter")[-1])
    return y


def areaVec(t, x):
    return np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]])


def material(uv, tr):
    d = uv[tr[:, 1:]] - uv[tr[:, :1]]
    d[:, :, 1] *= -1
    area = np.linalg.det(d) * 0.5
    assert min(area) > 0
    g = np.linalg.inv(d).transpose(0, 2, 1)
    g = np.concatenate((-g.sum(1, keepdims=True), g), 1)
    return area, g


def mesh(data):
    t = np.array(data["closed"]["index"]).reshape(-1, 3)
    y = np.array(data["closed"]["xyz"]).reshape(-1, 3)
    r = data["paper"]
    area, g = material(np.array(r["xy"]).reshape(-1, 2), np.array(r["index"]).reshape(-1, 3))
    rows = np.repeat(t, 3, axis=1)
    cols = np.tile(t, (1, 3))
    L = sp.coo_matrix(
        ((g @ g.transpose(0, 2, 1) * area[:, None, None]).ravel(), (rows.ravel(), cols.ravel()))
    ).tocsc()
    A = np.bincount(t.ravel(), np.repeat(area / 3, 3))
    return t, y, area, g, A, L


def clean(t, y, A, L, k):
    n = len(y)
    fz = np.bincount(t.ravel(), np.repeat(areaVec(t, y)[:, 2] / 6, 3))
    sn = sla.spsolve(sp.diags(A, format="csc") + L * k**2, fz)
    isfront = sn >= 0
    a = t.ravel()
    b = np.roll(t, -1, 1).ravel()
    for value in [True, False]:
        good = (isfront[a] == isfront[b]) & (isfront[a] == value)
        conn = sp.coo_matrix((np.ones(good.sum()), (a[good], b[good])), (n, n))
        count, key = sp.csgraph.connected_components(conn, directed=False)
        drop = (isfront == value) & (key != np.bincount(key).argmax())
        sn[drop] *= -1
        isfront[drop] = ~isfront[drop]
    return sn


def cut_fractions(sn, u, v, indices, parents, area, clip, minimum_area):
    """Restrict both crossing edges of a triangle, sharing edge vertices.

    When each edge fraction lies in [d,1-d], the areas of all three
    child triangles are at least d² times their parent area, for either
    diagonal. For a very small parent the best guarantee is 1/4.
    """
    if not (0 < clip <= 0.5 and np.isfinite(minimum_area) and minimum_area >= 0.0):
        raise ValueError("invalid fold split")
    lower = np.full(len(u), clip, dtype=float)
    if minimum_area > 0.0:
        guard = np.minimum(0.5, np.sqrt(minimum_area / area[parents]))
        np.maximum.at(lower, indices, np.tile(guard, 2))
    return np.clip(sn[u] / (sn[u] - sn[v]), lower, 1.0 - lower)


# Target a 1.5 mm material scale at the fold. The split stays on the
# original material edge. Whole triangles and seam stations do not move.
FOLD_AREA_MM2 = 1.5**2


def cut(data, k, clip=0.22, *, roll=0.0, diagnostics=None, minimum_area=FOLD_AREA_MM2):
    t, y, ar, g, A, L = mesh(data)
    y = realign(data, y, t, roll=roll, diagnostics=diagnostics)
    sn = clean(t, y, A, L, k)
    s = np.sign(sn)
    n = len(s)
    labels = s[t]
    allSame = abs(labels.sum(1)) == 3
    r = data["paper"]
    paper = np.array(r["index"]).reshape(-1, 3)
    ref = np.array(r["referencePx"]).reshape(-1, 2)[paper]
    uv = np.array(r["xy"]).reshape(-1, 2)[paper]
    old = np.flatnonzero(allSame)
    new = np.flatnonzero(~allSame)
    parents = np.concatenate([old, new, new, new])
    choices = labels[new].sum(1)
    q = np.argmax(labels[new] != choices[:, None], axis=1)
    I = np.eye(3)
    Q = (q[:, None] + np.arange(3)) % 3
    ordered = np.take_along_axis(t[new], Q, axis=1)
    a, b, c = ordered.T
    edges = np.vstack((np.column_stack((a, b)), np.column_stack((a, c))))
    unique, indices = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True)
    u, v = unique.T
    h = cut_fractions(sn, u, v, indices, new, ar, clip, minimum_area)
    Y = np.vstack([y, y[u] + (y[v] - y[u]) * h[:, None]])
    indices = indices.ravel()
    d, e = np.split(indices + n, 2)
    frac, jump = np.split(np.where(edges[:, 0] == u[indices], h[indices], 1 - h[indices]), 2)
    p0, p1, p2 = I[Q].transpose(1, 0, 2)
    pd = p0 + (p1 - p0) * frac[:, None]
    pe = p0 + (p2 - p0) * jump[:, None]
    # Use shorter diagonal on the larger side
    W = uv[new]
    shorter = norm(np.einsum("fi,fij->fj", pd - p2, W)) < norm(np.einsum("fi,fij->fj", pe - p1, W))
    pick = np.where(shorter, c, e)
    P = np.where(shorter[:, None], p2, pe)
    more = np.stack([np.where(shorter, d, e), np.where(shorter, c, b), np.where(shorter, e, c)], 1)
    B = np.stack(
        [
            np.where(shorter[:, None], pd, pe),
            np.where(shorter[:, None], p2, p1),
            np.where(shorter[:, None], pe, p2),
        ],
        1,
    )
    T = np.vstack([t[old], np.stack([a, d, e], 1), np.stack([d, b, pick], 1), more])
    M = np.vstack(
        [np.tile(I, (len(old), 1, 1)), np.stack([p0, pd, pe], 1), np.stack([pd, p1, P], 1), B]
    )
    S = np.r_[labels[old, 0], -choices, choices, choices]
    assert np.max(norm(Y[T] - M @ y[t[parents]])) < 1e-5
    nextnode = dict(zip(np.where(choices < 0, d, e), np.where(choices < 0, e, d)))
    first = d[0]
    path = [first]
    for i in range(len(nextnode) - 1):
        path.append(nextnode[path[-1]])
    assert len(nextnode) == len(set(path)) == len(unique) == len(new) and nextnode[path[-1]] == first
    U = M @ uv[parents]
    R = M @ ref[parents]
    area, g = material(U.reshape(-1, 2), np.arange(T.size).reshape(-1, 3))
    assert np.isclose(area.sum(), ar.sum())
    if minimum_area:
        bound = np.minimum(minimum_area, 0.25 * ar[new])
        if np.min(area[len(old) :].reshape(3, -1) - bound) < -1.0e-7:
            raise ValueError("fold resolution guarantee failed")
    rows = np.repeat(T, 3, axis=1)
    cols = np.tile(T, (1, 3))
    L = sp.coo_matrix(
        ((g @ g.transpose(0, 2, 1) * area[:, None, None]).ravel(), (rows.ravel(), cols.ravel()))
    ).tocsc()
    A = np.bincount(T.ravel(), np.repeat(area / 3, 3))
    return T, Y, area, g, A, L, S, np.array(path), dict(T=T, U=U, R=R, parents=parents, M=M)


def hits(points):
    q = np.roll(points, -1, 0)
    hi = np.maximum(q, points)
    lo = np.minimum(q, points)
    n = len(q)
    i, j = np.nonzero(
        np.triu(
            (hi[:, None, 0] >= lo[None, :, 0])
            & (hi[:, None, 1] >= lo[None, :, 1])
            & (lo[:, None, 0] <= hi[None, :, 0])
            & (lo[:, None, 1] <= hi[None, :, 1]),
            2,
        )
    )
    e = points[i] - points[j]
    di = (q - points)[i]
    dj = (q - points)[j]

    def cross(u, v):
        return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]

    a = cross(di, e)
    b = cross(di, e - dj)
    x = cross(dj, e)
    y = cross(dj, e + di)
    ok = (a * b < 0) & (x * y < 0) & (j - i < n - 1)
    return np.stack([i[ok], j[ok]], 1)


def smooth_operator(t, y, g, s, U):
    n = len(y)
    # For each edge facing the same side, match derivatives directed into the two triangles
    e = np.stack((t, np.roll(t, -1, axis=1)), 2).reshape(-1, 2)
    order = np.argsort(e.min(1) * n + e.max(1)).reshape(-1, 2)
    a, b = order[s[order[:, 0] // 3] == s[order[:, 1] // 3]].T

    def into(q):
        basis = g[q // 3]
        xy = U[q // 3]
        edge = xy[np.arange(len(q)), (q + 1) % 3] - xy[np.arange(len(q)), q % 3]
        inv = 1 / norm(edge)
        no = edge * inv[:, None]
        # U uses sheet y down. g differentiates with y up. A left turn
        # of (dx, -dy) in the material frame is therefore (dy, dx).
        no = no[:, ::-1]
        return np.einsum("ijk,ik->ij", basis, no)

    aa = into(a)
    bb = into(b)
    links = np.hstack((t[a // 3], t[b // 3]))
    grad = np.hstack((aa, bb))
    # normalize per edge to scale with its adjacent triangles
    N = np.asarray(np.sum(grad**2, 1))
    val = grad / np.sqrt(N)[:, None]
    B = sp.coo_matrix(
        (val.ravel(), (np.arange(len(a)).repeat(6), links.ravel())), (len(a), n)
    ).tocsc()
    return (B.T @ B).tocsc()


def simple(x):
    z = ndi.gaussian_filter1d(x, 1.6, axis=0, mode="wrap")
    for n in range(12):
        crossing = hits(z)
        if not len(crossing):
            return z
        for a, b in crossing:
            if b - a > len(z) / 2:
                a, b = b, a + len(z)
            assert b - a < len(z) * 0.2
            h = max(6, (b - a) // 2)
            edges = np.arange(a - h, b + h + 2) % len(z)
            s = z[edges]
            v = np.r_[0, norm(np.diff(s, axis=0)).cumsum()]
            v = v / v[-1]
            f = v[:, None]
            z[edges] = s[0] + (s[-1] - s[0]) * f
    raise ValueError("outline self-crossing")


def separator(z, loop, pairs):
    nloop = len(z)
    i, j = np.array(sorted(pairs)).T
    a = np.stack([z[i], z[(i + 1) % nloop]], 1)
    b = np.stack([z[j], z[(j + 1) % nloop]], 1)
    n = np.stack(((a[:, 1] - a[:, 0])[:, ::-1], (b[:, 1] - b[:, 0])[:, ::-1]), 1) * [1, -1]
    d = (a[:, :, None] - b[:, None, :]).reshape(-1, 4, 2)
    dirs = np.concatenate((n, -n, d), 1)
    dirs /= np.maximum(norm(dirs)[:, :, None], 1e-14)
    scores = (dirs @ d.transpose(0, 2, 1)).min(2)
    margin = scores.max(1)
    assert margin.min() > -1e-8
    ns = dirs[np.arange(len(i)), scores.argmax(1)]
    I = loop[(i[:, None] + [0, 0, 1, 1]) % nloop].ravel()
    K = loop[(j[:, None] + [0, 1, 0, 1]) % nloop].ravel()
    return I, K, ns.repeat(4, axis=0), np.minimum(margin * 0.3, 0.4).repeat(4)


def _constraint_rows(ids, gradient, size):
    columns = ids[:, :, None] * 2 + np.arange(2)
    rows = np.arange(len(ids)).repeat(ids.shape[1] * 2)
    return sp.coo_matrix(
        (gradient.ravel(), (rows, columns.ravel())), shape=(len(ids), 2 * size)
    ).tocsr()


def release_crossings(seed, t, sign, guide, loop, floor):
    """Give both sides of a tight turn room to separate.

    A projection using only violated rows can alternate between a flipped
    wedge and a crossing. Include the two-ring neighbourhood and move its
    interior vertices as well. The penalty uses the *actual* oriented area
    and is zero on the feasible side. This changes only the planar pose.
    """
    x = seed.copy()
    pairs = set()
    for stage in range(8):
        jac = determinant(x[t]) * sign
        if not np.isfinite(jac).all():
            return None
        crossed = hits(x[loop])
        if jac.min() > 0.005 and not len(crossed) and not simple_boundary(x[loop]):
            return x, dict(
                neighbourhoodSolves=stage,
                floor=floor,
                minJ=float(jac.min()),
                maxShiftMm=float(norm(x - seed).max()),
                intersections=0,
                reversed=0,
            )
        pairs.update(map(tuple, crossed))
        if not pairs:
            return None
        u, v, normal, margin = separator(guide[loop], loop, pairs)
        margin = np.clip(margin, 0.065, 0.12)
        affected = jac < floor
        moving = np.zeros(len(x), bool)
        moving[u] = moving[v] = True
        for _ in range(2):
            affected |= moving[t].any(1)
            moving[t[affected]] = True
        # Include every triangle adjacent to a moving point, even where
        # the opposite edge is held fixed.
        affected |= moving[t].any(1)
        tri, weight = t[affected], sign[affected]
        grad = np.zeros_like(x)

        def energy(coords):
            x[moving] = coords.reshape(-1, 2)
            q = x[tri]
            area = np.minimum(determinant(q) * weight - floor, 0)
            gap = np.minimum(((x[u] - x[v]) * normal).sum(1) - margin, 0)
            grad.fill(0)
            derivative = (np.roll(q, -1, 1) - np.roll(q, 1, 1))[:, :, [1, 0]] * [1.0, -1.0]
            np.add.at(grad, tri, derivative * (area * weight)[:, None, None])
            np.add.at(grad, u, gap[:, None] * normal)
            np.add.at(grad, v, -gap[:, None] * normal)
            delta = x[moving] - seed[moving]
            value = 0.5 * (area @ area + gap @ gap + anchor * np.sum(delta * delta))
            return value, (grad[moving] + anchor * delta).ravel()

        for anchor in (0.003, 0.0001, 1.0e-6):
            result = minimize(
                energy,
                x[moving].ravel(),
                method="L-BFGS-B",
                jac=True,
                options=dict(maxiter=80, gtol=1.0e-10, ftol=1.0e-14),
            )
            x[moving] = result.x.reshape(-1, 2)
    return None


def unfold(seed, t, side, area, guide, loop, floor, steps=60):
    """Find an admissible starting point for the injectivity barrier.

    An area integral can leave a tiny cut face turned over at a sharp
    concavity. Project the signed-Jacobian inequalities and separation
    planes simultaneously on the common boundary. Normalize each row,
    so even a very small subface contributes. Rebuild the linearization
    at every step. Only the two planar coordinates are unknowns.
    """
    x = seed.copy()
    sign = side / (2 * area)
    pairs = set()
    for step in range(steps + 1):
        J = determinant(x[t]) * sign
        if not np.isfinite(J).all():
            return None
        crossing = hits(x[loop])
        if J.min() > 0.005 and not len(crossing) and simple_boundary(x[loop]) == 0:
            return x, dict(
                projections=step,
                floor=floor,
                minJ=float(J.min()),
                maxShiftMm=float(norm(x - seed).max()),
                intersections=0,
                reversed=0,
            )
        close = J < floor
        target = floor - J[close]
        tri = t[close]
        pts = x[tri]
        g = (np.roll(pts, -1, 1) - np.roll(pts, 1, 1))[:, :, [1, 0]] * [1.0, -1.0]
        g *= sign[close, None, None]
        C = _constraint_rows(tri, g, len(x))
        pairs.update(map(tuple, crossing))
        if pairs:
            u, v, n, d = separator(guide[loop], loop, pairs)
            gap = np.clip(d, 0.003, 0.12) - ((x[u] - x[v]) * n).sum(1)
            active = gap > 0.0
            target = np.r_[target, gap[active]]
            rows = _constraint_rows(np.c_[u, v][active], np.stack([n, -n], 1)[active], len(x))
            C = sp.vstack((C, rows), format="csr")
        if not len(target):
            break
        scale = np.sqrt(C.multiply(C).sum(1).A1)
        normalize = sp.diags(1 / np.maximum(1.0e-9, scale))
        B = normalize @ C
        # Minimum-norm correction in the space of active constraints.
        mu = sla.spsolve(B @ B.T + 0.01 * sp.eye(len(target)), normalize @ target)
        dx = (B.T @ mu).reshape(-1, 2)
        x += dx * min(1.0, 0.7 / max(0.0001, norm(dx).max()))
    return release_crossings(seed, t, sign, guide, loop, floor)


def run(
    data,
    library,
    k=10,
    pose=160,
    *,
    release=None,
    roll=0.0,
    diagnostics=None,
    minimum_area=FOLD_AREA_MM2,
):
    t, y, area, g, A, L, s, loop, ref = cut(
        data, k, roll=roll, diagnostics=diagnostics, minimum_area=minimum_area
    )
    print("rim", len(loop), "front", sum(s > 0))
    t = t.astype(np.int32)
    g = np.ascontiguousarray(g)
    det = np.zeros_like(area)
    p = c.c_void_p
    lib = c.CDLL(str(library))
    lib.layer.argtypes = [c.c_int] + [p] * 6 + [c.c_double, c.c_double, p, c.c_double]
    lib.layer.restype = c.c_double
    lib.outlineBarrier.argtypes = [c.c_int, p, p, p]
    lib.outlineBarrier.restype = c.c_double
    loop_ids = np.ascontiguousarray(loop, dtype=np.int32)
    tensile = 0.0
    args = [len(t), *[v.ctypes.data for v in (t, g, area, s)]]
    guide = y[:, :2].copy()
    B = smooth_operator(t, y, g, s, ref["U"])

    def call(q):
        r = q - guide
        grad = anchor[:, None] * r
        e0 = np.sum(r * grad) * 0.5
        e = lib.layer(*args, q.ctypes.data, grad.ctypes.data, pen, floor, det.ctypes.data, tensile)
        if tensile:
            e += lib.outlineBarrier(
                len(loop_ids), loop_ids.ctypes.data, q.ctypes.data, grad.ctypes.data
            )
            if not np.isfinite(e):
                return np.inf, grad
        if pairs:
            gap = np.minimum(((q[I] - q[K]) * N).sum(1) - margin, 0)
            force = coeff * gap[:, None] * N
            np.add.at(grad, I, force)
            np.add.at(grad, K, -force)
            e += coeff * 0.5 * (gap @ gap)
        bend = weight * (B @ q)
        return e + e0 + 0.5 * np.sum(q * bend), grad + bend

    if release is not None:
        # Sensitivity to the pose guide. Keep exactly the same subdivision,
        # two sides and fold path. A constraint per boundary vertex is
        # sampling-dependent, so progressively remove it. End with a weak
        # area-weighted pose prior and the original tensile penalty.
        audit_layout(data, release)
        for key, v in (("T", t), ("s", s), ("b", loop), *ref.items()):
            require(np.array_equal(release[key], v), "changed layout: " + key)
        q = release["x"].copy()
        pairs = set()
        history = []
        pen, floor = 240.0, 0.15
        for distance, bound, weight, tensile, num in [
            (260.0, 0.002, 0.09, 120.0, 240),
            (400.0, 0.0, 0.04, 25.0, 550),
            (400.0, 0.0, 0.04, 90.0, 300),
            (400.0, 0.0, 0.04, 360.0, 400),
            (400.0, 0.0, 0.04, 700.0, 500),
        ]:
            anchor = A / distance**2
            anchor[loop] += bound
            solve = sla.factorized(L + sp.diags(anchor, format="csc") + weight * B)
            before, _ = call(q)
            q, _ = minim(call, q, solve, num, maxmem=21)
            after, gr = call(q)
            require(
                np.isfinite(before) and np.isfinite(after) and after <= before + 1.0e-7,
                "release energy increased",
            )
            require(min(det) > 0 and not simple_boundary(q[loop]), "invalid released surface")
            history.append(
                dict(
                    guideMm=distance,
                    loopWeight=bound,
                    smoothing=weight,
                    tensile=tensile,
                    initialEnergy=float(before),
                    energy=float(after),
                    gradientMax=float(norm(gr).max()),
                    minJ=float(det.min()),
                )
            )
            print("release", history[-1], flush=True)
        return dict(x=q, b=loop, s=s, J=det, **ref), history

    guide[loop] = simple(guide[loop])
    q = guide.copy()
    pairs = set()
    history = []
    for pen, floor, weight, bound, num in [
        (-0.55, 0.3, 1.5, 23, 70),
        (-0.14, 0.19, 0.7, 6, 82),
        (-0.025, 0.11, 0.4, 1.7, 100),
        (32, 0.22, 0.35, 0.25, 125),
        (112, 0.18, 0.27, 0.08, 160),
        (240, 0.15, 0.2, 0.05, 180),
    ]:
        anchor = A / pose**2
        anchor[loop] += bound
        solve = sla.factorized((1 + float(pen < 0)) * L + sp.diags(anchor, format="csc") + weight * B)
        # Detect active contacts again after releasing the outline. End
        # this stage early if the diagnostics are clean. Never omit the
        # independent final check when an iteration budget is exhausted.
        budget = 1 if bound > 0.08 else 14 if bound == 0.08 else 22
        for repeat in range(budget):
            if pairs:
                I, K, N, margin = separator(guide[loop], loop, pairs)
            coeff = 10 + repeat * 14
            q, e = minim(call, q, solve, num if not repeat else 115)
            val, gr = call(q)
            b = hits(q[loop])
            print(
                pen,
                repeat,
                round(val),
                round(norm(gr).max(), 4),
                "J",
                np.round(np.percentile(det, [0, 1, 5, 50, 95, 100]), 4),
                "flips",
                np.sum(det <= 0),
                "hits",
                len(b),
                "pairs",
                len(pairs),
                "largest",
                round(norm(q - guide).max(), 2),
                flush=True,
            )
            history.append(
                dict(
                    material=pen,
                    loopWeight=bound,
                    repeat=repeat,
                    intersections=len(b),
                    reversed=int(np.sum(det <= 0)),
                    minJ=float(det.min()),
                )
            )
            if not len(b) and min(det) > 0:
                break
            if pen == 240 and repeat in (7, 13, 21):
                # This projection initializes only the flat comparison.
                # It does not move stations on paper or the sewn body.
                for target in (0.035, 0.075, 0.018):
                    result = unfold(q, t, s, area, guide, loop, target)
                    if result is not None:
                        q, record = result
                        print("projection", record, flush=True)
                        history.append(record)
                        call(q)
                        break
                if result is not None:
                    break
            for i, j in b:
                for u in [i - 1, i, i + 1]:
                    for v in [j - 1, j, j + 1]:
                        a, h = sorted((u % len(loop), v % len(loop)))
                        if 2 <= h - a <= len(loop) - 2:
                            pairs.add((a, h))
    require(
        min(det) > 0 and not simple_boundary(q[loop]),
        "could not initialize a simple two-layer layout",
    )
    # Start from a valid immersion; never cap measured singular values.
    # Drop the provisional separation planes in favour of the actual loop.
    pairs = set()
    for tensile in (20.0, 200.0, 700.0):
        q, e = minim(call, q, solve, 155)
        energy, gr = call(q)
        require(np.isfinite(energy), "layout refinement not injective")
        hits_now = simple_boundary(q[loop])
        history.append(
            dict(
                tensile=tensile,
                energy=float(energy),
                intersections=hits_now,
                reversed=int(np.sum(det <= 0)),
                minJ=float(det.min()),
            )
        )
        print("refine", history[-1], flush=True)
    return dict(x=q, b=loop, s=s, J=det, **ref), history


def projection(trial, d, xyz=None):
    X = d["x"]
    Q = trial["paper"].copy()
    T = d["T"]
    # order of vertices retained for axes; split barycentric query per face.
    w = np.array(Q["paperToSewn"])
    XY = np.zeros((len(w) + T.size, 3), float)
    XY[: len(w), :2] = X[w]
    XY[len(w) :, :2] = X[T].reshape(-1, 2)
    if xyz is None:
        # This chart stores just the order of two flat layers.
        XY[len(w) :, 2] = np.repeat(d["s"], 3) * 0.25
    else:
        # A relaxed table state has its own 3D coordinates. Occlusion,
        # surface angles and depths must then use those coordinates.
        require(xyz.shape == (len(X), 3) and np.array_equal(xyz[:, :2], X), "wrong depth field")
        XY[: len(w), 2] = xyz[w, 2]
        XY[len(w) :, 2] = xyz[T, 2].ravel()
    Q["referencePx"] = np.r_[Q["referencePx"], d["R"].ravel()]
    Q["index"] = len(w) + np.arange(T.size)
    Q["paperToSewn"] = np.arange(len(XY))
    Q["panelPerFace"] = np.array(Q["panelPerFace"])[d["parents"]]
    obs = json.loads((root / "front.json").read_text())
    r = reference_points(dict(paper=Q), dict(xyz=XY, history=[]), obs)
    for mark in r["landmarks"]:
        ray = mark["ray"]
        f = ray["face"]
        ray["sourceFace"] = int(d["parents"][f])
        ray["sourceBary"] = (ray["bary"] @ d["M"][f]).tolist()
    return r


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def simple_boundary(x, eps=1e-7):
    """Reject touching, coincident and crossing non-neighbouring edges."""
    q = np.roll(x, -1, 0)
    d = q - x
    require(len(x) > 2 and norm(d).min() > eps, "zero length fold interval")
    hi, lo = np.maximum(q, x), np.minimum(q, x)
    n = len(x)
    # Sort by x to test even exact collinear cases, including vertices.
    count = 0
    order = lo[:, 0].argsort()
    right = np.searchsorted(lo[order, 0], hi[:, 0] + eps, side="right")
    for k, i in enumerate(order):
        j = order[k + 1 : right[i]]
        j = j[
            (np.abs(j - i) > 1)
            & (np.abs(j - i) < n - 1)
            & (lo[j, 1] <= hi[i, 1] + eps)
            & (hi[j, 1] >= lo[i, 1] - eps)
        ]
        if len(j) == 0:
            continue

        def straddles(a, b):
            unit = d[a] / np.expand_dims(norm(d[a]), -1)

            def side(r):
                w = r - x[a]
                return w[..., 0] * unit[..., 1] - w[..., 1] * unit[..., 0]

            s0, s1 = side(x[b]), side(q[b])
            return (np.minimum(s0, s1) <= eps) & (np.maximum(s0, s1) >= -eps)

        count += int(np.sum(straddles(i, j) & straddles(j, i)))
    return count


def determinant(x):
    u, v = (x[:, 1:] - x[:, :1]).transpose(1, 0, 2)
    return u[:, 0] * v[:, 1] - v[:, 0] * u[:, 1]


def audit_layout(trial, d):
    x, tri, side, loop = (d[k] for k in ("x", "T", "s", "b"))
    require(np.isfinite(x).all(), "non-finite layout")
    require(np.isin(side, [-1, 1]).all(), "invalid facing")
    require(len(set(loop)) == len(loop), "repeated fold node")
    crossings = simple_boundary(x[loop])
    require(crossings == 0, "fold curve self-intersects or touches")
    sheet = trial["paper"]
    faces = np.asarray(sheet["index"]).reshape(-1, 3)
    original = np.asarray(sheet["xy"]).reshape(-1, 2)[faces]
    raw = np.asarray(sheet["referencePx"]).reshape(-1, 2)[faces]
    ids = d["parents"]
    M = d["M"]
    require(len(tri) == len(ids) == len(side) == len(M), "split face count")
    require(
        tri.min() >= 0 and tri.max() < len(x) and len(np.unique(tri)) == len(x),
        "split vertex indices",
    )
    require(ids.min() >= 0 and ids.max() < len(original), "split parent range")
    require(np.min(M) >= -1e-10 and np.max(abs(M.sum(2) - 1)) < 1e-10, "invalid split barycentrics")
    require(np.max(norm(d["U"] - M @ original[ids])) < 1e-7, "split material correspondence")
    require(np.max(norm(d["R"] - M @ raw[ids])) < 1e-7, "split source correspondence")
    # The same split IDs must address one point on the actual sewn 3-D
    # shell even when a material vertex has two or more addresses on paper.
    xyz = np.asarray(trial["closed"]["xyz"]).reshape(-1, 3)
    closed = np.asarray(trial["closed"]["index"]).reshape(-1, 3)
    weld = np.asarray(sheet["paperToSewn"])
    require(np.array_equal(weld[faces], closed), "wrong seam mapping")
    corners = M @ xyz[closed[ids]]
    lifted = np.empty((len(x), 3))
    lifted[tri] = corners
    weld_error = float(norm(lifted[tri] - corners).max())
    require(weld_error < 1e-7 and norm(lifted[: len(xyz)] - xyz).max() < 1e-7, "split changed a seam")
    # Invert each child chart independently. Recover the parent material,
    # pixel and sewn-space triangle from all of its children.
    uv = d["U"][:, 1:] - d["U"][:, :1]
    to_layout = np.linalg.solve(uv, x[tri[:, 1:]] - x[tri[:, :1]])
    image_points = x[tri[:, :1]] + (original[ids] - d["U"][:, :1]) @ to_layout
    to_child = np.linalg.solve(x[tri[:, 1:]] - x[tri[:, :1]], np.eye(2)[None, :, :])
    st = (image_points - x[tri[:, :1]]) @ to_child
    weights = np.concatenate([1 - st.sum(2, keepdims=True), st], axis=2)
    roundtrip = dict(
        materialMm=float(norm(weights @ d["U"] - original[ids]).max()),
        referencePx=float(norm(weights @ d["R"] - raw[ids]).max()),
        shellMm=float(norm(weights @ lifted[tri] - xyz[closed[ids]]).max()),
        weldMm=weld_error,
    )
    require(max(roundtrip.values()) < 1e-6, "layer to sheet or model drift")
    area = -determinant(d["U"]) / 2
    require(np.min(area) > 0, "inverted material")
    required = -determinant(original) / 2
    actual = np.bincount(ids, area, minlength=len(original))
    error = float(np.max(np.abs(actual - required)))
    require(error < 1e-6, "split changed the rest area")
    signed = determinant(x[tri]) / 2
    ratio = signed * side / area
    require(np.min(ratio) > 0 and np.max(abs(ratio - d["J"])) < 1e-6, "layout turned over")
    poly = x[loop]
    enclosed = float(
        np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - poly[:, 1] * np.roll(poly[:, 0], -1)) / 2
    )
    require(enclosed > 0, "fold orientation")
    n = len(x)
    stats = {}
    for label, k in [("front", 1), ("back", -1)]:
        selected = tri[side == k]
        r, c = selected.ravel(), np.roll(selected, -1, axis=1).ravel()
        edges = set(r * n + c)
        require(len(edges) == len(r), "duplicate edge")
        boundary = edges - set(c * n + r)
        path = loop if k > 0 else loop[::-1]
        require(boundary == set(path * n + np.roll(path, -1)), "inconsistent fold")
        nodes = np.unique(r)
        euler = len(nodes) - (len(edges) + len(boundary)) // 2 + len(selected)
        graph = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(n, n)).tocsr()
        count = sp.csgraph.connected_components(
            graph[nodes][:, nodes], directed=False, return_labels=False
        )
        require(count == 1 and euler == 1, "layer is not a disk")
        covered = float(k * signed[side == k].sum())
        require(abs(covered - enclosed) < 1e-5, "layer area differs from fold")
        stats[label] = dict(
            triangles=len(selected), areaMm2=covered, euler=euler, components=int(count)
        )
    # Scales in this idealized layout must never be reused as a pressure estimate.
    F = np.linalg.solve(d["U"][:, 1:] - d["U"][:, :1], x[tri[:, 1:]] - x[tri[:, :1]])
    h = np.linalg.svd(F, compute_uv=False)
    return dict(
        **stats,
        faces=len(tri),
        foldEdges=len(loop),
        crossings=crossings,
        reversed=int(np.sum(ratio <= 0)),
        minAreaRatio=float(ratio.min()),
        maxAreaRatio=float(ratio.max()),
        maxRestAreaErrorMm2=error,
        roundtrip=roundtrip,
        overHalf=float(area[h[:, 0] > 1.5].sum() / area.sum()),
        belowHalf=float(area[h[:, 1] < 0.5].sum() / area.sum()),
        peakStretch=float(h[:, 0].max() - 1),
    )


def summarize(trial, layout, history, xyz=None):
    test = audit_layout(trial, layout)
    # Only after the geometry checks are complete do we read the photo marks.
    projected = projection(trial, layout, xyz)
    projected.update(geometry=test, history=history, physicalDrape=False, productionReady=False)
    return projected


if __name__ == "__main__":
    if not sys.argv[1:]:
        raise SystemExit("Specify case prefix(es) without .trial.json")
    with tempfile.TemporaryDirectory() as tmp:
        library = Path(tmp) / "layout.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(root / "layout.cpp"),
                "-o",
                str(library),
            ],
            check=True,
        )
        for prefix in sys.argv[1:]:
            trial = json.loads(Path(prefix + ".trial.json").read_text())
            diagnostics = {}
            layout, history = run(trial, library, diagnostics=diagnostics)
            result = summarize(trial, layout, history)
            result["forearms"] = diagnostics
            np.savez_compressed(prefix + ".layer.npz", **layout)
            Path(prefix + ".layer.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
            print(prefix, result["geometry"], result["visible"], result["pose"])

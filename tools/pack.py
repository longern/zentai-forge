"""Build the continuous print atlas offline from the labelled shell.

The strip projections are registration landmarks only. The solver never reads
artwork. All sizes share face order, anatomical seams and print coordinates.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

SIZE = np.array([1200, 1600])
PATHS = json.loads(Path("src/engine/regions.json").read_text())


def panel(key):
    group = ["", "M", "E", "M", "M", "M", "M", "B", "D", "A", "A", "A", "C", "E", "D"]
    label = group[abs(key)]
    return label if label == "M" else label + ("-R" if key > 0 else "-L")


def det(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def norm(a):
    return np.sqrt((a * a).sum(-1))


def normal(a):
    return a[..., ::-1] * [1, -1]


def area(path):
    return det(path, np.roll(path, -1, axis=0)).sum() / 2


def contour(key):
    # Keep all corners. Subdivide Bezier curves to well below a single
    # print pixel. The final trim still uses the unmodified Bezier path.
    points = []
    for cmd, args in re.findall("([MCL])([^MCLZ]+)", PATHS[key]):
        p = np.fromstring(args, sep=" ").reshape(-1, 2)
        if cmd == "C":
            t = np.linspace(0, 1, 257)[1:, None]
            points.extend(
                points[-1] * (1 - t) ** 3
                + 3 * p[0] * t * (1 - t) ** 2
                + 3 * p[1] * t * t * (1 - t)
                + p[2] * t**3
            )
        else:
            points.extend(p)
    p = np.array(points)
    if np.array_equal(p[-1], p[0]):
        p = p[:-1]
    return p if area(p) < 0 else p[::-1]


def boundary(tri):
    edges = tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    _, ids, counts = np.unique(
        np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True
    )
    assert counts.max() <= 2
    edges = edges[ids[counts == 1]]
    links = dict(edges.tolist())
    assert len(links) == len(edges)
    loops = []
    while links:
        a = next(iter(links))
        path = [a]
        while (b := links.pop(a)) != path[0]:
            path.append(b)
            a = b
        loops.append(np.array(path))
    return loops


def disk(tri, weld, xyz, guide):
    # Start with the actual anatomical boundary. A sleeve is a cylinder,
    # for instance, so it needs a single lengthwise cut. Route only the
    # required cuts on marked chart edges. Prefer the opposite sides of the
    # paper over nearby registration lines.
    loops = sorted(boundary(weld[tri]), key=len, reverse=True)
    edges = {}
    pairs = []
    for path in boundary(tri):
        for a, b in zip(path, np.roll(path, -1)):
            other = edges.pop((weld[b], weld[a]), None)
            if other is None:
                edges[weld[a], weld[b]] = a, b
            else:
                d, c = other
                pairs.append((a, b, c, d))
    seams = set()
    # A closed fingertip can have one small opening, entirely at the base.
    # Continue the marked seam up to the far end so the two sides unfold.
    if len(loops) == 1 and pairs:
        shell = np.unique(tri)
        lip = shell[np.isin(weld[shell], loops[0])]
        if norm(np.ptp(guide[lip], axis=0)) < 0.5 * norm(np.ptp(guide[shell], axis=0)):
            candidates = np.unique(np.asarray(pairs))
            distance = cKDTree(guide[lip]).query(guide[candidates])[0]
            loops.append([weld[candidates[distance.argmax()]]])
    if len(loops) > 1:
        a, b, c, d = np.asarray(pairs).T
        gap = (norm(guide[a] - guide[c]) + norm(guide[b] - guide[d])) / 2
        cost = norm(xyz[weld[a]] - xyz[weld[b]]) / np.maximum(gap, 1) ** 2
        graph = coo_matrix((cost, (weld[a], weld[b])), (len(xyz),) * 2).tocsr()
        trunk = list(loops.pop(0))
        while loops:
            ds, prev, _ = dijkstra(
                graph,
                directed=False,
                indices=trunk,
                min_only=True,
                return_predecessors=True,
            )
            loop = loops.pop(min(range(len(loops)), key=lambda j: ds[loops[j]].min()))
            a = loop[ds[loop].argmin()]
            assert np.isfinite(ds[a]), "No connected cut path"
            trunk.extend(loop)
            while prev[a] >= 0:
                b = prev[a]
                seams.add(tuple(sorted((a, b))))
                trunk.append(b)
                a = b
    parent = np.arange(len(weld))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for a, b, c, d in pairs:
        if tuple(sorted((weld[a], weld[b]))) not in seams:
            parent[root(a)] = root(c)
            parent[root(b)] = root(d)
    orig = np.unique(tri)
    ids, assign = np.unique([root(i) for i in orig], return_inverse=True)
    local = np.full(len(weld), -1)
    local[orig] = assign
    faces = local[tri]
    (rim,) = boundary(faces)
    assert len(ids) - (len(faces) + len(rim)) // 2 == 1
    seed = np.column_stack(
        [np.bincount(assign, weights=v) / np.bincount(assign) for v in guide[orig].T]
    )
    return orig, assign, xyz[weld[ids]], seed, faces, rim


def register(path, target):
    # Monotone circular correspondence between approximate garment marks
    # and arc length on the actual cut. Avoid snapping several points to
    # the same reflex corner.
    n = len(target)
    curve = np.vstack((path, path[0]))
    s = np.r_[0, norm(np.diff(curve, axis=0)).cumsum()]
    length = s[-1]
    pitch = length / n

    def at(t):
        return np.column_stack([np.interp(t % length, s, c) for c in curve.T])

    base = at(np.arange(n) * pitch)
    errors = [np.square(np.roll(base, i, axis=0) - target).sum() for i in range(n)]
    uniform = (np.arange(n) - np.argmin(errors)) * pitch
    sample = np.arange(0, length, 0.2)
    near = sample[cKDTree(at(sample)).query(target)[1]]
    pos = near + np.round((uniform - near) / length) * length

    def energy(t):
        xy = at(t)
        tangent = (at(t + 0.02) - at(t - 0.02)) / 0.04
        residual = xy - target
        step = np.roll(t, -1) - t
        step[-1] += length
        diff = step - pitch
        low = np.minimum(step - 0.28 * pitch, 0)
        penalty = 6 * diff + 2000 * low
        grad = (residual * tangent).sum(1) + np.roll(penalty, 1) - penalty
        return 0.5 * ((residual**2).sum() + 6 * diff @ diff + 2000 * low @ low), grad

    pos = minimize(energy, pos, method="L-BFGS-B", jac=True, options={"maxiter": 300}).x
    assert np.all(np.diff(pos) > 0) and pos[-1] < pos[0] + length
    return at(pos), pos, s, at


def shell_boundary(path, seed, faces, rim):
    # Circumscribe each corresponding arc with a mesh edge. The small
    # margin covers the subpixel footprint of the analytical cutting mask.
    # Constrain "ears" (faces with three boundary points) at the same time.
    p, t, s, at = register(path, seed[rim])
    n = len(rim)
    ids = np.full(len(seed), -1)
    ids[rim] = np.arange(n)
    # A three-edge cycle can also contain an entire fan of inner
    # triangles. Its orientation constrains the rim in the same way.
    graph = [set() for _ in rim]
    for i, j, k in ids[faces]:
        for u, v in ((i, j), (j, k), (k, i)):
            if min(u, v) >= 0:
                graph[min(u, v)].add(max(u, v))
    ears = [
        (i, j, k)
        for i, adj in enumerate(graph)
        for j in sorted(adj)
        for k in sorted(adj & graph[j])
    ]
    a, b, c = np.array(ears, dtype=int).reshape(-1, 3).T
    end = np.r_[t[1:], t[0] + s[-1]]
    samples = t[:, None] + (end - t)[:, None] * np.linspace(0, 1, 17)
    points = at(samples.ravel()).reshape(n, -1, 2)
    scale = norm(np.roll(p, -1, axis=0) - p)
    pitch = s[-1] / n

    def solve(flat, weight):
        u = flat.reshape(-1, 2)
        e = np.roll(u, -1, axis=0) - u
        r = points - u[:, None, :]
        signs = det(e[:, None, :], r)
        k = np.argmax(signs, axis=1)
        l = np.maximum(norm(e), 0.001)
        d = signs[np.arange(n), k] / l
        violation = np.maximum(d + 0.60, 0)
        v = normal(r[np.arange(n), k]) / l[:, None] - e * (d / l**2)[:, None]
        g = violation[:, None] * v
        grad = np.roll(g, 1, axis=0) - g + violation[:, None] * normal(e) / l[:, None]
        unit = (np.roll(p, -1, axis=0) - p) / scale[:, None]
        projected = (e * unit).sum(1)
        short = np.minimum(projected - 0.30 * scale, 0)
        g = unit * short[:, None]
        grad += np.roll(g, 1, axis=0) - g
        h = np.maximum(det(u[b] - u[a], u[c] - u[a]) / pitch + 0.035 * pitch, 0)
        for i, j, k in [(a, b, c), (b, c, a), (c, a, b)]:
            np.add.at(grad, i, normal(u[j] - u[k]) * (h / pitch)[:, None])
        res = u - p
        return 0.5 * (
            (res**2).sum() + weight * (violation @ violation + short @ short + h @ h)
        ), (res + weight * grad).ravel()

    x = p.ravel()
    for weight in (20, 800, 30000):
        x = minimize(
            solve,
            x,
            args=(weight,),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 200, "ftol": 1e-11},
        ).x
    return x.reshape(-1, 2)


def check_rim(path, rim):
    from matplotlib.path import Path as Polygon

    # Certify containment after float32 storage. Subdivide the exact Bezier
    # segments in contour(), including every corner, then test spacing and
    # clearance in the same units as the panel outline.
    def samples(poly):
        s = np.r_[0, norm(np.roll(poly, -1, axis=0) - poly).cumsum()]
        t = np.arange(0, s[-1], 0.05)
        return np.column_stack(
            [np.interp(t, s, c) for c in np.vstack((poly, poly[0])).T]
        )

    curve = samples(path)
    assert Polygon(rim).contains_points(curve).all(), "Incomplete panel coverage"
    clearance = cKDTree(curve).query(samples(rim))[0].min()
    assert clearance > 0.22, "Insufficient clearance at print resolution"
    return clearance


def check_atlas(rings):
    from matplotlib.path import Path as Polygon

    first = np.vstack(rings)
    last = np.vstack([np.roll(r, -1, axis=0) for r in rings])
    # Exact common endpoints are allowed only for adjacent edges in a ring.
    assert len(np.unique(first, axis=0)) == len(first)
    for a, b in zip(first, last):
        orient = det(a - b, first - a) * det(a - b, last - a)
        reverse = det(first - last, a - first) * det(first - last, b - first)
        assert not np.any((orient < 0) & (reverse < 0)), "Crossing panel edges"
    for r in rings:
        assert (
            not Polygon(r)
            .contains_points([other[0] for other in rings if other is not r])
            .any()
        )


def solve_panel(xyz, seed, faces, rim, edge):
    # Rest metric in each triangle's own tangent plane, with the two
    # singular values measured relative to the panel's mean scale.
    q = seed.copy()
    q[rim] = edge
    free = np.setdiff1d(np.arange(len(q)), rim)
    active = faces[np.isin(faces, free).any(axis=1)]
    a, b, c = faces.T
    surf = norm(np.cross(xyz[b] - xyz[a], xyz[c] - xyz[a])).sum() / 2
    rest = xyz * np.sqrt(-area(edge) / surf)
    a, b, c = active.T
    x = rest[b] - rest[a]
    y = rest[c] - rest[a]
    base = norm(x)
    h = norm(np.cross(x, y)) / base
    span = (x * y).sum(1) / base
    p = 1 / base
    r = span / (base * h)
    s = -1 / h
    weight = np.maximum(0.5 * base * h, 0.1)
    # Scale the variables by the diagonal stiffness. A positive
    # regularisation of det(J) permits untangling an inverted initial guess.
    idx = np.r_[a, b, c]
    coeff = np.bincount(
        idx,
        weights=np.r_[
            weight * (p**2 + (r + s) ** 2), weight * (p**2 + r**2), weight * s**2
        ],
        minlength=len(q),
    )
    pre = (1 / np.sqrt(coeff[free]))[:, None]
    p, r, s = p[:, None], r[:, None], s[:, None]

    def energy(flat, eps):
        q[free] = flat.reshape(-1, 2) * pre
        e = q[b] - q[a]
        u = e * p
        v = e * r + (q[c] - q[a]) * s
        d = det(u, v)
        length = np.sqrt(d * d + eps * eps)
        inv = np.where(d > 0, 2 / (d + length), 2 * (length - d) / (eps * eps))
        stretch = (u * u + v * v).sum(1) + 0.5 * (1 + d * d)
        scale = weight * inv
        val = scale @ stretch
        grad_d = (scale * (d - stretch / length))[:, None]
        gu = 2 * scale[:, None] * u + grad_d * normal(v)
        gv = 2 * scale[:, None] * v - grad_d * normal(u)
        gb = gu * p + gv * r
        gc = gv * s
        g = np.column_stack(
            [
                np.bincount(idx, weights=column, minlength=len(q))
                for column in np.vstack((-gb - gc, gb, gc)).T
            ]
        )
        # Retain soft registration to the original anatomical landmarks.
        diff = q[free] - seed[free]
        stiffness = 0.014
        return val + 0.5 * stiffness * (diff**2).sum(), (
            (g[free] + stiffness * diff) * pre
        ).ravel()

    flat = (q[free] / pre).ravel()
    for eps in (1.0, 0.25, 0.05, 0.01, 0.002, 0.0001):
        opt = minimize(
            energy,
            flat,
            args=(eps,),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 280, "ftol": 1e-11, "maxcor": 8},
        )
        flat = opt.x
        q[free] = flat.reshape(-1, 2) * pre
        d = det(q[c] - q[a], q[b] - q[a])
        if eps <= 0.01 and d.min() > 0.001:
            break
    return q


def main(source, atlas, dest):
    data = Path(source).read_bytes()
    n, k, l = map(int, np.frombuffer(data, "<u4", 3))
    xyz = np.frombuffer(data, "<f4", n * 3, 12).reshape(-1, 3).astype(float)
    rows = np.frombuffer(data, "<u2", k * 4, 12 + n * 12).reshape(-1, 4).astype(int)
    tri = np.frombuffer(data, "<u2", l, 12 + n * 12 + k * 8).reshape(-1, 3).astype(int)
    guide = np.fromfile(atlas, "<f4").reshape(-1, 2) * SIZE
    pieces = np.array([panel(k - 16) for k in rows[tri[:, 0], 1]])
    uv = np.zeros_like(guide)
    rings = []
    for key in PATHS:
        selection = tri[pieces == key]
        orig, assign, xyz0, seed, faces, rim = disk(selection, rows[:, 0], xyz, guide)
        path = contour(key)
        edge = shell_boundary(path, seed, faces, rim)
        flat = solve_panel(xyz0, seed, faces, rim, edge)
        flat = (flat / SIZE).astype("<f4") * SIZE
        # A triangulated disk with one simple boundary and consistent
        # orientation has degree one inside, zero outside.
        a, b, c = flat[faces].transpose(1, 0, 2)
        signed = det(b - a, c - a)
        assert np.all(signed < 0), f"{key}: folded or degenerate face"
        assert abs(0.5 * signed.sum() - area(flat[rim])) < 1e-6
        clearance = check_rim(path, flat[rim])
        rings.append(flat[rim])
        uv[orig] = flat[assign]
        print(
            key,
            len(faces),
            "faces, min edge clearance",
            round(clearance, 3),
            flush=True,
        )
    check_atlas(rings)
    assert np.all((uv > 0) & (uv < SIZE))
    with open(dest, "wb") as out:
        out.write(data[: 12 + n * 12])
        (uv / SIZE).astype("<f4").tofile(out)
        rows[:, 0].astype("<u2").tofile(out)
        tri.astype("<u2").tofile(out)


if __name__ == "__main__":
    main(*sys.argv[1:])

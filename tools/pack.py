"""Build the continuous print atlas offline from the labelled shell.

The strip projections are registration landmarks only. The solver never reads
artwork. All sizes share face order, anatomical seams and print coordinates.
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
from hands import align, joints, stitch
from notches import neighbours, register_notches, slit_tips, sole_marks
from matplotlib.path import Path as Polygon
from refine import (
    combine,
    index_edges,
    refine,
    sample_coordinates,
    split_at_corners,
    write,
)
from relax import relax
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
    return xyz[weld[ids]], seed, faces, rim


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
    return pos, s, at


def check_atlas(rings):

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


def solve_panel(metric, seed, faces, rim, edge):
    # Rest metric in each triangle's own tangent plane, with the two
    # singular values measured relative to the panel's mean scale.
    q = seed.copy()
    q[rim] = edge
    free = np.setdiff1d(np.arange(len(q)), rim)
    moving = np.isin(faces, free).any(axis=1)
    a, b, c = metric.transpose(1, 0, 2)
    surf = norm(np.cross(b - a, c - a)).sum() / 2
    scale = np.sqrt(-area(edge) / surf)
    # A trial scale of 1.25 mm per traced pixel. Discourage very short
    # rest directions, with a margin to the 50% material screen.
    min_span = 10 / (1.25 * 1.40 * scale)
    x = (b - a)[moving] * scale
    y = (c - a)[moving] * scale
    a, b, c = faces[moving].T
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

    # Keep the triangle's centre inside the cut at production resolution.
    # With the rim fixed this is a linear constraint on the opposite vertex.
    ids = np.full(len(seed), -1)
    ids[rim] = np.arange(len(rim))
    near = faces[(ids[faces] >= 0).sum(1) == 2]
    ii = (ids[near] < 0).argmax(1)
    inner, o, h0 = near[np.arange(len(near))[:, None], (ii[:, None] + [0, 1, 2]) % 3].T
    inside = normal(q[h0] - q[o])
    inside /= norm(inside)[:, None]
    origin = q[o].copy()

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
        if eps <= 0.01:
            # Rotation-invariant print distortion. A robust transition
            # favours near-conformal faces without concentrating stresses
            # from a few unavoidable high-curvature tips in their neighbours.
            trace = stretch - 0.5 * (1 + d * d)
            ratio = trace * inv
            excess = np.maximum(ratio - 2.24, 0.)
            soft = 1 / (0.095 + excess**2)
            val += 3.0 * weight @ (excess**2 * soft)
            grad = 0.57 * weight * excess * soft**2
            scale += grad * inv
            grad_d -= (grad * ratio / length)[:, None]
            # Singular values of d(paper)/d(body). Smooth the repeated
            # eigenvalue, and defer the term during initial untangling.
            delta = np.sqrt(np.maximum(trace**2 - 4 * d**2, 0.) + 1.e-5)
            major = np.sqrt((trace + delta) / 2.)
            minor = d / major
            low = np.minimum(minor - min_span, 0.)
            val += 12 * weight @ low**2
            grad = 24 * weight * low / delta
            scale -= 0.5 * grad * minor
            grad_d += (grad * major)[:, None]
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
        if eps <= 0.01:
            delta = np.minimum(((q[inner] - origin) * inside).sum(1) - 0.55, 0)
            amp = 1200
            np.add.at(g, inner, amp * delta[:, None] * inside)
            val += 0.5 * amp * (delta @ delta)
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
            options={"maxiter": 390, "ftol": 1e-11, "maxcor": 8},
        )
        flat = opt.x
        q[free] = flat.reshape(-1, 2) * pre
        d = det(q[c] - q[a], q[b] - q[a])
        if eps <= 0.01 and d.min() > 0.001:
            break
    return q


def main(shell, source, atlas, weights, basis, dest):
    bones = joints(weights)
    data = Path(source).read_bytes()
    n, k, corners = map(int, np.frombuffer(data, "<u4", 3))
    v = np.load(shell)["atlas"]
    rows = np.frombuffer(data, "<u2", k * 4, 12 + n * 12).reshape(-1, 4).astype(int)
    tri = (
        np.frombuffer(data, "<u2", corners, 12 + n * 12 + k * 8)
        .reshape(-1, 3)
        .astype(int)
    )
    guide = np.fromfile(atlas, "<f4").reshape(-1, 2) * SIZE
    pieces = np.array([panel(k - 16) for k in rows[tri[:, 0], 1]])
    mates = neighbours(rows[tri, 0], pieces)
    catalog = {}
    blocks = {}
    for key in PATHS:
        selection = tri[pieces == key]
        pts, seed, faces, rim = disk(selection, rows[:, 0], v, guide)
        path = contour(key)
        metric = pts[faces]
        anchors = None
        if key[0] in ("A", "C"):
            faces, rim, seed, anchors = stitch(
                pts,
                seed,
                faces,
                rim,
                bones[-1 if key.endswith("L") else 1][1:, -1],
                key,
                boundary,
            )
        blocks[key] = (faces, rows[selection, 0], rim, seed, path, anchors, metric)
    sole = sole_marks(contour("M"), contour("B-L"))
    tips = slit_tips({k: b[:3] for k, b in blocks.items()}, mates)
    for key, (faces, surface, rim, seed, path, anchors, metric) in blocks.items():
        t, s, at = register(path, seed[rim])
        if anchors:
            t = align(t, s, path, rim, anchors)
        t, pins = register_notches(
            key, faces, surface, rim, mates, v, t, s, at, anchors, tips, sole
        )
        seed, t = relax(metric, seed, faces, rim, t, s[-1], at, pins)
        catalog[key] = {
            "surface": surface,
            "metric": metric,
            "seed": seed,
            "faces": faces,
            "rim": rim,
            "curves": list(split_at_corners(s, at, t)),
            "at": at,
            "path": path,
        }
    counts = index_edges(catalog)
    results = {}
    sample = {}
    rings = []
    for key, m in catalog.items():
        seed, faces, rim, metric, edge, source, bc = refine(key, m, counts)
        q = solve_panel(metric, seed, faces, rim, edge)
        q = (q / SIZE).astype("<f4") * SIZE
        a, b, c = q[faces].transpose(1, 0, 2)
        signed = det(b - a, c - a)
        assert np.all(signed < 0), f"{key}: folded or degenerate face"
        assert abs(0.5 * signed.sum() - area(q[rim])) < 1e-5
        assert Polygon(q[rim]).contains_points(m["path"]).all(), (
            f"{key}: incomplete coverage"
        )
        assert Polygon(m["path"]).contains_points((a + b + c) / 3).all(), (
            f"{key}: clipped face centres"
        )
        rings.append(q[rim])
        results[key] = {"q": q, "faces": faces, "source": source, "bc": bc}
        inner = sample_coordinates(q, faces, rim)
        inner = (inner / SIZE).astype("<f4") * SIZE
        a, b, c = inner[faces].transpose(1, 0, 2)
        assert np.all(det(b - a, c - a) < 0), f"{key}: inverted texture coordinates"
        assert Polygon(m["path"]).contains_points(inner).all()
        sample[key] = {**results[key], "q": inner}
        print(key, len(faces), "faces", flush=True)
    check_atlas(rings)
    raster = combine(rows, tri, pieces, results, n)[0]
    uv, weld, index, records, parents, bary = combine(rows, tri, pieces, sample, n)
    assert np.all((uv > 0) & (uv < SIZE))
    shape = Path(basis).read_bytes()
    base = np.frombuffer(shape, "<f4", n * 3).reshape(-1, 3)
    write(dest, base, shape[n * 12 :], uv, weld, index, records, raster)
    from landmarks import project

    project(Path(dest).parent, rows[tri, 0], parents, bary, bones, v, weld, index, uv)


if __name__ == "__main__":
    main(*sys.argv[1:])

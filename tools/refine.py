"""Conforming refinement for curved print boundaries, in bind coordinates."""

from collections import defaultdict
from itertools import pairwise

import numpy as np

RASTER_MARGIN = 0.055


def split_at_corners(s, at, t):
    period = s[-1]
    polygon = at(s[:-1])
    v = np.roll(polygon, -1, 0) - polygon
    w = v / np.linalg.norm(v, axis=1)[:, None]
    knots = s[:-1][np.linalg.norm(w - np.roll(w, 1, 0), axis=1) > 0.07]
    corners = np.sort((knots - t[0]) % period + t[0])
    # Pin to turns instead of approximating a turn with many tiny edges.
    if not len(corners):
        corners = np.array([t[0]])
    corners = np.r_[corners[-1] - period, corners, corners[0] + period]
    b = t.copy()
    for i, p in enumerate(t):
        j = np.argmin(abs(corners - p))
        delta = corners[j] - p
        if abs(delta) < min(
            0.45,
            0.45 * min((t[(i + 1) % len(t)] - p) % period, (p - t[i - 1]) % period),
        ):
            b[i] += delta

    def knot(a, z):
        times = np.linspace(a, z, 65)
        q = at(times)
        v = q[-1] - q[0]
        delta = q - q[0]
        err = np.abs(v[0] * delta[:, 1] - v[1] * delta[:, 0]) / np.linalg.norm(v)
        if err.max() < 0.02 or z - a < 0.55:
            return []
        mid = times[np.argmax(err)]
        mid = np.clip(mid, a + 0.25, z - 0.25)
        return knot(a, mid) + [mid] + knot(mid, z)

    for a, z in zip(b, np.r_[b[1:], b[0] + period]):
        control = (
            [a] + list(corners[(corners > a + 0.0001) & (corners < z - 0.0001)]) + [z]
        )
        out = [a]
        for left, r in pairwise(control):
            out.extend(knot(left, r))
            out.append(r)
        yield out


def index_edges(catalog):
    # Pair edge slots both in 3D and on the flat sheet. A cut separates
    # two UV paths, and a finger slit can identify two different 3D paths.
    nodes = {}

    def root(k):
        while k in nodes:
            k = nodes[k]
        return k

    sizes = {}
    for key, m in catalog.items():
        segment = {}
        rim = m["rim"]
        for i, (a, b) in enumerate(zip(rim, np.roll(rim, -1))):
            segment[min(a, b), max(a, b)] = len(m["curves"][i]) - 1
        P = set(rim)
        for f, g in zip(m["faces"], m["surface"]):
            for i in range(3):
                a, b = sorted([f[i], f[(i + 1) % 3]])
                u, v = sorted([g[i], g[(i + 1) % 3]])
                x = (key, a, b)
                y = (u, v)
                if root(x) != root(y):
                    nodes[root(x)] = root(y)
                sizes[x] = segment.get((a, b), 2 if a in P and b in P else 1)
    counts = defaultdict(int)
    for k, num in sizes.items():
        r = root(k)
        counts[r] = max(counts[r], num)
    return {k: counts[root(k)] for k in sizes}


def refine(key, m, counts):
    seed = m["seed"]
    rim = m["rim"]
    faces = m["faces"]
    new_seed = list(seed)
    new_rim = []
    new_edge = []
    div = {}
    for i, (a, b) in enumerate(zip(rim, np.roll(rim, -1))):
        num = counts[key, min(a, b), max(a, b)]
        knots = list(m["curves"][i])
        while len(knots) <= num:
            j = np.argmax(np.diff(knots))
            knots.insert(j + 1, (knots[j] + knots[j + 1]) / 2)
        r = m["at"](np.array(knots[:-1]))
        ids = [a] + list(range(len(new_seed), len(new_seed) + num - 1))
        new_seed.extend(r[1:])
        new_rim.extend(ids)
        new_edge.extend(r)
        div[a, b] = ids[1:]
    refined = []
    source = []
    barys = []
    for k, f in enumerate(faces):
        pts = []
        coords = []
        for j in range(3):
            a, b = f[j], f[(j + 1) % 3]
            num = counts[key, min(a, b), max(a, b)]
            if num > 1 and (a, b) not in div:
                mid = list(range(len(new_seed), len(new_seed) + num - 1))
                div[a, b] = mid
                div[b, a] = mid[::-1]
                new_seed.extend(np.linspace(seed[a], seed[b], num + 1)[1:-1])
            for u, p in enumerate([a] + div.get((a, b), [])):
                pts.append(p)
                coeff = np.zeros(3, dtype=int)
                coeff[j] = num - u
                coeff[(j + 1) % 3] = u
                coords.append(coeff)
        if len(pts) == 3:
            refined.append(f)
            source.append(k)
            barys.append(np.eye(3, dtype=int))
        else:
            center = len(new_seed)
            new_seed.append(seed[f].mean(0))
            for i in range(len(pts)):
                refined.append([center, pts[i - 1], pts[i]])
                source.append(k)
                barys.append([np.ones(3, dtype=int), coords[i - 1], coords[i]])
    refined = np.array(refined)
    barys = np.array(barys)
    source = np.array(source)
    q = np.array(new_edge)
    v = np.roll(q, -1, axis=0) - q
    e = np.stack([-v[:, 1], v[:, 0]], axis=1) / np.linalg.norm(v, axis=1)[:, None]
    md = e + np.roll(e, 1, axis=0)
    # Offset by less than one pixel at 18K for the antialiasing footprint.
    Q = q + RASTER_MARGIN * md / (md * e).sum(1)[:, None]
    return (
        np.array(new_seed),
        refined,
        np.array(new_rim),
        barys / barys.sum(-1, keepdims=True) @ m["metric"][source],
        Q,
        source,
        barys,
    )


def combine(rows, tri, pieces, results, n):
    # Original drawing indices belong to 27 charts. The geometric vertex
    # belongs to the welded body, including either side of an actual seam.
    weld = list(rows[:, 0])
    uv = np.full((len(weld), 2), np.nan)
    added = {}
    drawing = {}
    records = []
    all_idx = []
    parents = []
    coeff = []

    def vertex(q, g, b):
        loc = np.nonzero(b)[0]
        if len(loc) == 1:
            index = g[loc[0]]
            uv[index] = q
            return index
        ids = g[loc]

        def key(ids):
            return tuple(sorted(zip(map(int, ids), map(int, b[loc]))))

        name = key(ids)
        if name in drawing:
            i = drawing[name]
            assert np.array_equal(uvlist[i], q)
            return i
        w = key(rows[ids, 0])
        if w not in added:
            src = np.zeros((3, 2), dtype=int)
            src[: len(w)] = w
            records.append(src.ravel())
            added[w] = n + len(added)
        i = len(weld)
        drawing[name] = i
        uvlist[i] = q
        weld.append(added[w])
        return i

    uvlist = {}
    for name, data in results.items():
        pos = np.nonzero(pieces == name)[0][data["source"]]
        point = data["q"][data["faces"]]
        for f, p, b in zip(pos, point, data["bc"]):
            all_idx.append([vertex(x, tri[f], w) for x, w in zip(p, b)])
            parents.append(f)
            coeff.append(b)
    idx = np.asarray(all_idx)
    order = np.argsort(parents, kind="stable")
    uv = np.vstack((uv, list(uvlist.values())))
    assert np.isfinite(uv).all() and len(weld) < 65536 and n + len(records) < 65536
    return (
        uv,
        np.array(weld),
        idx[order],
        np.array(records),
        np.array(parents)[order],
        np.array(coeff)[order],
    )


def sample_coordinates(q, faces, rim):
    # q covers the edge samples of the 4x MSAA rasterizer. A surface
    # coordinate belongs inside the path, including at a cut edge. Slide
    # it inward by the raster margin plus 0.54 pixel at 18K. Propagate
    # the displacement harmonically to avoid turning narrow faces over.
    delta = np.roll(q[rim], -1, axis=0) - q[rim]
    n = (
        np.stack([-delta[:, 1], delta[:, 0]], axis=1)
        / np.linalg.norm(delta, axis=1)[:, None]
    )
    m = n + np.roll(n, 1, axis=0)
    shift = np.zeros_like(q)
    shift[rim] = -(RASTER_MARGIN + 0.036) * m / (m * n).sum(1)[:, None]
    a = faces.ravel()
    b = np.roll(faces, 1, axis=1).ravel()
    degree = np.bincount(a)
    for _ in range(8):
        laplace = np.stack(
            [np.bincount(a, weights=u[b]) / degree for u in shift.T], axis=1
        )
        laplace[rim] = shift[rim]
        shift = laplace
    return q + shift


def write(dest, base, modes, uv, weld, idx, records, raster):
    with open(dest, "wb") as out:
        np.array([len(base), len(weld), idx.size], dtype="<u4").tofile(out)
        base.astype("<f4").tofile(out)
        (uv / [1200, 1600]).astype("<f4").tofile(out)
        weld.astype("<u2").tofile(out)
        idx.astype("<u2").tofile(out)
        out.write(modes)
        records.astype("<u2").tofile(out)
        (raster / [1200, 1600]).astype("<f4").tofile(out)

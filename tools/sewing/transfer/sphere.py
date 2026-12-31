"""Progressively embed a closed triangular sphere, keeping each split injective."""

from ctypes import c_double, c_void_p
from time import perf_counter

import numpy as np


def norm(x):
    return np.linalg.norm(x, axis=-1)


def dot(a, b):
    return np.sum(a * b, axis=-1)


def unit(q):
    return q / np.maximum(1e-22, norm(q)[..., None])


def area(x, f):
    return norm(np.cross(x[f[:, 1]] - x[f[:, 0]], x[f[:, 2]] - x[f[:, 0]])) * 0.5


def det3(x, f):
    return dot(x[f[:, 0]], np.cross(x[f[:, 1]], x[f[:, 2]]))


def progressive(x, t):
    # Collapse a batch of separated edges satisfying the link condition.
    # In reverse the two identical positions produce exactly two zero
    # determinants per split. No simultaneous split shares a face.
    current = np.arange(len(x))
    levels = []
    mass = np.ones(len(x))
    while len(current) > 4:
        n = len(x)
        edge = np.stack([t, np.roll(t, -1, 1)], axis=2).reshape(-1, 2)
        edge = edge[edge[:, 0] < edge[:, 1]]
        count = np.bincount(edge.ravel(), minlength=n)
        dist = norm(x[edge[:, 0]] - x[edge[:, 1]])
        cost = dist * (1 + 0.22 * np.abs(count[edge].sum(1) - 11))
        neighbours = [set() for a in range(n)]
        for a, b in edge.tolist():
            neighbours[a].add(b)
            neighbours[b].add(a)
        busy = set()
        batch = []
        for a, b in edge[np.argsort(cost, kind="stable")].tolist():
            if a in busy or b in busy:
                continue
            if len(neighbours[a] & neighbours[b]) != 2:
                continue
            batch.append((a, b))
            busy.update(neighbours[a])
            busy.update(neighbours[b])
            if len(batch) == n - 4:
                break
        assert batch
        a, b = np.array(batch).T
        kept = np.ones(n, bool)
        kept[b] = False
        m = kept.cumsum() - 1
        m[b] = m[a]
        tt = m[t]
        keep = (tt != np.roll(tt, 1, 1)).all(1)
        assert len(t) - keep.sum() == 2 * len(b)
        levels.append((t, m, a, b, ~keep, current))
        mass[a] += mass[b]
        x[a] += (mass[b] / mass[a])[:, None] * (x[b] - x[a])
        current = current[kept]
        x = x[kept]
        mass = mass[kept]
        t = tt[keep]
    return t, levels


def split(u, step):
    t, m, a, b, gone, _ = step
    d = u[m]
    direc = np.zeros_like(d)
    faces = t[gone]
    # put the disappearing vertex first on each collapsed triangle
    order = np.full(len(m), -1)
    order[b] = np.arange(len(b))
    r = order[faces]
    j = np.argmax(r, axis=1)
    get = lambda k: faces[np.arange(len(faces)), (j + k) % 3]
    dn = unit(np.cross(d[get(1)], d[get(2)]))
    np.add.at(direc, get(0), dn)
    direc[b] = unit(direc[b])
    direc[a] = -direc[b]
    caps = np.full(len(m), np.inf)
    before = det3(d, t[~gone])
    after = det3(d + direc, t[~gone])
    caps.fill(4 / np.sqrt(len(d)))
    assert np.all(before > 0)
    bounds = before / np.maximum(before - after, 1e-22)
    for row in t[~gone].T:
        np.minimum.at(caps, row, bounds)
    s = np.minimum(caps[a], caps[b]) * 0.32
    for v in (a, b):
        d[v] += direc[v] * s[:, None]
    d = unit(d)
    if det3(d, t).min() <= 0:
        raise RuntimeError("split failure")
    return d


def spread(ll, u, t, goal, surface, loops=65):
    u = np.ascontiguousarray(u.copy(), float)
    t = np.ascontiguousarray(t, "i")
    goal = np.ascontiguousarray(goal, float)

    q = surface[t]
    a = np.roll(q, 1, axis=1) - q
    b = np.roll(q, -1, axis=1) - q
    c = dot(a, b) / np.maximum(1.0e-12, norm(np.cross(a, b)))
    coeff = np.ascontiguousarray(np.clip(c, -0.4, 20.0) * 0.92 + 0.08 * np.sqrt(1.0 / 3.0))
    hit = ll.relax(
        c_void_p(u.ctypes.data),
        len(u),
        c_void_p(t.ctypes.data),
        len(t),
        c_void_p(goal.ctypes.data),
        loops,
        c_double(0.12),
        c_void_p(coeff.ctypes.data),
    )
    if hit:
        raise ValueError(f"flip near {hit}")
    return u


def descent(f, n, it=220):
    d = np.zeros(n)
    e, g = f(d)
    memory = []
    for i in range(it):
        a = []
        h = -g
        for s, y, r in memory[::-1]:
            alpha = r * np.dot(h, s)
            h = h - y * alpha
            a.append(alpha)
        if memory:
            s, y, r = memory[-1]
            h = h / (r * np.dot(y, y))
        for (s, y, r), alpha in zip(memory, a[::-1]):
            h += s * (alpha - r * np.dot(h, y))
        m = np.dot(g, h)
        step = 1 if memory else 0.08

        for rep in range(60):
            u = d + h * step
            v, q = f(u)
            if np.isfinite(v) and v < e + 1.0e-4 * step * m:
                break
            step *= 0.5
        else:
            return d, i
        s = u - d
        y = q - g
        dif = np.dot(s, y)
        if dif > 1.0e-16:
            memory.append((s, y, 1 / dif))
            if len(memory) > 14:
                memory.pop(0)
        else:
            memory.clear()
        e, d, g = v, u, q
    return d, it


def fix(lib, x, t, u, final):
    kappa = 0.03
    rounds = 9 if final else 2
    t = np.ascontiguousarray(t, "i")
    fun = lib.obj
    fun.restype = c_double

    sx = area(x, t)
    g = sx / sx.mean()
    goal = 8 * np.pi * (0.0001 + 0.9999 * g / g.mean()) / len(g)
    ww = (0.005 + g) ** 0.6
    q = x[t]
    a = np.roll(q, 1, 1) - q
    b = np.roll(q, -1, 1) - q
    # add a regularizing equilateral component to highly anisotropic metrics
    D = dot(a, b)
    A = norm(np.cross(a, b))[:, 0]
    E = dot(a, a).sum(1)
    r = np.maximum(E * (0.025 if not final else 0.004) - A, 0)
    coeff = (D + 0.5 * r[:, None]) / np.sqrt(A * A + 0.5 * E * r + 0.75 * r * r)[:, None]

    def loss(d):
        E = fun(c_void_p(d.ctypes.data), *args, c_double(kappa))
        return E, G.copy().ravel()

    for i in range(rounds):
        det = det3(u, t)
        assert det.min() > 0
        # Jacobi approximation to local hessian

        m = np.sqrt(
            1
            / np.maximum(
                1e-20,
                np.bincount(
                    t.ravel(),
                    weights=(
                        ww[:, None]
                        * np.maximum(0.08, (np.roll(coeff, 1, 1) + np.roll(coeff, -1, 1)))
                        / det[:, None]
                    ).ravel(),
                ),
            )
        )
        U = np.empty_like(u)
        G = np.zeros_like(u)
        ptrs = [np.ascontiguousarray(p) for p in (u, m, U, G, t, goal, coeff, ww)]
        args = [c_void_p(ptr.ctypes.data) for ptr in ptrs]
        args = args[:4] + [len(x), len(t)] + args[4:]
        d, _ = descent(loss, u.size, 210)
        loss(d)
        u = U
        det = det3(u, t)
        if not np.all(det > 0):
            raise ValueError("spherical fold")
    return u


def sphere(x, t, relax, loss):
    at = perf_counter()
    q, levels = progressive(x.copy(), t.copy())
    print("coarsened", len(levels), perf_counter() - at)
    u = unit(np.array([[1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]], float))
    if det3(u, q)[0] < 0:
        u = -u
    last = 4
    for iteration, step in enumerate(reversed(levels)):
        f, m, a, b, gone, current = step
        u = split(u, step)
        if len(u) < last * 1.33 and len(u) != len(x):
            continue
        last = len(u)
        surface = x[current]
        goal = area(surface, f)
        # A small uniform component protects densely sampled features.
        g = goal / goal.mean()
        g = 8 * np.pi * (0.001 + 0.999 * g / g.mean()) / len(g)
        if len(u) < 1200:
            u = spread(relax, u, f, g, surface)
        else:
            u = spread(relax, u, f, g, surface, 17)
            u = fix(loss, surface, f, u, len(u) == len(x))
        print("map", len(u), "seconds", round(perf_counter() - at, 2), flush=True)
    return u

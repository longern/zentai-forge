"""Calibrate the optional rest shapes. Independent of the browser WebGPU acceptance test."""

import time

import numpy as np
from fem import (
    F,
    Garment,
    Mesh,
    X,
    apply,
    areaVec,
    c,
    diag,
    dot,
    energy,
    guide,
    i as cint,
    laplacian,
    lib,
    names,
    norm,
    p,
    sect,
    setup,
    sla,
    sp,
    unit,
    unitNormal,
    varea,
)
from register import basis, factorized, strain
from scipy.spatial import cKDTree


def springs(s):
    L = s.net
    pairs = L["pairs"]
    ids = L["ids"]
    brk = np.diff(ids) == 0
    lengths = norm(np.diff(s.uv[pairs], axis=0)).mean(1) * brk
    wt = (np.r_[0, lengths] + np.r_[lengths, 0]) / 2
    return pairs, wt


def links(s):
    V = len(s.uv)
    mat = sp.coo_matrix(
        (np.ones(3 * len(s.ft)), (s.ft.ravel(), np.roll(s.ft, -1, axis=1).ravel())), (V, V)
    )
    return mat + mat.T


def pre(s, y, offset=2.5):
    U = y[s.w]
    Q = links(s)
    tangent = Q @ U - Q.sum(1).A1[:, None] * U
    n = s.project(y)[1][s.w]
    d = tangent - dot(tangent, n)[:, None] * n
    edge = np.bincount(s.w)[s.w] > 1
    return U + (edge * offset)[:, None] * unit(d)


def width(s):
    return np.sqrt(norm(areaVec(F, X)).sum() * 0.5 / s.area.sum()) * 0.92 * s.px


def fstats(s, t, q, fn, px):
    r = s.r.copy()
    r[:, :4] *= s.px / px
    e, g, v = energy(np.ascontiguousarray(t, np.int32), np.ascontiguousarray(q), r, fn, report=True)
    h = v[:, 0]
    print(
        "over",
        round(np.average(h > 1.5, weights=s.area) * 100, 3),
        "%",
        (h > 1.5).sum(),
        "flips",
        (v[:, 2] < 0).sum(),
        "strain",
        np.round(np.percentile(h, [50, 95, 99, 100]), 3),
    )
    return h, v[:, 2]


klib = lib
run = klib.trial
run.argtypes = [cint, p, cint, cint] + [p] * 10 + [cint, p, p, p, p]
run.restype = None


def mechanics(
    s,
    y,
    px=1.52,
    isopen=True,
    start=None,
    steps=1024,
    kx=395,
    ky=290,
    cpr=0.055,
    J=0.28,
    fold=600.0,
    shear=25.0,
    kt=0.3,
    kn=0.0,
    coef=0.25,
    inert=0.88,
    line=180.0,
    out=False,
    collider=None,
):
    t = np.ascontiguousarray(s.ft, np.int32) if isopen else s.t
    U = y[s.w] if isopen else y
    p0 = s.project(y)[1]
    n = p0[s.w] if isopen else p0
    fn = unit(apply(t, n))
    r = setup(s.uv * px, s.ft)
    V = len(U)
    a = varea(t, r[:, 4])
    dg = laplacian(V, t, r).diagonal().copy() * (
        max(kx, ky) * 1.2 + 0.68 * fold + 2 * shear
    ) + a * max(kt, kn)
    pairs, w = springs(s)
    pairs = np.int32(pairs)
    w *= px * line
    if not isopen:
        w[:] = 0
        pairs = np.int32(s.w[pairs])
    np.add.at(dg, pairs.ravel(), w.repeat(2))
    opt = np.array([kx, ky, cpr, J, fold, shear, kt, kn, coef, inert], float)
    if start is None:
        start = pre(s, y) if isopen else y
    z = np.ascontiguousarray(start[:, :3]).copy()
    raw = z.copy()
    prev = z.copy()
    cols, planes = collider.arrays() if collider else (np.zeros(V + 1, np.int32), np.empty(0))
    begin = time.time()
    run(
        len(t),
        c(t),
        V,
        len(pairs),
        c(pairs),
        c(w),
        c(z),
        c(U),
        c(n),
        c(r),
        c(fn),
        c(dg),
        c(a),
        c(opt),
        steps,
        c(prev),
        c(raw),
        c(cols),
        c(planes),
    )
    g = norm(z[pairs[:, 0]] - z[pairs[:, 1]])
    print(
        "dt",
        round(time.time() - begin, 2),
        "steady",
        np.round(np.percentile(norm(z - prev), [99, 100]), 4),
        "gap",
        np.round(np.percentile(g, [95, 100]), 3),
        "move",
        np.round(np.percentile(norm(z - U), [50, 95, 100]), 2),
    )
    if out:
        return z, prev, raw
    h, o = fstats(s, t, z, fn, px)
    obj = Mesh(z, t)
    print(
        "self/body",
        len(obj.intersect()) if not isopen else "-",
        len(obj.intersect(s.mesh)),
        "floor",
        o.min().round(3),
        "press",
        np.round(np.percentile(np.maximum(0, dot(raw, n)) / a, [50, 95, 99, 100]), 2),
    )
    return z


def merged(s, z):
    v = np.zeros((s.n, 3))
    np.add.at(v, s.w, z)
    return v / np.bincount(s.w)[:, None]


# A separating plane for each pair of baseline triangles. The actual
# collision test operates on the *new* geometry, not on these supports.
def supports(q, r):
    a = np.roll(q, -1, 1) - q
    b = np.roll(r, -1, 1) - r
    qa = np.cross(a[:, 0], a[:, 1])[:, None]
    qb = np.cross(b[:, 0], b[:, 1])[:, None]
    N = np.concatenate(
        [
            qa,
            qb,
            np.cross(a[:, :, None], b[:, None, :]).reshape(len(a), 9, 3),
            np.cross(qa, a),
            np.cross(qb, b),
        ],
        1,
    )
    N /= np.maximum(1.0e-13, norm(N))[:, :, None]
    N = np.concatenate([N, -N], 1)
    d = (N @ q.transpose(0, 2, 1)).min(2) - (N @ r.transpose(0, 2, 1)).max(2)
    best = d.argmax(1)
    I = np.arange(len(a))
    n = N[I, best]
    radius = d[I, best]
    return n, radius


class Collider:
    def __init__(self, s, y, isopen=True):
        self.s = s
        self.y = y
        self.T = s.ft if isopen else s.t
        self.rows = [[] for _ in range(self.T.max() + 1)]
        self.isopen = isopen
        self.body = s.mesh.x[s.mesh.t]
        self.rest = y[s.t]
        self.seen = set()
        self.extra = 0

    def update(self, z, info=False):
        s = self.s
        shell = Mesh(z, self.T)
        cross = shell.intersect(s.mesh)
        # A triangle can drift across the medial bisector between two
        # facing digit surfaces without actually intersecting either one.
        # Only trust compatible closest points; constrain its centre to its
        # own side using the same displacement halfspace at all 3 corners.
        centres = apply(self.T, z)
        ref = s.project(centres)
        n = unitNormal(self.T, z)
        odd = np.where(dot(n, ref[1]) < 0.075)[0]
        if len(odd):
            Q = self.rest[odd].mean(1)
            m = s.project(Q)[0]
            other = ref[0][odd]
            normal = unit(m - other)
            distance = dot(Q - (other + m) * 0.5, normal)
            if info:
                print("centres", len(odd), "side", distance.min().round(3))
            for f, di, ni in zip(odd, distance, normal):
                if di < 0.0001:
                    continue
                for a in self.T[f]:
                    self.add(a, np.r_[ni, -0.60 * di])
        if not len(cross):
            return len(odd)
        f, g = cross.T
        pts = self.rest[f]
        Q = self.body[g]
        n, d = supports(pts, Q)
        dist = dot(pts - Q[:, :1], n[:, None, :]) - dot(Q - Q[:, :1], n[:, None, :]).max(1)[:, None]
        margin = np.minimum(0.2, np.maximum(0.01, d * 0.75))
        if info:
            print("active", len(f), "slack", np.round(np.percentile(d, [0, 5, 50, 100]), 4))
        for j, edge in enumerate(self.T[f]):
            pair = (f[j], g[j])
            if pair in self.seen:
                continue
            self.seen.add(pair)
            for k, a in enumerate(edge):
                v = np.r_[n[j], margin[j] - dist[j, k]]
                self.add(a, v)
        return len(f) + len(odd)

    def add(self, i, v):
        for j, w in enumerate(self.rows[i]):
            if w[:3] @ v[:3] > 0.9999:
                if v[3] > w[3]:
                    self.rows[i][j] = v
                return
        self.rows[i].append(v)
        self.extra += 1

    def arrays(self):
        cols = np.int32(np.r_[0, np.cumsum(list(map(len, self.rows)))])
        data = np.array([v for row in self.rows for v in row], dtype=float)
        return cols, data


def safe(s, y, isopen, z=None, steps=512, show=True, **kw):
    col = Collider(s, y, isopen)
    for it in range(6):
        z, prev, raw = mechanics(
            s,
            y,
            isopen=isopen,
            start=z,
            out=True,
            collider=col,
            steps=steps if it == 0 else steps // 2,
            **kw,
        )
        v = col.update(z, info=show)
        if not v:
            break
    print("contacts", len(col.seen), "planes", col.extra, "residual", v)
    fn = unit(apply(s.t, s.project(y)[1]))
    h, o = fstats(s, col.T, z, fn, kw.get("px", 1.52))
    if not isopen:
        print("self", len(Mesh(z, col.T).intersect()), "min det", o.min().round(3))
    return z, col


def simulate(s, y, **kwargs):
    z, col = safe(s, y, True, **kwargs)
    v, ct = safe(s, y, False, merged(s, z), **kwargs)
    return z, v


def matrix(s, y, xy=None):
    # Column-wise deformation of 3D shell wrt existing paper coords
    p = s.uv * s.px if xy is None else xy
    g = setup(p, s.ft)
    B = basis(g, s.ft)
    full = (B @ y[s.w]).reshape(-1, 2, 3)
    return B, full, g[:, 4]


def graded(s, p, px):
    import copy

    w = copy.copy(s)
    w.uv = p / px
    w.r = setup(p, w.ft)
    w.px = px
    w.area = w.r[:, 4]
    w.A = varea(w.t, w.area)
    return w


def check(s, y, px=1.50652):
    h, l = strain(s, y)
    return [np.mean(h > 1.5).round(5), *np.percentile(h, [50, 95, 99, 100]).round(3)]


def case(s, y, px=1.50652, *, Xy):
    xy = Xy
    z = graded(s, xy, px)
    m = norm(xy - s.uv * px)
    print(
        "move",
        np.round(np.percentile(m, [50, 95, 99, 100]), 1),
        "area",
        round(z.area.sum() / 1e6, 3),
        "peak",
        check(z, y),
    )
    ab = s.net["pairs"]
    ids = s.net["ids"]
    q = xy[ab]
    A = np.zeros((ids.max() + 1, 2))
    np.add.at(A, ids[:-1], norm(np.diff(q, axis=0)) * (np.diff(ids) == 0)[:, None])
    err = A.max(1) / A.min(1)
    print("ratio", err.max().round(3), s.net["titles"][err.argmax()])
    return z


def solve_grade(
    s,
    Y,
    base,
    lo,
    warm=None,
    reach=18,
    sm=1.0,
    bend=0.2,
    fidelity=0.004,
    maxiter=15,
    step=0.6,
    verbose=False,
    wforce=1.0,
    groups=True,
    modifier=None,
    constraints=None,
):
    # P is rest coordinates in mm, y upwards
    p = base * [1, -1]
    X = p.copy() if warm is None else warm * [1, -1]
    A = setup(base, s.ft)
    W = A[:, 4]
    M = varea(s.ft, W)
    G = laplacian(len(X), s.ft, A)
    H = G * sm + diag(M / reach**2) + bend * G @ diag(1 / M) @ G
    pre = factorized(H)
    if constraints is not None:
        dirs, values = constraints
        inverse = (pre(dirs.transpose(1, 0, 2).reshape(len(p), -1)).reshape(len(p), -1, 2)).transpose(
            1, 0, 2
        )
        raw = dirs.reshape(len(dirs), -1)
        projects = inverse.reshape(len(dirs), -1)
        change = np.linalg.solve(raw @ projects.T, projects)

    t = s.ft
    Y = [v if len(v) == len(X) else v[s.w] for v in Y]
    D = np.array([y[t[:, 1:]] - y[t[:, :1]] for y in Y])
    # Use simultaneous maximum singular constraints from different settled states.
    opts = np.array(lo)
    if opts.ndim == 1:
        opts = opts[:, None]
    for j in range(maxiter):
        r = setup(X * [1, -1], t)[:, :4].reshape(-1, 2, 2)
        F = r.transpose(0, 2, 1) @ D
        x, y = F[:, :, 0], F[:, :, 1]
        a, b, d = dot(x, x), dot(y, y), dot(x, y)
        diff = np.hypot(a - b, 2 * d)
        V = np.sqrt(np.maximum(0.0, (a + b + diff) / 2))
        phi = 0.5 * np.arctan2(2 * d, a - b)
        e = V / opts - 1
        ix = e.argmax(0)
        I = np.arange(len(W))
        stretch = e[ix, I]
        sel = np.where(stretch > 0)[0]
        if verbose and (j % 10 == 0 or j == maxiter - 1):
            print(
                "grade",
                j,
                "peak ratio",
                V.max().round(4),
                "select",
                len(sel),
                "excess",
                stretch.max().round(4),
                "shift",
                norm(X - p).max().round(2),
                flush=True,
            )
        if not len(sel) and not modifier:
            break
        u = phi[ix[sel], sel]
        n = np.c_[np.cos(u), np.sin(u)]
        wt = W[sel] * np.clip(stretch[sel], 0, 0.3)
        V = dot(r[sel], n[:, None, :])
        v = V[:, :, None] * n[:, None, :] * wt[:, None, None]
        g = np.zeros_like(X)
        for k in (1, 2):
            np.add.at(g, t[sel, k], v[:, k - 1])
        np.add.at(g, t[sel, 0], -v.sum(1))
        if modifier:
            modifier(g, X, s)
        upd = pre(g * wforce) - fidelity * (X - p)
        alpha = step
        while alpha > 1.0e-6:
            nxt = X + alpha * upd
            if constraints is not None:
                nxt += ((values - raw @ nxt.ravel()) @ change).reshape(-1, 2)
            D1 = nxt[t[:, 1:]] - nxt[t[:, :1]]
            if np.all(D1[:, 0, 0] * D1[:, 1, 1] - D1[:, 0, 1] * D1[:, 1, 0] > W * 0.65):
                break
            alpha *= 0.5
        X = nxt
    return X * [1, -1]


def measure(s, y, z, isopen=False):
    t = s.ft if isopen else s.t
    fn = unitNormal(t, z)
    n = s.project(apply(t, z))[1]
    ns = s.project(z)[1]
    m = unit(apply(t, ns))
    dt = dot(fn, n)
    dg = dot(fn, m)
    x = np.where((dt < 0) | (dg < 0))[0]
    print("centre", np.sum(dt < 0), round(dt.min(), 2), "vert", np.sum(dg < 0), round(dg.min(), 2))
    for i in x[:8]:
        print(
            names[s.panel[i]],
            s.uv[s.ft[i]].mean(0).round().astype(int).tolist(),
            "at",
            z[t[i]].mean(0).round().astype(int).tolist(),
            dt[i].round(2),
            dg[i].round(2),
        )


def vx(q, w):
    return q[..., 0] * w[..., 1] - q[..., 1] * w[..., 0]


def rims(s, p):
    pairs = s.net["pairs"]
    ids = s.net["ids"]
    seg = np.stack([pairs[:-1], pairs[1:]], 2)[ids[:-1] == ids[1:]].reshape(-1, 2)
    origin = np.zeros(len(p), int)
    origin[s.ft] = s.panel[:, None]
    score = 0
    locs = []
    for k, key in enumerate(names):
        E = seg[origin[seg[:, 0]] == k]
        e = p[E]
        a, b = e[:, 0], e[:, 1]
        d = b - a
        u = d[:, None, :]
        orient0 = vx(u, a[:, None] - a)
        orient1 = vx(u, a[:, None] - b)
        t = orient0 * orient1 < -1e-9
        i, j = np.triu(t & t.T, 1).nonzero()
        if len(i):
            score += len(i)
            locs.extend([(key, np.round(s.uv[E[e]], 1).tolist()) for e in i])
    return score, locs


def dif(s, xy, px=1.50652):
    pairs = s.net["pairs"]
    w = norm(xy - s.uv * px)
    print(
        "shift",
        np.round(np.percentile(w[pairs], [50, 95, 99, 100]), 2),
        "worst",
        s.uv[w.argmax()].round().astype(int),
        "rims",
        rims(s, xy),
    )

    def line(x):
        L = norm(np.diff(x[pairs], axis=0))
        return L[np.diff(s.net["ids"]) == 0, :]

    b = line(xy)
    r = b.max(1) / b.min(1)
    print(
        "feeds",
        np.round(np.percentile(r, [50, 95, 99, 100]), 3),
        "orig",
        np.round(np.percentile(line(s.uv).max(1) / line(s.uv).min(1), [50, 95, 99, 100]), 3),
    )


def even(g, xx, s, tol=1.095):
    lines = s.net["pairs"]
    ids = s.net["ids"]
    keep = ids[:-1] == ids[1:]
    first = lines[:-1][keep]
    last = lines[1:][keep]
    d = xx[last] - xx[first]
    lengths = norm(d)
    scale = lengths[:, ::-1] - lengths * tol
    sel = scale > 1.0e-7
    if not sel.any():
        return
    fix = d[sel] * (0.35 * scale[sel] / lengths[sel])[:, None]
    np.add.at(g, first[sel], -fix)
    np.add.at(g, last[sel], fix)
    sel = sel[:, ::-1]
    fix = d[sel] * (0.22 * scale[:, ::-1][sel] / lengths[sel])[:, None]
    np.add.at(g, first[sel], fix)
    np.add.at(g, last[sel], -fix)


def cert(s, y, xy, px, settings, prefix="", allout=True, steps=832, line=450.0, k=0.0):
    z = case(s, y, px, Xy=xy)
    dif(s, xy, px)
    opt = dict(px=px, line=line, J=0.28, fold=750.0, coef=0.46, cpr=0.035, steps=steps)
    states = []
    for kx, ky, kt in settings:
        print("case", kx, ky, kt, flush=True)
        kw = dict(**opt, kt=kt, kn=kt, kx=kx, ky=ky, shear=25.0 * ky / 290)
        a, v = simulate(z, y, show=False, **kw)
        if allout:
            measure(s, y, a, True)
            measure(s, y, v)
        states.extend([a, v])
        if prefix:
            np.savez(prefix + "-" + str(kx) + "-" + str(kt) + ".npz", open=a, welded=v)
    return states


s0 = Garment("surface0.npz")
y0 = np.load("surface0.npy")
px = width(s0)


def loop(s, y, px, prefix="joint", base=None, init=None, n=8, steps=768):
    if base is None:
        base = s.uv * px
    xy = base.copy() if init is None else init
    for i in range(n):
        print("round", i, flush=True)
        tag = prefix + str(i)
        np.save(tag, xy)
        cases = [(395, 290, 1.5), (271, 184, 1.5)] if i % 2 == 0 else [(395, 290, 1.0)]
        fits = cert(s, y, xy, px, cases, tag, steps=steps, line=180.0)
        xy = solve_grade(
            s,
            [y] + fits,
            base,
            [1.477] + [1.425] * len(fits),
            warm=xy,
            maxiter=45,
            bend=0.08,
            fidelity=0.0006,
            modifier=even,
        )
    return xy


def rows(s, y, xy, guide):
    q = y[s.t]
    n = np.roll(q, -1, 1)
    grp = ["chest", "underbust", "waist", "abdomen", "highHip", "hip"]
    for k, key in enumerate(grp):
        h = np.array(guide[key])[:, 1].mean() * 10
        # Keep the connected component through the trunk, excluding both arms.
        keep = (q[:, :, 1] < h) != (n[:, :, 1] < h)
        keep[s.panel < 8] = False
        f, j = np.where(keep)
        u = (h - q[f, j, 1]) / (n[f, j, 1] - q[f, j, 1])
        a = s.ft[f, j]
        b = s.ft[f, (j + 1) % 3]
        P = sp.coo_matrix(
            (np.c_[1 - u, u].ravel(), (np.arange(len(a)).repeat(2), np.c_[a, b].ravel())),
            (len(a), len(xy)),
        ).tocsr()
        C = P[::2] - P[1::2]
        L = norm(C @ y[s.w]).sum()
        d = C @ xy
        R = (C.T @ unit(d)).ravel()
        yield key, L, norm(d).sum(), R


def lattice(s, q, h):
    origin = np.zeros(len(s.uv), int)
    origin[s.ft] = s.panel[:, None]
    # Uniform bicubic B-spline. Only nodes that touch active cells carry DOF.
    start = np.zeros((len(names), 2))
    for k in range(len(names)):
        start[k] = q[origin == k].mean(0)
    U = (q - start[origin]) / h
    k = np.floor(U).astype(int)
    u = U - k
    W = [
        (1 - u) ** 3 / 6,
        (4 - 6 * u * u + 3 * u**3) / 6,
        (1 + 3 * u + 3 * u * u - 3 * u**3) / 6,
        u**3 / 6,
    ]
    a = []
    d = []
    for j in range(4):
        for i in range(4):
            a.append(origin * 1000000 + 1000 * (k[:, 0] + i) + k[:, 1] + j)
            d.append(W[i][:, 0] * W[j][:, 1])
    A = np.stack(a, 1)
    D = np.stack(d, 1)
    ids, cols = np.unique(A.ravel(), return_inverse=True)
    p = sp.csr_matrix((D.ravel(), cols, np.arange(len(q) + 1) * 16), shape=(len(q), len(ids)))
    return p


def balance(
    s,
    y,
    xy,
    ease=0.92,
    reach=170.0,
    h=78.0,
    seams=14.0,
    core=6.0,
    nature=1.0,
    reps=4,
    prior=0.008,
    guide=guide,
    verbose=False,
):
    p = xy * [1, -1]
    B, G, A = matrix(s, y, xy)
    U, V, W = np.linalg.svd(G, full_matrices=False)
    mult = np.full(len(A), nature)
    alpha = 1 + mult[:, None] * (np.clip(V * ease, 0.72, 1.33) - 1)
    target = (U * alpha[:, None, :]) @ U.transpose(0, 2, 1)
    T = target
    J = lattice(s, p, h)
    nodes = J.shape[1]
    X = sp.kron(J, np.eye(2), format="csr")
    M = varea(s.ft, A)
    D = B @ J
    Dt = D.T @ diag(A.repeat(2))
    H = Dt @ D + J.T @ diag(M / reach**2) @ J + diag(np.full(nodes, prior))
    K = sp.kron(H, np.eye(2), format="csc")
    ab = s.net["pairs"]
    yes = s.net["ids"][1:] == s.net["ids"][:-1]
    I = ab[:-1][yes]
    L = ab[1:][yes]
    init = norm(p[L] - p[I])
    delta = (init[:, 0] - init[:, 1]) * 0.8
    ratio = init.mean(1)
    Q = p
    for k in range(reps):
        vec = Q[L] - Q[I]
        ll = norm(vec)
        u = vec / ll[:, :, None]
        u[:, 1] *= -1
        R = sp.coo_matrix(
            (
                np.concatenate([u, -u], 1).ravel(),
                (np.arange(len(L)).repeat(8), (np.c_[L, I][:, :, None] * 2 + np.arange(2)).ravel()),
            ),
            (len(L), p.size),
        ).tocsr()
        # length target preserves measured feed while it remains small
        D0 = delta - R @ p.ravel()
        R = R @ X
        WT = seams / ratio
        R2 = R.T @ diag(WT)
        zz = K + R2 @ R
        rhs = (Dt @ (T - np.eye(2)).reshape(-1, 2)).ravel() + R2 @ D0
        cur = list(rows(s, y, Q, guide))
        R3 = sp.csr_matrix(np.stack([r[3] for r in cur]))
        goal = np.array([r[1] * ease for r in cur]) - R3 @ p.ravel()
        R3 = R3 @ X
        zz += core * R3.T @ R3
        rhs += core * R3.T @ goal
        sol = sla.spsolve(zz, rhs)
        change = J @ sol.reshape(-1, 2)
        Q = p + change
        H0 = (B @ Q).reshape(-1, 2, 2)
        r = target @ H0
        a = r[:, 0, 0] + r[:, 1, 1]
        b = r[:, 0, 1] - r[:, 1, 0]
        e = np.hypot(a, b)
        r = np.stack((a / e, b / e, -b / e, a / e), 1).reshape(-1, 2, 2)
        T = target @ r
        if verbose:
            print(
                "lattice",
                nodes,
                "det",
                np.linalg.det(H0).min().round(3),
                "dx",
                norm(change).max().round(1),
                "gate",
                np.round([v[2] / v[1] for v in cur], 3),
            )
    return Q * [1, -1]


def choice(cfg):
    xy = np.load("joint6.npy")
    k = balance(s0, y0, xy, **cfg)
    return k


def seed(ease, cfg):
    xy = choice(dict(h=65.0, seams=155.0, reach=130.0, nature=0.77, ease=ease, core=3.0, **cfg))
    target = solve_grade(
        s0, [y0], xy, [1.445], maxiter=100, bend=0.06, fidelity=0.0004, modifier=even
    )
    for k in (xy, target):
        case(s0, y0, px, Xy=k)
        dif(s0, k)
        print([(r[0], float(round(r[1] / r[2], 3))) for r in rows(s0, y0, k, guide)])
    return target


def proxy(s, z, kx=395, ky=290, original=y0, diag=False):
    n = s.project(original)[1] if not isinstance(original, tuple) else original[0]
    t = s.t
    G = basis(s.r, t)
    q = G @ z
    u = q[::2]
    v = q[1::2]

    def fibre(a, k):
        d = norm(a)
        return a * (k * np.maximum(0, 1 - 1 / np.maximum(d, 1e-6)))[:, None]

    w = np.sqrt(0.5)
    pos = fibre((u + v) * w, ky * 0.08) * w
    neg = fibre((u - v) * w, ky * 0.08) * w
    shear = 25.0 * ky / 290 * dot(u, v)[:, None]
    P = fibre(u, kx) + pos + neg + shear * v
    Q = fibre(v, ky) + pos - neg + shear * u
    g = G.T @ (np.stack([P, Q], 1) * s.area[:, None, None]).reshape(-1, 3)
    a = varea(t, norm(areaVec(t, z)) * 0.5)
    p = dot(g, n) / a
    if diag:
        return p, a
    return np.maximum(p, 0), a


def qtile(p, a, q=0.95):
    i = np.argsort(p)
    return p[i[np.searchsorted(np.cumsum(a[i]), q * a.sum())]]


def pstats(s, z, p, a, detail=False):
    print(
        "LOAD",
        np.round(
            [
                qtile(p, a),
                qtile(p, a, 0.99),
                p.max(),
                100 * np.average(p > 1.5, weights=a),
                100 * np.average(p < 0.02, weights=a),
            ],
            3,
        ),
    )
    if detail:
        f = s.mesh.project(z)[0]
        r = sect[f]
        for j in sorted(set(r)):
            use = r == j
            print(
                int(j),
                np.round(
                    [
                        qtile(p[use], a[use]),
                        p[use].max(),
                        100 * np.average(p[use] > 1.5, weights=a[use]),
                        100 * np.average(p[use] < 0.02, weights=a[use]),
                    ],
                    2,
                ),
            )


def guard(s, xy):
    # Linearized side constraints against other material arcs of the same piece.
    # Do not let facing slit lips move through each other during grading.
    ab = s.net["pairs"]
    ids = s.net["ids"]
    seg = np.stack([ab[:-1], ab[1:]], 2)[ids[:-1] == ids[1:]].reshape(-1, 2)
    origin = np.zeros(len(s.w), int)
    origin[s.ft] = s.panel[:, None]
    pt = xy * [1, -1]
    T = cKDTree(pt[seg].mean(1))
    U = np.unique(seg)
    candidates = []
    for i, js in zip(U, T.query_ball_point(pt[U], 14.0)):
        for j in js:
            a, b = seg[j]
            if a != i and b != i and origin[a] == origin[i]:
                candidates.append([i, a, b])
    i, a, b = np.array(candidates).T
    edge = pt[b] - pt[a]
    w = np.clip(dot(pt[i] - pt[a], edge) / dot(edge, edge), 0, 1)
    d = pt[i] - pt[a] - w[:, None] * edge
    L = norm(d)
    sel = L < 7.0
    assert np.all(L > 1.0e-5)
    i = i[sel]
    a = a[sel]
    b = b[sel]
    w = w[sel]
    n = unit(d[sel])
    gap = np.minimum(1.0, L[sel] * 0.7)

    def modifier(g, X, s):
        even(g, X, s, 1.075)
        D = dot(X[i] - X[a] - (X[b] - X[a]) * w[:, None], n)
        use = D < gap
        if not use.any():
            return
        r = n[use] * (gap[use] - D[use])[:, None] * 0.26
        np.add.at(g, i[use], r)
        np.add.at(g, a[use], -(1.0 - w[use, None]) * r)
        np.add.at(g, b[use], -w[use, None] * r)

    return modifier


def equalize(s, y, xy, tag, lim=1.12, r=18.0, nit=24, cycles=3):
    orig = xy.copy()
    data = list(rows(s, y, xy, guide))
    cons = np.stack([v[3].reshape(-1, 2) * [1, -1] for v in data])
    ct = (cons, np.array([v[2] for v in data]))
    fix = guard(s, xy)
    g = graded(s, xy, px)
    v = safe(
        g,
        y,
        False,
        z=None,
        steps=800,
        show=False,
        px=px,
        kt=1.5,
        kn=1.5,
        kx=395,
        ky=290,
        line=180.0,
        J=0.28,
        fold=750.0,
        coef=0.46,
        cpr=0.035,
        shear=25.0,
    )[0]

    def summary(z, q, k):
        np.savez(tag + str(k), xy=xy, v=z)
        g = case(s, y, px, Xy=xy)
        dif(s, xy)
        p, a = proxy(g, z)
        pstats(g, z, p, a, True)
        hi, l = strain(g, z)
        print(
            "summary",
            k,
            "h",
            hi.max().round(4),
            "slack",
            round(100 * np.average(hi < 0.99, weights=g.area), 3),
            "ease",
            np.round([u[1] / u[2] for u in rows(s, z, xy, guide)], 3),
            flush=True,
        )
        return hi, p

    for k in range(cycles + 4):
        h, p = summary(v, xy, k)
        high = p[s.t]
        intensity = 0.35 * high.max(1) + 0.65 * high.mean(1)
        amt = np.maximum(0, 1 - lim / np.maximum(intensity, 0.001))
        target = np.minimum(
            1.41, np.maximum(1.025, h - np.minimum(0.12, 0.52 * amt * np.maximum(h - 1, 0)))
        )
        post = k >= cycles
        if post:
            target[:] = 1.42
        limits = np.stack([np.full(len(s.t), 1.472), target])
        xy = solve_grade(
            s,
            [y, v],
            orig,
            limits,
            warm=xy,
            maxiter=48 if post else nit,
            reach=r,
            step=0.44,
            bend=0.08,
            fidelity=0.00025,
            modifier=fix,
            constraints=ct,
        )
        g = graded(s, xy, px)
        v = safe(
            g,
            y,
            False,
            z=None,
            steps=800,
            show=False,
            px=px,
            kt=1.5,
            kn=1.5,
            kx=395,
            ky=290,
            line=180.0,
            J=0.28,
            fold=750.0,
            coef=0.46,
            cpr=0.035,
            shear=25.0,
        )[0]
        measure(g, y, v)
    summary(v, xy, cycles + 4)


def calibrate():
    # Local over-extension relief, then balanced trunk circumference
    # and finally iterative pressure relief with slit separation.
    np.save("joint6.npy", loop(s0, y0, px, n=6))
    start = seed(0.92, {})
    np.save("core3.npy", loop(s0, y0, px, prefix="core", base=start, n=3))
    equalize(s0, y0, np.load("core3.npy"), "pressure", 0.86, 27.0, cycles=8)


if __name__ == "__main__":
    calibrate()

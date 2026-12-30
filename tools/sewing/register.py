"""Register the paired paper triangles to a closed GNM surface."""

import json
import time

import numpy as np
from fem import (
    F,
    Garment,
    Mesh,
    N,
    X,
    apply,
    areaVec,
    bind,
    c,
    d,
    diag,
    directional,
    dot,
    energy,
    i as cint,
    idx,
    initialize,
    island,
    minim,
    names,
    nodeNormal,
    norm,
    p,
    sheet,
    sla,
    sp,
    unit,
    unitNormal,
    varea,
)
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree


def seed(net, idx, island, F, sheet, X, N):
    uv = net["paper"]
    W = net["weld"]
    origin = np.empty(len(W), int)
    origin[net["faces"]] = net["panel"][:, None]
    V = W.max() + 1
    # closest triangle in the **same** paper panel, not a different body chart
    prev = np.zeros((len(uv), 3))
    normals = prev.copy()
    for k, piece in enumerate(names):
        ff = idx[island == k]
        tt = F[island == k]
        ps = np.where(origin == k)[0]
        bb = sheet[ff]
        edge = bb[:, 1:] - bb[:, :1]
        inv = np.linalg.inv(edge)
        pts = bb.mean(1)
        tree = cKDTree(pts)
        for start in range(0, len(ps), 2000):
            sel = ps[start : start + 2000]
            r = uv[sel]
            pairs = tree.query(r, min(36, len(ff)))[1]
            x = np.einsum("nkj,nkjl->nkl", r[:, None] - bb[pairs, 0], inv[pairs])
            w = np.concatenate([1 - x.sum(2, keepdims=True), x], 2)
            w = np.maximum(w, 0)
            w /= w.sum(axis=2, keepdims=True)
            proj = np.einsum("nkj,nkjl->nkl", w, bb[pairs])
            i = np.arange(len(sel))
            j = norm(proj - r[:, None, :]).argmin(1)
            sites = tt[pairs[i, j]]
            prev[sel] = np.einsum("ij,ijk->ik", w[i, j], X[sites])
            normals[sel] = np.einsum("ij,ijk->ik", w[i, j], N[sites])
    return combine(prev, W, V)


def combine(p, W, V):
    out = np.zeros((V, 3))
    np.add.at(out, W, p)
    return out / np.bincount(W)[:, None]


def diag3mesh(s):
    P = s.mesh.x
    T = s.mesh.t
    A = norm(areaVec(T, P)) / 2
    return varea(T, A)


def targets(s, y, X0, weight):
    # Original extremal knots of deployed hand and toe seams.
    t = s.net
    extra = np.zeros(s.n)
    goal = X0.copy()
    # Match the distal ends as initial conditions, not position locks.
    for i, key in enumerate(t["titles"]):
        if (
            key.startswith("finger")
            and int(key[6]) in [0, 2, 4, 6]
            or key.startswith("thumb-")
            or key.startswith("footOuter")
        ):
            j = s.w[t["pairs"][t["ids"] == i][-1, 0]]
            extra[j] = weight
            if key.startswith("footOuter"):
                v = s.mesh.x
                a = v[((v[:, 0] > 0) == key.endswith("-R")) & (v[:, 1] < 80)]
                goal[j] = a[a[:, 2].argmax()]
    return goal, extra


def grow(
    s,
    y,
    x0,
    steps=15,
    inner=20,
    offset=1.0,
    layer=0.15,
    sdf=0.03,
    gravity=1.0e-4,
    reach=0.03,
    ori=12.0,
    minarea=0.35,
    angle=0.2,
    cap=0.0,
    ceiling=1.45,
    close=0.05,
    attract=0.03,
    anchors=0.0,
    contact=None,
    verbose=False,
):
    t = s.t
    N = s.n
    A = s.A
    X = s.mesh.x
    nx = s.normal
    w = diag3mesh(s)
    # The mean normal is area-weighted. A tip is attracted to the appropriate
    # nearby surface even where an adjacent fingertip is Euclidean-nearest.
    target, coef = targets(s, y, x0, anchors)
    b = gravity + coef
    scale = 1.0 + 0.020 * ori + 0.20 * angle + 0.09 * cap
    solver = sla.factorized(
        scale * s.K + diag(A * (b + 0.12 * sdf + 0.08 * (attract + reach) + 1e-5))
    )
    for k in range(steps):
        pos, normals, d = s.project(y, offset)
        nf = unit(apply(t, normals))
        own = unitNormal(t, y)
        if contact:
            pos, normals, nf, ww, ix, ip, iw = contact(s, y, offset)
        else:
            ww = np.ones(N)
            shell = Mesh(y, t)
            ix, ip, iw = shell.project(X)
        # Body vertices which are not covered by their incident cloth triangle
        # contribute a force in the outward direction of the underlying surface.
        ind = t[ix]
        rr = np.repeat(np.arange(len(ind)), 3)
        MM = sp.csr_matrix((iw.ravel(), (rr, ind.ravel())), shape=(len(ix), N))
        mt = MM.T.tocsr()
        kg = np.minimum(1.0, np.maximum(0.0, (dot(nx, own[ix]) + 0.15) * 2))
        weigh = w * kg

        def fn(x):
            val, g, _ = energy(
                t, x, s.r, nf, orient=ori, floor=minarea, angle=angle, cap=cap, ceiling=ceiling
            )
            reg = x - target
            gap = dot(x - pos, normals)
            c = sdf * ww
            # Small tangential damping protects against nearest-point switching.
            g += (
                (b * A)[:, None] * reg
                + (A * c * gap)[:, None] * normals
                + (ww * A * close * sdf)[:, None] * (x - pos)
            )
            val += 0.5 * np.sum(
                A * (c * gap**2 + b * dot(reg, reg) + ww * close * sdf * dot(x - pos, x - pos))
            )
            r = MM @ x - X - offset * nx
            reverse = dot(r, nx)
            delta = np.minimum(0, reverse + layer)
            val += 0.5 * np.sum(weigh * (reach * delta**2 + attract * dot(r, r)))
            g += mt @ (weigh[:, None] * (r * attract + (reach * delta)[:, None] * nx))
            return val, g

        out, val = minim(fn, y, solver, inner)
        if verbose:
            print(
                k,
                "E",
                round(val, 1),
                norm(out - y).max().round(3),
                "match",
                round(kg.mean(), 4),
                flush=True,
            )
        y = out
    return y


class Oriented:
    def __init__(self, s, base=None, dn=10):
        self.old = base
        self.width = dn
        self.plan = []
        ids = s.t
        ix = np.c_[ids[:, [0, 1, 2]].ravel(), ids[:, [1, 2, 0]].ravel()]
        adj = sp.csr_matrix((np.ones(len(ix)), ix.T), shape=(s.n, s.n))
        self.smooth = sp.eye(s.n) * 0.35 + 0.65 * diag(1.0 / np.array(adj.sum(1)).ravel()) @ adj

    def __call__(self, s, y, offset):
        x = s.mesh.x
        v0 = nodeNormal(s.t, y)
        vn = unit(self.smooth @ v0)
        if self.old is None:
            self.old = vn
        n = unit(0.57 * vn + 0.43 * self.old)
        j, p, w = directional(s.mesh, y, n, s.fn, self.width)
        nv = unit(np.sum(s.normal[s.mesh.t[j]] * w[:, :, None], axis=1))
        nh = unit(0.86 * nv + 0.14 * s.fn[j])
        nf = unit(apply(s.t, nh + vn * 0.2))
        self.old = unit(0.4 * self.old + 0.6 * nh)
        sf = unitNormal(s.t, y)
        obj = Mesh(y, s.t)
        ix, ip, iw = directional(obj, x, s.normal, sf, self.width)
        conf = np.clip((dot(vn, nv) + 0.55) * 1.3, 0.2, 1.0)
        return p + offset * nh, nh, nf, conf, ix, ip, iw


def marks(s):
    tips = json.load(open("fingertips.json"))
    ids = {k: i for i, k in enumerate(s.net["titles"])}
    ref = []
    cloth = []
    for a in tips:
        i = a["finger"]
        tag = ("thumb" if i == 0 else "finger" + str(2 * (4 - i))) + "-" + a["side"]
        v = s.w[s.net["pairs"][s.net["ids"] == ids[tag]][-1, 0]]
        ref.append(a["vertex"])
        cloth.append(v)
    return np.asarray(ref), np.asarray(cloth)


def distances(x, t, tip, paper=None):
    edges = np.stack([t, np.roll(t, -1, 1)], 2).reshape(-1, 2)
    tri = x[t] if paper is None else paper
    dist = norm(tri - np.roll(tri, -1, axis=1)).ravel()
    M = sp.csr_matrix((dist, edges.T), shape=(t.max() + 1, t.max() + 1))
    return dijkstra(0.5 * (M + M.T), indices=tip)


def label(D):
    dist = np.sort(D, axis=0)
    return D.argmin(0), dist[1] - dist[0]


class Guided:
    def __init__(self, s, y):
        i, j = marks(s)
        ta, tb = s.mesh.t, s.t
        a = distances(s.mesh.x, ta, i)
        b = distances(y, tb, j, s.uv[s.ft] * s.px)
        self.pieces = []
        for i in range(a.shape[0]):

            def sel(t, d):
                close = np.min(np.delete(d, i, axis=0), axis=0)
                score = close - d[i]
                primary = (score > 8) & (d[i] < 90)
                allowed = (score[t].max(1) > -18) & (d[i][t].min(1) < 138)
                return np.where(primary)[0], np.where(allowed)[0]

            xx, af = sel(ta, a)
            yy, bf = sel(tb, b)
            mm = Mesh(s.mesh.x, ta[af])
            self.pieces.append((xx, af, yy, bf, mm))
        self.r = Oriented(s)

    def __call__(self, s, y, offset):
        x = s.mesh.x
        vn = unit(self.r.smooth @ nodeNormal(s.t, y))
        ans = self.r(s, y, offset)
        p, n, nf, ww, ix, ip, iw = ans
        own = unitNormal(s.t, y)
        for xx, af, yy, bf, mm in self.pieces:
            j, pos, w = directional(mm, y[yy], vn[yy], s.fn[af], 4)
            nv = unit(np.sum(s.normal[s.mesh.t[af[j]]] * w[:, :, None], axis=1))
            n[yy] = nv
            p[yy] = pos + nv * offset
            ww[yy] = 1.0
            shell = Mesh(y, s.t[bf])
            j, pos, w = directional(shell, x[xx], s.normal[xx], own[bf], 4)
            ix[xx] = bf[j]
            ip[xx] = pos
            iw[xx] = w
        nf = unit(apply(s.t, n + 0.2 * vn))
        return p, n, nf, ww, ix, ip, iw


def unfurl(s, y, rr=2, nsteps=6):
    shell = Mesh(y, s.t)
    cross = shell.intersect()
    fn = unitNormal(s.t, y)
    p, n, d = s.project(apply(s.t, y))
    nv = s.project(y)[1]
    ids = np.unique(
        np.r_[
            cross.ravel(), np.flatnonzero((dot(fn, n) < 0.05) | (dot(fn, unit(apply(s.t, nv))) < 0.0))
        ]
    )
    print("unfurl faces", len(ids), flush=True)
    t = s.t
    ids = np.unique(t[ids])
    adj = sp.csr_matrix((np.ones(t.size), (t.ravel(), np.roll(t, -1, 1).ravel())), shape=(s.n, s.n))
    avg = diag(1.0 / np.array(adj.sum(1)).ravel()) @ adj
    active = np.zeros(s.n)
    active[ids] = 1.0
    for n in range(rr):
        active = ((adj @ active) + active > 0) * 1.0
    box = np.nonzero(active)[0]
    res = y.copy()
    L = avg[box]
    for _ in range(nsteps):
        res[box] = L @ res
    return res


tangentGrad = bind("tangentGrad", None, cint, p, p, p, p, d, d, d, d, d)
projectGrad = bind("projectGrad", None, cint, p, p, p, d, d, d, d, d)


def basis(r, t):
    G = r[:, :4].reshape(-1, 2, 2)
    G = np.concatenate((-G.sum(1, keepdims=True), G), 1)
    return sp.csr_matrix(
        (
            G.transpose(0, 2, 1).ravel(),
            np.repeat(t, 2, axis=0).ravel(),
            np.arange(2 * len(t) + 1) * 3,
        ),
        shape=(len(t) * 2, t.max() + 1),
    )


def skew_project(s, y, guide, gap, rev=True, centers=False, lower=None):
    pos, n, nf, ww, ix, ip, iw = guide(s, y, gap)
    # Linearize closest-feature inequality on both surfaces. Each row acts on
    # 1, 2 or 3 garment nodes, keeping the full triangle contact geometry.
    rows = [sp.eye(s.n, format="csr")]
    directions = [n]
    zs = [pos]
    weights = [s.A]
    t = s.t
    if rev:
        ind = t[ix]
        rows.append(
            sp.csr_matrix(
                (iw.ravel(), ind.ravel(), 3 * np.arange(len(ind) + 1)), shape=(len(ix), s.n)
            )
        )
        # Use the local garment plane where available.
        ref = unitNormal(t, y)[ix]
        nn = s.normal.copy()
        good = dot(ref, nn) > 0.5
        nn[good] = unit(ref[good] * 0.76 + nn[good] * 0.24)
        directions.append(nn)
        zs.append(s.mesh.x + gap * nn)
        weights.append(diag3mesh(s))
    if centers:
        pos, nc, d = s.project(apply(t, y), gap)
        good = dot(nc, nf) > 0.3
        J = np.where(good)[0]
        rows.append(
            sp.csr_matrix(
                (np.full(len(J) * 3, 1 / 3), t[J].ravel(), 3 * np.arange(len(J) + 1)),
                shape=(len(J), s.n),
            )
        )
        directions.append(nc[J])
        zs.append(pos[J])
        weights.append(s.area[J])
    if lower is not None:
        r, ref, ns, m = lower
        rows.append(r)
        zs.append(ref)
        directions.append(ns)
        weights.append(m)
    return sp.vstack(rows, format="csr"), np.vstack(zs), np.vstack(directions), np.hstack(weights), nf


def factorized(B):
    return sla.factorized(B.tocsc())


def strain(s, y):
    j = basis(s.r, s.t) @ y
    u, v = j[::2], j[1::2]
    d = dot(u, u)
    e = dot(v, v)
    disc = np.hypot(d - e, 2 * dot(u, v))
    return np.sqrt(np.maximum(0, np.array([d + e + disc, d + e - disc]) * 0.5))


def fit(
    s,
    y,
    guide,
    nblock=5,
    niter=45,
    gap=0.45,
    hi=1.95,
    lo=0.25,
    orient=0.2,
    anchor=0.0015,
    penalty=0.035,
    compliance=5.0,
    compression=0.15,
    centers=False,
    ac=0.02,
    extra=None,
    verbose=False,
    goal=None,
    omg=1.45,
):
    # ADMM split over material gradients and contact samples.
    if goal is None:
        goal = y.copy()
    A = s.A
    t = s.t
    basis0 = basis(s.r, t)
    weight = np.repeat(s.area, 2)
    R = (diag(weight) @ basis0).T.tocsr()
    K = R @ basis0
    eps = 1 / (1 + compliance)
    comp = compression / (compression + compliance)
    dualGrad = np.zeros((len(t) * 2, 3))
    exp = ac / (ac + penalty * compliance)
    for j in range(nblock):
        tic = time.time()
        M, p, n, m, nf = skew_project(
            s, y, guide, gap, centers=centers, lower=extra(s, y) if extra else None
        )
        mm = m * penalty
        B = (M.T @ diag(mm)).tocsr()
        wt = A * anchor / compliance
        T = K + B @ M + diag(wt)
        solve = factorized(T)
        goalpart = goal * wt[:, None]
        dualContact = np.zeros_like(p)
        q = basis0 @ y
        r = M @ y
        start = y.copy()
        z = q.copy()
        frame = q.copy()
        near = s.project(apply(t, y))[1]
        use = dot(near, nf) > 0
        nf[use] = unit(near[use] * 0.65 + nf[use] * 0.35)
        for it in range(niter):
            qp = q + dualGrad
            tangentGrad(
                len(t),
                c(qp),
                c(frame),
                c(nf),
                c(z),
                lo,
                hi,
                eps,
                comp,
                orient / (orient + compliance),
            )
            rp = r + dualContact
            d = dot(rp - p, n)
            u = rp - (np.minimum(exp * d, d))[:, None] * n
            y = solve(R @ (z - dualGrad) + B @ (u - dualContact) + goalpart)
            qnew = basis0 @ y
            rnew = M @ y
            dualGrad += omg * (qnew - z)
            dualContact += omg * (rnew - u)
            q = qnew
            r = rnew
        if verbose:
            print(
                "step",
                j,
                "t",
                round(time.time() - tic, 2),
                "grad",
                norm(q - z).max().round(3),
                "dist",
                dot(r - p, n).min().round(3),
                "dx",
                norm(y - start).max().round(3),
                "peak",
                strain(s, y)[0].max().round(3),
                flush=True,
            )
    return np.ascontiguousarray(y)


class NearEdges:
    def __init__(self, s, dist=0.43):
        es = np.stack([s.t, np.roll(s.t, -1, axis=1)], 2).reshape(-1, 2)
        edges = es[es[:, 0] < es[:, 1]]
        self.edges = edges
        self.dist = dist
        assert 2 * len(edges) == 3 * len(s.t)

    def __call__(self, s, y):
        p = self.edges
        v, n, d = s.project(y)
        # Add edge samples to catch interpenetration away from the nodes.
        a, b = p.T
        q = (y[a] + y[b]) * 0.5
        n2 = unit(n[a] + n[b])
        refs = s.mesh
        face, m, w = directional(refs, q, n2, s.fn, 3.0)
        ng = unit(np.sum(s.normal[refs.t[face]] * w[:, :, None], axis=1))
        D = dot(q - m, ng)
        active = (D < 1.15) & (dot(ng, n2) > 0.3)
        qid = p[active]
        raw = sp.csr_matrix(
            (np.full(2 * len(qid), 0.5), qid.ravel(), np.arange(len(qid) + 1) * 2),
            shape=(len(qid), s.n),
        )
        return raw, m[active] + ng[active] * self.dist, ng[active], s.A[qid].mean(1) * 0.5


def refine(s, y, chosen):
    net = s.net
    t = s.t
    # Mark the longest material edge of each selected face. Twin cuts use
    # the same topological address, so a fractional station on one side
    # always gets a partner on the other side.
    a = t[chosen]
    pts = s.uv[s.ft[chosen]]
    d = norm(pts - np.roll(pts, -1, axis=1))
    linen = norm(y[a] - y[np.roll(a, -1, axis=1)])
    I = (linen + 0.68 * d).argmax(1)
    ids = np.arange(len(a))
    edge = np.unique(np.sort(np.c_[a[ids, I], a[ids, (I + 1) % 3]]), axis=0)
    links = {tuple(pair): s.n + i for i, pair in enumerate(edge)}
    positions = np.vstack((y, y[edge].mean(1)))
    w = s.w.tolist()
    paper = s.uv.tolist()
    new = {}

    def split(u, v):
        pair = (min(s.w[u], s.w[v]), max(s.w[u], s.w[v]))
        if pair not in links:
            return -1
        old = (min(u, v), max(u, v))
        if old not in new:
            new[old] = len(w)
            w.append(links[pair])
            paper.append((s.uv[u] + s.uv[v]) * 0.5)
        return new[old]

    out = []
    lab = []
    for tri, label in zip(s.ft, s.panel):
        a, b, c = tri
        ab, bc, ca = split(a, b), split(b, c), split(c, a)
        cuts = [ab, bc, ca]
        n = sum(k != -1 for k in cuts)
        if n == 0:
            parts = [[a, b, c]]
        elif n == 3:
            parts = [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]
        elif n == 1:
            i = next(i for i, p in enumerate(cuts) if p != -1)
            x, d, f = np.roll(tri, -i)
            parts = [[x, cuts[i], f], [cuts[i], d, f]]
        elif n == 2:
            i = cuts.index(-1)
            x, d, f = np.roll(tri, -i)
            n1, n2 = cuts[(i + 1) % 3], cuts[(i + 2) % 3]
            # Conform the adjacent face using the shorter of the two diagonals.
            parts = [[f, n2, n1]]
            if norm(paper[n1] - s.uv[x]) < norm(paper[n2] - s.uv[d]):
                parts.extend([[x, d, n1], [x, n1, n2]])
            else:
                parts.extend([[x, d, n2], [d, n1, n2]])
        out.extend(parts)
        lab.extend([label] * len(parts))
    pairs = []
    pid = []
    for k in range(len(net["titles"])):
        ab = net["pairs"][net["ids"] == k]
        for a, b in zip(ab, ab[1:]):
            pairs.append(a)
            pid.append(k)
            u, v = map(split, a, b)
            if u >= 0:
                assert v >= 0
                pairs.append([u, v])
                pid.append(k)
        pairs.append(ab[-1])
        pid.append(k)
    out = np.array(out)
    w = np.array(w)
    vertices = w[out]
    assert len(positions) * 2 == len(out) + 4
    return dict(
        paper=np.asarray(paper),
        faces=out,
        weld=w,
        tri=vertices,
        panel=lab,
        pairs=pairs,
        ids=pid,
        titles=net["titles"],
    ), positions


def problem(s, y):
    obj = Mesh(y, s.t)
    incident = obj.intersect(s.mesh)
    self = obj.intersect()
    a = apply(s.t, y)
    p, n, d = s.project(a)
    pn = s.project(y)[1]
    nf = unitNormal(s.t, y)
    flip = np.flatnonzero((dot(nf, n) < 0.45) | (dot(nf, unit(apply(s.t, pn))) < 0.3))
    select = np.unique(np.r_[incident[:, 0], self.ravel(), flip, np.flatnonzero(d < 0)])
    if not len(select):
        return select
    adj = sp.csr_matrix(
        (np.ones(s.t.size), (np.arange(len(s.t)).repeat(3), s.t.ravel())), shape=(len(s.t), s.n)
    )
    near = adj @ (adj[select].sum(0).A1 > 0)
    print("refining", len(select), "faces + neighbourhood", np.sum(near > 0), flush=True)
    return np.where(near > 0)[0]


def ramp(y, s, prefix, steps=3, hi=1.53, gap=0.56, niter=65):
    for j in range(steps):
        chosen = problem(s, y)
        if len(chosen):
            net, init = refine(s, y, chosen)
            np.savez(prefix + str(j) + ".npz", **net)
            s = Garment(prefix + str(j) + ".npz")
        else:
            init = y
            np.savez(prefix + str(j) + ".npz", **s.net)
        g = Guided(s, init)
        y = fit(
            s,
            init,
            g,
            4,
            niter,
            gap=gap,
            lo=0.12,
            hi=hi,
            penalty=0.068,
            compliance=7.0,
            anchor=0.001,
            extra=NearEdges(s, gap * 0.85),
            centers=True,
            orient=0.08,
            ac=0.012,
            verbose=True,
        )
        s.summary(y, True)
        np.save(prefix + str(j), y)
    return s, y


def coarse():

    s = Garment()
    y = np.load("y3" + ".npy")
    X0 = np.load("initial.npz")["y"]
    for j, opt in enumerate(
        [
            dict(steps=10, inner=18, offset=0.65, sdf=0.045, reach=0.08, attract=0.09, anchors=0.9),
            dict(
                steps=12,
                inner=18,
                offset=0.85,
                sdf=0.05,
                reach=0.12,
                attract=0.06,
                anchors=0.16,
                cap=2,
            ),
            dict(
                steps=15,
                inner=18,
                offset=0.90,
                sdf=0.075,
                reach=0.20,
                attract=0.03,
                anchors=0.04,
                cap=6,
                ori=30,
            ),
        ]
    ):
        tm = time.time()
        y = grow(s, y, X0, **opt)
        print("stage", j, time.time() - tm, flush=True)
        np.save("b" + str(j), y)
        s.summary(y, True)


def orient():

    s = Garment()
    y = np.load("b2" + ".npy")
    X0 = np.load("initial.npz")["y"]
    tracker = Oriented(s)
    for j, opt in enumerate(
        [
            dict(
                steps=15,
                inner=20,
                offset=0.50,
                sdf=0.07,
                reach=0.18,
                attract=0.085,
                anchors=0.15,
                angle=0.33,
                ori=15,
                cap=2,
            ),
            dict(
                steps=15,
                inner=20,
                offset=0.65,
                sdf=0.14,
                reach=0.3,
                attract=0.04,
                anchors=0.05,
                cap=6,
                ori=24,
            ),
            dict(
                steps=20,
                inner=20,
                offset=0.8,
                sdf=0.14,
                reach=0.75,
                attract=0.026,
                anchors=0.01,
                cap=10,
                ori=48,
            ),
        ]
    ):
        tm = time.time()
        y = grow(s, y, X0, contact=tracker, **opt)
        print("stage", j, time.time() - tm, flush=True)
        np.save("c" + str(j), y)
        s.summary(y, j == 2)


def resolve():

    s = Garment()
    y = np.load("c2" + ".npy")
    X0 = np.load("initial.npz")["y"]
    g = Guided(s, y)
    for j, opt in enumerate(
        [
            dict(
                steps=8,
                inner=12,
                offset=0.46,
                sdf=0.27,
                reach=0.4,
                attract=0.03,
                anchors=0.017,
                angle=0.2,
                ori=10,
                cap=4,
            ),
            dict(
                steps=10,
                inner=14,
                offset=0.56,
                sdf=0.31,
                reach=0.9,
                attract=0.02,
                anchors=0.02,
                cap=12,
                ori=28,
            ),
            dict(
                steps=12,
                inner=18,
                offset=0.65,
                sdf=0.20,
                reach=1.0,
                attract=0.02,
                anchors=0.01,
                cap=20,
                ori=40,
            ),
        ]
    ):
        tm = time.time()
        if j < 2:
            y = unfurl(s, y, 1 + j, 6)
        y = grow(s, y, X0, contact=g, **opt)
        print("stage", j, time.time() - tm, flush=True)
        np.save("d" + str(j), y)
        s.summary(y, j == 2)


def polish():

    s = Garment()
    y = np.load("d2" + ".npy")
    g = Guided(s, y)
    for j, pars in enumerate(
        [
            dict(nblock=4, niter=50, hi=1.82, gap=0.52, ac=0.017, penalty=0.06),
            dict(nblock=5, niter=65, hi=1.64, gap=0.55, ac=0.016, penalty=0.07),
            dict(nblock=5, niter=95, hi=1.55, gap=0.56, ac=0.015, penalty=0.05),
        ]
    ):
        y = fit(
            s,
            y,
            g,
            **pars,
            lo=0.13,
            extra=NearEdges(s, 0.47),
            centers=True,
            orient=0.12,
            verbose=True,
        )
        np.save("f" + str(j), y)
        s.summary(y, j == 2)


def register():
    s = Garment()
    np.savez("initial.npz", y=seed(s.net, idx, island, F, sheet, X, N))
    initialize()
    coarse()
    orient()
    resolve()
    polish()
    # Remesh regions that cannot follow the mandrel at the base resolution.
    start = np.load("f2.npy")
    y = fit(
        s,
        start,
        Guided(s, start),
        5,
        150,
        gap=0.58,
        lo=0.15,
        hi=1.50,
        penalty=0.052,
        compliance=10.0,
        anchor=0.00012,
        extra=NearEdges(s, 0.54),
        centers=True,
        orient=0.06,
        ac=0.007,
        verbose=True,
    )
    prev, y = ramp(y, s, "ad", 2, hi=1.515)
    s = Garment("locked.npz")
    y = seed(s.net, prev.ft, prev.panel, prev.t, prev.uv, y, nodeNormal(prev.t, y))
    guide = Guided(s, y)
    for lim, steps in [(1.70, 60), (1.52, 110)]:
        y = fit(
            s,
            y,
            guide,
            nblock=5,
            niter=steps,
            lo=0.18,
            hi=lim,
            anchor=0.001,
            orient=0.10,
            ac=0.018,
            compliance=9.0,
            centers=True,
            extra=NearEdges(s, 0.53),
            gap=0.64,
            penalty=0.076,
            verbose=True,
        )
    s, y = ramp(y, s, "surface", 1, hi=1.505, gap=0.64, niter=85)
    s.summary(y, True)


if __name__ == "__main__":
    register()

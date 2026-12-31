"""Align the sewn topology to the body on a common, oriented domain."""

from ctypes import c_double, c_void_p
from time import perf_counter

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize

from sphere import area, det3, dot, norm, unit


def accum(t, data, n):
    return np.stack([np.bincount(t, weights=d, minlength=n) for d in data.T], axis=1)


def local_scale(x, t, u):
    a = area(x, t)
    s = np.bincount(t.ravel(), weights=det3(u, t).repeat(3)) / np.bincount(
        t.ravel(), weights=a.repeat(3)
    )
    return s


def mean(q, t, c):
    return np.einsum("ij,ijk->ik", c, q[t])


def untangle(x, t, y, q, u, hits):
    # Project both directions. A raw closest point map can fold across
    # concavities. Start with soft orientation constraints and tighten them.
    at = perf_counter()
    b, v, a, w = hits
    n = len(y)
    z0 = unit(mean(u, a, w))
    # expected projected area of a target triangle
    field = np.einsum("ij,ij->i", w, local_scale(x, t, u)[a])
    goal = area(y, q) * field[q].mean(1)
    sig = np.sqrt(np.bincount(q.ravel(), weights=goal.repeat(3)) / np.bincount(q.ravel()))
    sig = np.maximum(sig, 1e-6)
    deriv = 1 / goal
    i, j, k = q.T

    # Anchoring pointwise to positions on both triangulations
    B = sp.csr_matrix((v.ravel(), (np.arange(len(b)).repeat(3), b.ravel())), shape=(len(b), n))
    BC = B.tocsc()
    scale = (B @ sig) ** 2

    def run(d, kappa, minarea, loops):
        def fun(d):
            p = z0 + d.reshape(-1, 3) * sig[:, None]
            r = norm(p)[:, None]
            z = p / r
            delta = z - z0
            e = delta / (sig * sig)[:, None]
            E = 0.5 * np.sum(e * delta)
            bb = B @ z
            length = norm(bb)[:, None]
            s = bb / length
            G = (s - u) * (0.35 / scale)[:, None]
            E += 0.5 * np.sum(G * (s - u))
            e += BC.T @ ((G - s * dot(s, G)[:, None]) / length)
            x0, x1, x2 = z[i], z[j], z[k]
            cross = np.cross(x1, x2)
            det = dot(x0, cross)
            problem = det < goal * minarea
            dval = np.minimum(0, det * deriv - minarea)[problem]
            ids = i[problem]
            js = j[problem]
            ks = k[problem]
            if len(ids):
                E += 0.5 * kappa * np.sum(dval**2)
                s = (kappa * dval * deriv[problem])[:, None]
                e += accum(ids, cross[problem] * s, n)
                e += accum(js, np.cross(z[ks], z[ids]) * s, n)
                e += accum(ks, np.cross(z[ids], z[js]) * s, n)
            e = (e - z * dot(z, e)[:, None]) * sig[:, None] / r
            return E, e.ravel()

        lo = minimize(
            fun,
            d,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": loops, "maxcor": 12, "ftol": 1e-11, "gtol": 1e-7},
        )
        z = unit(z0 + lo.x.reshape(-1, 3) * sig[:, None])
        s = det3(z, q) / goal
        print(
            "after",
            kappa,
            lo.nit,
            round(perf_counter() - at, 1),
            "bad",
            sum(s <= 0),
            "small",
            sum(s < 0.025),
            flush=True,
        )
        return lo.x, s, z

    d = np.zeros(3 * len(z0))
    for kappa, limit, loops in [
        (0.1, 0.45, 40),
        (1, 0.32, 55),
        (12, 0.24, 100),
        (150, 0.15, 120),
        (1800, 0.08, 150),
        (12000, 0.05, 100),
    ]:
        d, s, z = run(d, kappa, limit, loops)
        if min(s) > 0.04:
            break
    if not np.all(s > 0):
        raise ValueError("could not untangle the garment")
    return z


def mm3(x, t, u):
    # local map directions from world to sphere for each vertex
    i = t.ravel()
    j = np.roll(t, -1, 1).ravel()
    d = x[j] - x[i]
    f = u[j] - u[i]
    g = d / norm(d)[:, None]
    sg = f / norm(d)[:, None]

    def mat(v):
        return np.array(
            [[np.bincount(i, g[:, k] * v[:, l]) for l in range(3)] for k in range(3)]
        ).transpose(2, 0, 1)

    # sphere differential as function of tangent vector
    A = mat(g)
    b = mat(sg)
    a, R = np.linalg.eigh(A)
    p = R[:, :, 0]
    K = np.linalg.solve(A + a[:, 2, None, None] * p[:, :, None] * p[:, None, :], b)
    K -= u[:, None] * np.einsum("ijk,ik->ij", K, u)[:, :, None]
    _, s, r = np.linalg.svd(K)
    m0 = np.sqrt(0.5 * local_scale(x, t, u))
    m = np.clip(s / s[:, 0, None], 0.08, 1) * s[:, 0, None]
    m[:, 2] = np.sqrt(m[:, 0] * m[:, 1])
    m = np.clip(m, 0.12 * m0[:, None], 8 * m0[:, None])
    R = r.transpose(0, 2, 1)
    return R * m[:, None, :], r / m[:, :, None], m0


def optimize(X, T, Z, H, u, z, hits, lib):
    reg = 0.002
    mode = 0.55
    T1, X1, T2, X2 = hits
    at = perf_counter()
    N = len(X)
    pairs = np.c_[np.arange(len(X) + len(Z)), np.vstack([T1 + N, T2])]
    bary = np.vstack([X1, X2])
    t = np.vstack([T, H + N])
    V = np.vstack([X, Z])
    u0 = np.vstack([u, z])
    goal = det3(u0, t)
    b, metric, g = mm3(V, t, u0)

    metric = (
        metric * mode
        + (1 - mode) * (metric / np.maximum(1e-20, norm(metric)[:, :, None])) / g[:, None, None]
    )
    b = (
        b * mode
        + (1 - mode)
        * b
        / np.maximum(1e-20, norm(b.transpose(0, 2, 1))[:, None, :])
        * g[:, None, None]
    )

    # precondition neighborhood coupling, pure diagonal
    def incident(q):
        return np.stack(
            [np.bincount(pairs[:, i + 1], weights=q[:, i], minlength=len(V)) for i in range(3)]
        ).sum(0)

    wt = np.ones(len(u0))
    b /= np.sqrt(1 + incident(bary * bary))[:, None, None]
    a = np.empty_like(u0)
    grad = np.empty_like(a)
    fun = lib.evalj
    fun.restype = c_double
    ptrs = [
        np.ascontiguousarray(p, "i" if p.dtype.kind in ["i", "u"] else np.float64)
        for p in (u0, b, a, grad, t, goal, pairs, bary, metric, wt)
    ]
    u0, b, a, grad, t, goal, pairs, bary, metric, wt = ptrs
    args = [c_void_p(i.ctypes.data) for i in ptrs]
    args = args[:4] + [len(a), len(t)] + args[4:]
    d = np.zeros(len(a) * 3)
    for kappa, limit, loops in [
        (0.25, 0.46, 145),
        (2, 0.45, 150),
        (20, 0.35, 200),
        (200, 0.27, 200),
        (1500, 0.21, 200),
        (20000, 0.15, 200),
    ]:

        def loss(D):
            E = fun(c_void_p(D.ctypes.data), *args, c_double(kappa), c_double(limit), c_double(reg))
            return E, grad.copy().ravel()

        lo = minimize(
            loss,
            d,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": loops, "maxcor": 12, "ftol": 1e-12, "gtol": 1e-7},
        )
        d = lo.x
        E, _ = loss(d)
        rel = det3(a, t) / goal
        print(
            "joint",
            kappa,
            lo.nit,
            round(perf_counter() - at, 2),
            "err",
            E,
            "min",
            rel.min(),
            (rel < 0).sum(),
            flush=True,
        )
        if rel.min() > 0.06 and kappa >= 2:
            break
    if not np.all(rel > 0):
        raise ValueError("joint map still has folds")
    return a[:N], a[N:]

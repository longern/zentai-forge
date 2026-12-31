"""Register a patch of the existing mesh before independently simulating it."""

import numpy as np
from scipy.sparse import bsr_matrix, coo_matrix, csr_matrix, diags, eye, kron

from calibration import accumulate
from fit_digits import derivative
from optimize import minim
from positive import positive_factor
from relief import jacobian
from verify import Shell, area, dot, norm, normal, require, weights

from .foot import Foot, proportional, station


def shell_energy(y, t, g, A, n, goal, orient):
    """Corotated membrane regularizer with separate area and orientation barriers.

    If sigma_i are the two singular values of [u v], J = sigma_1 sigma_2
    and s = sigma_1 + sigma_2. The basic term is 1/2 sum (sigma_i-goal)^2.
    The material chart is y down, so v cross u points outward in space.
    """
    u, v = derivative(y, t, g).transpose(2, 0, 1)
    w = np.cross(v, u)
    J = norm(w)
    signed = dot(w, n)
    small = np.minimum(0.0, signed - 0.46)
    s = np.sqrt(dot(u, u) + dot(v, v) + 2 * J)
    if J.min() < 0.025:
        return np.inf, None
    delta = np.minimum(0.0, J - 0.48)
    E = A @ (0.5 * ((s - goal) ** 2 + goal**2 - 2 * J + orient * small**2) + 0.24 * delta**2 / J)
    f = (1 - goal / s)[:, None]
    z = (
        orient * small[:, None] * n
        + ((0.24 * delta * (2 - delta / J) - J * goal / s) / J**2)[:, None] * w
    )
    U = f * u + np.cross(z, v)
    V = f * v + np.cross(u, z)
    grad = (U[:, None, :] * g[:, :, 0, None] + V[:, None, :] * g[:, :, 1, None]) * A[:, None, None]
    return E, accumulate(t, grad, len(y))


def blocks(p):
    i = np.arange(len(p), dtype=np.int32)
    return bsr_matrix((p, i, np.arange(len(i) + 1)), shape=(3 * len(p), 3 * len(p))).tocsr()


def laplace(g, A, t, n):
    return coo_matrix(
        (
            (g @ g.transpose(0, 2, 1) * A[:, None, None]).ravel(),
            (t.repeat(3, 1).ravel(), np.tile(t, (1, 3)).ravel()),
        ),
        shape=(n, n),
    ).tocsr()


def register_patch(
    lib,
    p,
    x,
    t,
    y,
    side,
    *,
    height=0.53,
    dip=0.19,
    back=-0.19,
    show=False,
    steps=28,
    inner=18,
    offset=1.0,
    paper=None,
    start=None,
    pull=1.0,
    r0=0.92,
    r1=1.52,
):
    f = Foot(x, t, side)
    c = p.surface
    m = 1 if side == "R" else -1
    movable = (y[:, 1] < r1 * f.L) & (y[:, 0] * m > 0)
    include = movable[c].any(1)
    subset = np.unique(c[include])
    local = np.full(len(y), -1)
    local[subset] = np.arange(len(subset))
    free = np.flatnonzero(movable[subset])
    T = local[c[include]]
    size = len(subset)
    reach = np.clip((r1 - y[subset, 1] / f.L) / (r1 - r0), 0, 1)
    reach = reach**2 * (3 - 2 * reach)
    u = p.xy if paper is None else paper
    g, A = jacobian(u, p.tri[include])
    K = laplace(g, A, T, size)
    mass = np.bincount(T.ravel(), np.repeat(A / 3, 3), minlength=size)
    ref = y[subset]
    X = (y if start is None else start)[subset].copy()
    bverts = np.unique(f.t)
    rev = bverts[x[bverts, 1] < r1 * f.L - 16]
    # Compact the body patch so normal estimation never sees isolated vertices.
    body = Shell(lib, x[bverts], np.searchsorted(bverts, f.t))
    bmass = weights(x, f.t)[rev]
    bpts = x[rev]
    bnorm = body.normal[np.searchsorted(bverts, rev)]
    field = np.full(size, 0.000003) + 0.016 * (1 - reach) ** 2
    paths = {k: p.weld[s.reshape(-1, 2)[:, 0]] for k, s in p.block["seams"]}
    targets = f.guides(paths, side, height, dip, back)
    pins = {}
    for k, (a, r) in targets.items():
        require(np.all(local[a] >= 0), "route leaves the foot patch")
        s = proportional(ref[local[a]])
        goal = station(r, s)
        for i, j in zip(local[a], goal):
            # A bifurcation has one shared goal, even if visited by three paths.
            require(i not in pins or norm(pins[i] - j) < 1.0e-6, "inconsistent rail junction")
            pins[i] = j
    bound = np.array(list(pins))
    goals = np.stack(list(pins.values()))
    # Tangential continuation: do not cut through toes on the way to a rail.
    kii = kron(K, eye(3), format="csr")
    var = (free[:, None] * 3 + np.arange(3)).ravel()
    for it in range(steps):
        phase = (it + 1) / steps
        a = np.clip((phase - 0.60) / 0.40, 0, 1)
        sd = 0.038 + 0.14 * a
        wall = 0.022 + 0.25 * a
        attract = 0.00005
        orient = 3.5 + 5 * a
        # Alternate a closest surface query and a differentiable local fit.
        # The reverse quadrature below prevents bridging over the toes.
        skin, n = body.project(X)
        gap = offset + 0.25 * a
        pos = skin + gap * n
        diff = goals - X[bound]
        projected = diff - dot(diff, n[bound])[:, None] * n[bound]
        target = (
            pos[bound]
            + projected
            * np.minimum(1.0, (5.2 - 1.2 * a) / np.maximum(norm(projected), 0.0001))[:, None]
        )
        pinspring = 0.066 * pull * (1 - 0.35 * a)
        shell = Shell(lib, X, T)
        closest, r, w = shell.nearest(bpts)
        expected = normal(n[T].mean(1))
        M = csr_matrix(
            (w.ravel(), (np.arange(len(w)).repeat(3), T[closest].ravel())), shape=(len(w), size)
        )
        mt = M.T.tocsr()
        D = mass * (field + attract)
        D[bound] += mass[bound] * pinspring
        # Positive metric for normal contact. Allow sliding along the surface.
        pp = (sd * mass + (mt @ bmass) * wall * 0.7)[:, None, None] * (
            n[:, :, None] * n[:, None, :]
        )
        base = kii * 1.38 + diags(D.repeat(3)) + blocks(pp)
        solve = positive_factor(base[var][:, var])
        goals_f = 1.04

        def loss(v):
            q = X.copy()
            q[free] = v
            energy, grad = shell_energy(q, T, g, A, expected, goals_f, orient)
            if grad is None:
                return np.inf, np.zeros_like(v)
            delta = q - pos
            d = dot(delta, n)
            residual = q - ref
            r = q[bound] - target
            energy += 0.5 * (
                mass @ (sd * d**2 + field * dot(residual, residual) + attract * dot(delta, delta))
                + pinspring * mass[bound] @ dot(r, r)
            )
            grad += mass[:, None] * (
                (sd * d)[:, None] * n + field[:, None] * residual + attract * delta
            )
            grad[bound] += (mass[bound] * pinspring)[:, None] * r
            back = np.minimum(dot(M @ q - bpts, bnorm) - gap + 0.08, 0.0)
            energy += 0.5 * wall * bmass @ (back * back)
            grad += mt @ ((wall * bmass * back)[:, None] * bnorm)
            return float(energy), grad[free]

        V, e = minim(loss, X[free], solve, inner)
        step = norm(V - X[free]).max()
        X[free] = V
        if show and (it % 4 == 0 or it + 1 == steps):
            face_normal = normal(area(X[T]))
            F = derivative(X, T, g)
            s = np.linalg.svd(F, compute_uv=False)
            print(
                "registration",
                side,
                it,
                "E",
                round(e),
                "distance",
                np.percentile(norm(diff), [50, 100]).round(2),
                "step",
                round(step, 2),
                "stretch",
                np.percentile(s, [0, 1, 50, 99, 100], axis=0).round(2).T.ravel(),
                "hits",
                shell.hits(body),
                shell.hits(),
                "normal",
                round(dot(face_normal, expected).min(), 2),
                flush=True,
            )
    out = (y if start is None else start).copy()
    out[subset[free]] = X[free]
    return out


def lift(lib, body, patch, z, active, *, clearance=0.46, limit=12, show=False):
    """Recompute closest pairs as the initial mesh changes. Never alter a solved pose."""
    f = patch[active[patch].any(1)]
    ids = np.unique(f)
    # Include coinciding points of the two edge families as well as
    # body and shell vertices. Only the varying patch has to move.
    low = z[ids].min(0) - 6
    high = z[ids].max(0) + 6
    bverts = (body.x > low).all(1) & (body.x < high).all(1)
    relevant = body.t[bverts[body.t].any(1)]

    def support(t):
        edges = np.stack([t, np.roll(t, -1, axis=1)], 2).reshape(-1, 2)
        i, j = edges[edges[:, 0] < edges[:, 1]].T
        verts = np.unique(t)
        return np.vstack((np.column_stack((verts, verts)), np.column_stack((i, j))))

    mask = support(relevant)
    samples = body.x[mask].mean(1)
    bn = normal(body.normal[mask].mean(1))
    out = z.copy()
    shell_idx = support(f)
    for i in range(limit):
        shell = Shell(lib, out, patch)
        hits = shell.hits(body)
        v = out[shell_idx].mean(1)
        cp, n = body.project(v)
        gap = dot(v - cp, n)
        ts, back, w = shell.nearest(samples)
        diff = dot(back - samples, bn)
        rev = patch[ts]
        step = np.zeros_like(z)
        sk = np.zeros(len(z))
        for ii, groups, axis, dist in [
            (shell_idx, np.ones_like(shell_idx) * 0.5, n, gap),
            (rev, w, bn, diff),
        ]:
            move = active[ii] * groups
            sel = (dist < clearance) & (move.sum(1) > 0.1)
            if not np.any(sel):
                continue
            m = move[sel]
            offset = np.minimum(clearance - dist[sel], 1.5)[:, None] * axis[sel]
            # Weighted Jacobi projection for active triangle half spaces.
            for a, b in zip(ii[sel].T, m.T):
                np.add.at(step, a, b[:, None] * offset)
                np.add.at(sk, a, b)
        shift = step / np.maximum(sk[:, None], 0.2)
        if show:
            print(
                "lift",
                i,
                hits,
                round(gap.min(), 3),
                round(diff.min(), 3),
                round(norm(shift).max(), 3),
            )
        if hits == 0 and norm(shift).max() < 0.04:
            break
        out += 1.15 * shift
    check = Shell(lib, out, patch)
    require(not check.hits() and not check.hits(body), "invalid initial envelope")
    return out

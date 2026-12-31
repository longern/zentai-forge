"""Solve the flat pattern for a constrained placement before physical trials."""

import numpy as np
from scipy.sparse import diags, eye, kron

from bands import Margins
from calibration import accumulate, feed_cost, regularizer
from fit_digits import derivative, potential, straight
from optimize import minim
from positive import positive_factor
from relief import constraints, jacobian
from rim import FairRim
from verify import norm, normal, require

from .conform import laplace


def foot_weights(p, y, side, L, inside=0.81, end=1.39):
    sign = 1 if side == "R" else -1
    u = np.clip((end - y[p.weld, 1] / L) / (end - inside), 0, 1)
    return u**2 * (3 - 2 * u) * (sign * y[p.weld, 0] > 0)


def balance(
    p,
    field,
    shown,
    *,
    start=None,
    goal=0.937,
    bar=11.0,
    floor=0.777,
    rim=5.0,
    ridge=0.00018,
    reg=0.057,
    feed=35.0,
    rawtether=0.00032,
    steps=95,
    show=False,
    dart_penalty=None,
):
    """Update flat coordinates in a fixed support, with a transition collar.

    Fit the inverse material gradient on the new initial surface. Penalize
    seam feed, jagged edges, and loss of margin to adjacent panels, then
    tighten the barriers in the second pass. The chart addresses stay fixed.
    """
    net = p.xy
    old = net if start is None else start
    ids = np.flatnonzero(field > 0)
    free = (2 * ids[:, None] + np.arange(2)).ravel()
    choice = field[p.tri].max(1) > 0
    tr = p.tri[choice]
    patch = p.surface[choice]
    n = len(net)
    g, A = straight(shown, patch)
    mass = np.bincount(tr.ravel(), np.repeat(A / 3, 3), minlength=n)
    H, _ = regularizer(net, p.tri, p.links, ids, 85.0, 1.55)
    weights = mass[ids] * (ridge + 0.024 * (1.0 - field[ids]) ** 2)
    prior = H * reg + diags(weights.repeat(2))
    G = laplace(g, A, tr, n)
    K = kron(G[ids][:, ids], eye(2), format="csr")
    L = p.links[field[p.links].max((1, 2)) > 0.0]
    sl = norm(net[L[:, :, 0]] - net[L[:, :, 1]]).sum(1)
    trace = p.block["referencePx"].reshape(-1, 2) * p.block["header"]["mmPerPixel"]
    contour = FairRim(p, trace, 17.0, 0.012)
    margins = Margins(p, 2.0, reach=25.0)
    edgeweight = np.zeros(n)
    edgeweight[contour.a] = rawtether * mass[contour.a]
    tether = diags(edgeweight[ids].repeat(2))

    def solve(q0, pressure, curve, lb, it):
        dr = normal(q0[L[:, :, 1]] - q0[L[:, :, 0]]) * np.array([1.0, -1.0])[None, :, None]
        C = constraints(L.reshape(-1, 4), np.stack([-dr, dr], 2).reshape(-1, 4, 2), n)
        P = (C.T @ C) * (0.12 * pressure) + margins.metric(pressure) + contour.metric(q0) * curve
        solver = positive_factor(prior + K + tether + P[free][:, free])

        def loss(u):
            d = np.zeros_like(net)
            d[ids] = u.reshape(-1, 2)
            q = net + d
            F = derivative(q, tr, g)
            v, df = potential(F, A, goal, lb, floor)
            if not np.isfinite(v):
                return np.inf, np.zeros_like(u)
            grad = accumulate(tr, g @ df.transpose(0, 2, 1), n)
            gap = q - trace
            v += 0.5 * edgeweight @ np.sum(gap * gap, axis=1)
            grad += gap * edgeweight[:, None]
            vc, gc = contour.cost(q)
            vs, gs = feed_cost(q, L, sl, pressure, 0.06)
            vm, gm = margins.cost(d.ravel(), pressure)
            grad += gc * curve + gs + gm.reshape(-1, 2)
            if dart_penalty is not None:
                v += dart_penalty(q, grad)
            gu = prior @ u
            return v + vc * curve + vs + vm + 0.5 * gu @ u, grad[ids].ravel() + gu

        u, val = minim(loss, (q0 - net)[ids].ravel(), solver, it, 1.0e-6, maxmem=18)
        require(np.isfinite(val), "invalid inverse fit")
        q = net.copy()
        q[ids] += u.reshape(-1, 2)
        if show:
            s = np.linalg.svd(derivative(shown, patch, jacobian(q, tr)[0]), compute_uv=False)
            e = norm(q[L[:, :, 1]] - q[L[:, :, 0]])
            print(
                "inverse",
                round(val),
                "movement",
                norm(q - net).max().round(1),
                "max feed",
                round((e.max(1) / e.min(1) - 1).max(), 3),
                "stretch",
                np.percentile(s, [0, 1, 50, 99, 100], axis=0).round(2).T.ravel(),
                flush=True,
            )
        return q

    q = solve(old, feed * 0.25, rim * 0.4, bar * 0.2, steps)
    q = solve(q, feed, rim, bar, steps)
    return q

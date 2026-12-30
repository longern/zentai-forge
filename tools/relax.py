"""Slide boundary vertices along the traced pattern without moving the outline."""

from itertools import pairwise

import numpy as np
from scipy.optimize import minimize


def relax(metric, seed, faces, rim, t, period, at, pins=None):
    # Free the boundary in its tangent direction, retaining order, pinned
    # notches, and the panel contour. Solve on the coarse, physical mesh.
    def norm(x):
        return np.sqrt((x * x).sum(-1))

    def normal(x):
        return x[:, ::-1] * [1, -1]

    def det(x, y):
        return x[:, 0] * y[:, 1] - x[:, 1] * y[:, 0]

    inside = np.setdiff1d(np.arange(len(seed)), rim)
    x, y, z = metric.transpose(1, 0, 2)
    q = seed.copy()
    q[rim] = at(t)
    scale = np.sqrt(
        -det(q[rim], q[np.roll(rim, -1)]).sum() / norm(np.cross(y - x, z - x)).sum()
    )
    x, y = (y - x) * scale, (z - x) * scale
    a, b, c = faces.T
    base = norm(x)
    h = norm(np.cross(x, y)) / base
    span = (x * y).sum(1) / base
    p = 1 / base
    r = span / (base * h)
    s = -1 / h
    weight = 0.5 * base * h
    idx = np.r_[a, b, c]
    coeff = np.bincount(
        idx,
        weights=np.r_[
            weight * (p**2 + (r + s) ** 2), weight * (p**2 + r**2), weight * s**2
        ],
        minlength=len(q),
    )
    pre = 1 / np.sqrt(coeff)
    ipre = pre[inside, None]
    bpre = pre[rim]
    if pins is not None:
        bpre[np.isin(rim, pins)] = 0
    p, r, s = p[:, None], r[:, None], s[:, None]
    # keep an arc-length floor on each edge, including across the wrap
    desired = np.roll(t, -1) - t
    desired[-1] += period
    eps = np.minimum(0.4, 0.45 * desired)
    moving = len(inside) * 2

    def decode(flat):
        q[inside] = flat[:moving].reshape(-1, 2) * ipre
        u = t + flat[moving:] * bpre
        q[rim] = at(u)
        return u

    def energy(flat, reg):
        times = decode(flat)
        e = q[b] - q[a]
        u = e * p
        v = e * r + (q[c] - q[a]) * s
        d = det(u, v)
        length = np.sqrt(d * d + reg * reg)
        inv = np.where(d > 0, 2 / (d + length), 2 * (length - d) / (reg * reg))
        trace = (u * u + v * v).sum(1)
        # Corotational strain plus a regularized ratio barrier.
        rot = np.sqrt(np.maximum(trace + 2 * d, 0) + 1.0e-8)
        rel = 0.22
        val = weight @ (trace - 2 * rot + 2 + rel * trace * inv)
        scale = weight * (1 - 1 / rot + rel * inv)
        grad_d = weight * (-2 / rot - rel * trace * inv / length)
        gu = 2 * scale[:, None] * u + grad_d[:, None] * normal(v)
        gv = 2 * scale[:, None] * v - grad_d[:, None] * normal(u)
        gb = gu * p + gv * r
        gc = gv * s
        g = np.column_stack(
            [
                np.bincount(idx, weights=column, minlength=len(q))
                for column in np.vstack((-gb - gc, gb, gc)).T
            ]
        )
        stiff = 0.0025
        diff = q - seed
        val += 0.5 * stiff * (diff * diff).sum()
        g += stiff * diff
        delta = times - t
        step = np.roll(delta, -1) - delta + desired
        low = np.minimum(step - eps, 0)
        amp = 35
        reg_t = 0.012
        val += 0.5 * (amp * (low @ low) + reg_t * (delta @ delta))
        tangent = (at(times + 0.02) - at(times - 0.02)) / 0.04
        gt = (g[rim] * tangent).sum(1) + reg_t * delta + amp * (np.roll(low, 1) - low)
        return val, np.r_[(g[inside] * ipre).ravel(), gt * bpre]

    flat = np.r_[(q[inside] / ipre).ravel(), np.zeros_like(t)]
    for reg in (0.5, 0.16, 0.065):
        opt = minimize(
            energy,
            flat,
            args=(reg,),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 190, "ftol": 1e-11, "maxcor": 10},
        )
        flat = opt.x
    times = decode(flat)
    # Project arc increments back onto ordered knot intervals.
    starts = np.where(np.isin(rim, pins))[0] if pins is not None else np.array([0])
    for left, r in pairwise(np.r_[starts, starts[0] + len(rim)]):
        seq = np.arange(left, r + 1) % len(rim)
        arcs = times[seq] + (np.arange(left, r + 1) >= len(rim)) * period
        gaps = np.maximum(np.diff(arcs), eps[seq[:-1]])
        times[seq[:-1]] = (
            arcs[0]
            + np.r_[0, np.cumsum(gaps[:-1])] * (arcs[-1] - arcs[0]) / gaps.sum()
            - (seq[:-1] < left) * period
        )
    assert np.all(np.diff(times) > 0)
    q[rim] = at(times)
    return q, times

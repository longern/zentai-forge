"""Inverse design loss evaluated along horizontal contours of the sewn shell.

This guiding objective samples a set of evenly spaced arcs. Its derivatives
include slip of both endpoints along the closed curve, and motion of each
intersection up or down a triangle edge. Use ring_load for a separate check
of ALL positions of the gauge, including extrema between samples.
"""

import numpy as np
from verify import dot, norm, section_segments, require


def perimeters(
    a, b, sliding=3100.0, mean=830.0, target=1.091, lo=1.044, hi=1.144, window=30.0, n=164
):
    """Differentiate measured stretch on a closed slice including each sliding cut."""
    require(a.ndim == 1 and a.shape == b.shape and len(a) > 0 and n > 0, "invalid arc dimensions")
    require(
        np.isfinite(a).all() and np.isfinite(b).all() and min(a.min(), b.min()) >= 0,
        "invalid lengths",
    )
    p = np.r_[0, np.cumsum(np.tile(a, 2))]
    r = np.r_[0, np.cumsum(np.tile(b, 2))]
    L = a.sum()
    B = b.sum()
    require(0 < window < L and B > 0, "gauge larger than circumference")
    # Interior locations avoiding the specific vertices (fixed fractions).
    alpha = (np.arange(n) + 0.5) / n
    s = np.r_[alpha * L, alpha * L + window]
    i = np.searchsorted(p, s, side="right") - 1
    slope = np.tile(b / np.maximum(1.0e-12, a), 2)[i]
    frac = (s - p[i]) / np.maximum(1.0e-12, np.tile(a, 2)[i])
    rb = r[i] + (s - p[i]) * slope
    paper = rb[n:] - rb[:n]
    require(paper.min() > 1.0e-8, "collapsed contour")
    ratio = window / paper
    deficit = ratio - np.clip(ratio, lo, hi)
    excess = L / B - target
    loss = 0.5 * (sliding * np.mean(deficit**2) + mean * excess**2)
    dL = loss + mean * L * excess / B
    loss *= L
    dB = -mean * excess * (L / B) ** 2
    dR = -sliding * L / n * deficit * window / paper**2
    gr = np.r_[-dR, dR]
    dL += np.dot(np.tile(alpha, 2) * slope, gr)

    # Each preceding whole interval contributes one, followed by the
    # fractional endpoint entry. Merge gradients through the circular wrap.
    def prefix(v):
        a1 = np.bincount(i, v, minlength=len(p))
        a2 = np.bincount(i, frac * v, minlength=len(p))
        return (np.cumsum(a1[::-1])[-2::-1] + a2[:-1]).reshape(2, -1).sum(0)

    return loss, dL - prefix(gr * slope), dB + prefix(gr)


def at_level(x, t, q, flat, height, **weights):
    f = section_segments(x, t, q, flat, height)[0]
    tri = t[f]
    paper = flat[f]
    y = x[tri, 1]
    j, u = np.nonzero((y < height) != (np.roll(y, -1, axis=1) < height))
    v = (u + 1) % 3
    require(np.array_equal(j, np.arange(len(f)).repeat(2)), "slice length")
    i0 = tri[j, u]
    i1 = tri[j, v]
    p0 = paper[j, u]
    p1 = paper[j, v]
    dx = x[i1] - x[i0]
    dq = q[p1] - q[p0]
    w = (height - y[j, u]) / dx[:, 1]

    def along(ends):
        return ends[1::2] - ends[::2]

    dy = along(x[i0] + w[:, None] * dx)
    dp = along(q[p0] + w[:, None] * dq)
    a = norm(dy)
    b = norm(dp)
    loss, d1, d2 = perimeters(a, b, **weights)

    def endpoints(grad):
        return np.stack([-grad, grad], 1).reshape(len(w), -1)

    dx0 = endpoints((d1 / np.maximum(a, 1.0e-12))[:, None] * dy)
    dq0 = endpoints((d2 / np.maximum(b, 1.0e-12))[:, None] * dp)
    dx0[:, 1] -= (dot(dx0, dx) + dot(dq0, dq)) / dx[:, 1]
    return (
        loss,
        (np.r_[i0, i1], np.vstack(((1 - w[:, None]) * dx0, w[:, None] * dx0))),
        (np.r_[p0, p1], np.vstack(((1 - w[:, None]) * dq0, w[:, None] * dq0))),
    )


def slice_cost(x, t, q, flat, levels, **weights):
    dX = np.zeros_like(x)
    dQ = np.zeros_like(q)
    value = 0.0
    for level in levels:
        loss, (ix, vx), (ip, vp) = at_level(x, t, q, flat, level, **weights)
        np.add.at(dX, ix, vx)
        np.add.at(dQ, ip, vp)
        value += loss
    return value, dX, dQ

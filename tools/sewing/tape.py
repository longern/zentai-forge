"""First variation of a sliding tape through an arbitrary body plane.

After choosing the component by winding, differentiate the two cuts in each
triangle, the positions of both ends of the gauge and the sewn equilibrium.
Optimisation samples tape starts. Independent verification includes the
whole continuum of starting points and recomputes every intersection.
"""

import numpy as np
from scipy.sparse import coo_matrix, vstack

from sections import planes
from verify import norm, normal, section_segments, require


def windows(space, paper, alpha, width):
    """Relaxed/worn ratio and both Jacobians at fixed fractional starts."""
    L = space.sum()
    require(np.all(space > 0) and np.all(paper > 0) and 0.0 < width < L, "invalid tape")
    x = np.tile(space, 2)
    start = np.r_[0.0, np.cumsum(x)]
    ratios = np.tile(paper / space, 2)

    def rows(offset):
        u = alpha * L + offset
        j = np.searchsorted(start, u, side="right") - 1
        through = np.clip((u[:, None] - start[None, :-1]) / x, 0.0, 1.0)
        through = through.reshape(len(u), 2, -1).sum(1)
        return ratios[j, None] * (alpha[:, None] - through), through

    a, b = rows(0.0)
    c, d = rows(width)
    # The second station is alpha*L + width. Its absolute derivative
    # uses alpha, because the worn length of the ruler is constant.
    C = (c - a) / width
    D = (d - b) / width
    return D @ paper, C, D


def sparse_rows(ids, v, n):
    rows = np.arange(len(ids)).repeat(ids.shape[1] * v.shape[2])
    col = (v.shape[2] * ids[:, :, None] + np.arange(v.shape[2])).ravel()
    m = coo_matrix((v.ravel(), (rows, col)), shape=(len(ids), n * v.shape[2])).tocsr()
    m.eliminate_zeros()
    return m


def trace(z, t, p, l, faces, origin, axis):
    """Derivatives of lengths for a fixed set of cut edges, in world axes."""
    i = t[faces]
    j = l[faces]
    h = (z[i] - origin) @ axis
    a, u = np.nonzero((h < 0) != (np.roll(h, -1, axis=1) < 0))
    require(np.array_equal(a, np.arange(len(i)).repeat(2)), "incomplete contour")
    v = (u + 1) % 3
    den = h[a, v] - h[a, u]
    w = -h[a, u] / den
    z0, z1 = i[a, u], i[a, v]
    p0, p1 = j[a, u], j[a, v]
    weight = np.c_[1.0 - w, w]

    def length(x, U, V):
        y = x[V] - x[U]
        sample = x[U] + w[:, None] * y
        edge = sample[1::2] - sample[::2]
        n = normal(edge)
        ends = np.stack([-n, n], 1).reshape(len(w), -1)
        along = np.sum(ends * y, axis=1) / den
        adjust = along[:, None] * axis

        def distribute(data):
            return (weight[:, :, None] * data[:, None, :]).reshape(len(i), 4, -1)

        return norm(edge), distribute(ends), distribute(adjust)

    worn, wx, wc = length(z, z0, z1)
    flat, fp, fc = length(p, p0, p1)
    iz = np.c_[z0, z1].reshape(-1, 4)
    ip = np.c_[p0, p1].reshape(-1, 4)
    valid = (worn > 1.0e-7) & (flat > 1.0e-7)
    return (
        worn[valid],
        flat[valid],
        sparse_rows(iz[valid], (wx - wc)[valid], len(z)),
        sparse_rows(iz[valid], -fc[valid], len(z)),
        sparse_rows(ip[valid], fp[valid], len(p)),
    )


def circuit(z, t, p, l, origin, axes, width=30.0, pitch=3.0):
    x = (z - origin) @ axes
    f = section_segments(x, t, p, l, 0.0, through=[0.0, 0.0])[0]
    a, b, M, N, P = trace(z, t, p, l, f, origin, axes[:, 1])
    count = int(np.ceil(a.sum() / pitch))
    alpha = (np.arange(count) + 0.5) / count
    ratio, A, B = windows(a, b, alpha, width)
    A = coo_matrix(A).tocsr()
    B = coo_matrix(B).tocsr()
    return ratio, A @ M + B @ N, B @ P, np.full(count, a.sum() / count)


class Tape:
    def __init__(self, body, z, p):
        blocks = [circuit(z, p.surface, p.xy, p.tri, o, F) for _, o, F, _ in planes(body.x)]
        base, spatial, paper, dx = zip(*blocks)
        self.old = np.concatenate(base)
        self.Z = vstack(spatial, format="csr")
        self.Q = vstack(paper, format="csr")
        self.mass = np.concatenate(dx)

    def eval(self, dz, dq, settings):
        s = self.old + self.Z @ dz.ravel() + self.Q @ dq.ravel()
        extra = s - np.clip(s, 1 / settings.tape_high, 1 / settings.tape_low)
        load = settings.tape_weight * self.mass
        val = 0.5 * load @ (extra**2)
        g = load * extra
        return val, (self.Z.T @ g).reshape(dz.shape), (self.Q.T @ g).reshape(dq.shape)

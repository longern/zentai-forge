"""Intrinsic fairing of the sewn net, in reference millimetres.

Each boundary edge carries a rotation and a log stretch relative to the
source. Penalize how fast *rotation changes* along the rim. The reference
can contain sharp corners, a slit or a hooked thumb. A sharp turn in the
source reduces coupling across that point, including in the higher-order
term. No seam labels, panel names, vertex numbers or spatial masks are used.
"""

import numpy as np
from scipy.sparse import csr_matrix, diags, eye, kron

from verify import norm, require


def difference(after, before, n):
    i = np.arange(len(after))
    return csr_matrix(
        (np.tile([1.0, -1.0], len(i)), (i.repeat(2), np.c_[after, before].ravel())),
        shape=(len(after), n),
    )


def circuit(tri, links):
    """Extract the oriented boundary and check it against the seam graph."""
    edges = np.vstack((tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]])).astype(int)
    _, ids, count = np.unique(np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True)
    rim = edges[ids[count == 1]]
    require(
        count.max() <= 2
        and np.array_equal(
            np.unique(np.sort(rim, axis=1), axis=0),
            np.unique(np.sort(links.reshape(-1, 2), axis=1), axis=0),
        )
        and rim.size == links.size,
        "seam graph does not tile the rim",
    )
    a, b = rim.T
    order = np.argsort(a)
    require(
        len(a) > 0 and (np.diff(a[order]) > 0).all() and np.array_equal(a[order], np.sort(b)),
        "boundary is not a union of cycles",
    )
    after = order[np.searchsorted(a[order], b)]
    return a, b, after


def angle(x):
    return np.arctan2(x[:, 1], x[:, 0])


def wrap(theta):
    return np.arctan2(np.sin(theta), np.cos(theta))


class FairRim:
    def __init__(self, paper, reference, span=18.0, size_cost=0.025, fan=0.0):
        require(
            reference.shape == paper.xy.shape
            and np.isfinite(reference).all()
            and span > 0
            and 0 < size_cost <= 1,
            "invalid curve controls",
        )
        require(np.isfinite(fan) and fan >= 0, "invalid junction cost")
        self.a, self.b, self.after = circuit(paper.tri, paper.links)
        n = len(self.a)
        ix = np.arange(n)
        self.D = difference(self.b, self.a, len(reference))
        self.L = difference(self.after, ix, n)
        self.alpha = size_cost
        raw = self.D @ reference
        self.length = length = norm(raw)
        require(np.all(length > 1.0e-6), "degenerate reference edge")
        self.heading = angle(raw)
        self.turn = wrap(self.L @ self.heading)
        # Frozen dual intervals. The energy is a quadrature in mm.
        dual = 0.5 * (length + length[self.after])
        weight = 1.0 / (1.0 + (self.turn / 0.38) ** 4)
        self.fan = None
        if fan:
            # A straight edge in a single panel may meet three other
            # straight edges at a single sewn node. Smooth *between*
            # junctions, with weaker coupling across excess-angle joins.
            _, row = np.unique(paper.weld[self.b], return_inverse=True)
            Z = csr_matrix((np.ones(n), (row, ix)))
            excess = Z @ (np.pi + self.turn) - 2.0 * np.pi
            strength = np.maximum(0.0, excess) / (np.pi / 3.0)
            effect = 1.0 / (1.0 + strength**6)
            weight *= effect[row]
            self.fan = Z
            self.fan_weight = fan * (1.0 - effect)
        K = diags(10.0 * weight / dual)
        gap = (dual + dual[self.after]) * 0.5
        curvature = self.L @ diags(1.0 / dual)
        # Both adjacent source turns must be smooth to couple them.
        joint = np.minimum(weight, weight[self.after])
        K += curvature.T @ diags(10.0 * span**2 * joint**2 / gap) @ curvature
        self.B = K.tocsr()
        self.H = (self.L.T @ K @ self.L).tocsr()
        self.edges = kron(self.D, eye(2), format="csr")

    def derivatives(self, q):
        u = self.D @ q
        s2 = (u * u).sum(1)
        require(np.min(s2) > 1.0e-10 and np.isfinite(s2).all(), "collapsed rim")
        v = u / s2[:, None]
        return u, np.sqrt(s2), v, np.c_[-v[:, 1], v[:, 0]]

    def cost(self, q):
        u, s, radial, tangent = self.derivatives(q)
        rotation = wrap(self.L @ (angle(u) - self.heading))
        scale = self.L @ np.log(s / self.length)
        f = self.B @ rotation
        g = self.alpha * (self.B @ scale)
        value = 0.5 * (f @ rotation + g @ scale)
        if self.fan is not None:
            # Soft one-sided regularization. The total need not be 360°:
            # elastic folds, slits and curved surfaces do need angle excess.
            turns = wrap(self.turn + rotation)
            extra = np.maximum(0.0, self.fan @ (np.pi + turns) - (2.25 * np.pi))
            value += 0.5 * (extra * self.fan_weight) @ extra
            f += self.fan.T @ (extra * self.fan_weight)
        dx = tangent * (self.L.T @ f)[:, None] + radial * (self.L.T @ g)[:, None]
        return value, self.D.T @ dx

    def metric(self, q):
        """Frozen Gauss-Newton term. Do not freeze the cost or its derivative."""
        _, _, radial, tangent = self.derivatives(q)

        def form(basis, angular=False):
            u = (
                csr_matrix(
                    (basis.ravel(), np.arange(basis.size), 2 * np.arange(len(basis) + 1)),
                    shape=(len(basis), basis.size),
                )
                @ self.edges
            )
            matrix = u.T @ self.H @ u
            if angular and self.fan is not None:
                rows = self.fan @ self.L @ u
                matrix += rows.T @ diags(self.fan_weight) @ rows
            return matrix

        return form(tangent, True) + self.alpha * form(radial)

    def summary(self, q):
        """A fixed cohort in both reports. Never drop a new corner as an outlier."""
        u = self.D @ q
        turn = wrap(self.L @ angle(u))
        delta = wrap(turn - self.turn)
        # The 12 degree mask is based on the source only.
        smooth = np.abs(self.turn) < np.deg2rad(12.0)
        stats = {}
        for name, mask in [("all", np.ones_like(smooth)), ("gentle", smooth)]:
            if not np.any(mask):
                continue
            a = np.abs(np.rad2deg(turn[mask]))
            b = np.abs(np.rad2deg(delta[mask]))
            stats[name] = dict(
                count=int(mask.sum()),
                over15=int((a > 15).sum()),
                over30=int((a > 30).sum()),
                p95Deg=float(np.percentile(a, 95)),
                maxDeg=float(a.max()),
                p95DeltaDeg=float(np.percentile(b, 95)),
                maxDeltaDeg=float(b.max()),
            )
        return dict(turns=stats, lengthMm=float(norm(u).sum()), fairness=float(self.cost(q)[0]))

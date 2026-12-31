"""Refit the two sides of a ridge together in material space.

Equal sewing lengths do not rule out a shared surplus on a tight turn.
Trace lifted areas on the free cloth. Vary only nearby 2-D coordinates
and differentiate a short trajectory of the membrane on both supports.
Hold the starting 3-D state fixed during each line search, then discard
it and restart both trajectories for the next pass. Only an independent
whole-garment trial can establish what the resulting pattern does.
"""

from dataclasses import asdict, dataclass, replace
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import dijkstra

from calibration import Conditions, Paper, Patch, accumulate, regularizer
from optimize import minim
from positive import positive_factor
from relief import jacobian
from rim import FairRim, angle, wrap
from routing.ease import group_intervals, length_rows
from trajectory import compile_library
from verify import build_native, dot, norm, require, weights


@dataclass(frozen=True)
class Settings:
    # Targets for the inverse problem only. None are acceptance limits.
    reach: float = 0.076  # material radius as a fraction of standing height
    target: float = 1.94  # mm off the skin before penalizing excess
    gap_weight: float = 2.7
    outlier: float = 0.060  # quartic coefficient, per square mm
    slope: float = 337.0
    motion_weight: float = 6.6
    motion_max: float = 8.6
    target_extension: float = 1.29
    low: float = 0.92
    tensile: float = 3070.0
    compressive: float = 75.0
    hinge: float = 125.0
    turn_limit: float = 76000.0
    metric_weight: float = 105.0
    net_rim: float = 735.0
    net_fair: float = 4.0
    net_damp: float = 0.003
    net_prior: float = 6.0
    angle: float = 4550.0
    interval: float = 0.014
    run: float = 0.006
    iterations: int = 71
    initial: int = 1910
    steps: int = 143


def schedule():
    # Locate and shorten excess material. Broaden support up the ankle
    # before final balancing so the turn cannot displace a new peak there.
    seat = Settings()
    settle = replace(
        seat,
        steps=191,
        initial=1860,
        iterations=69,
        net_rim=915.0,
        net_prior=11.0,
        motion_weight=6.2,
        tensile=3980.0,
        compressive=45.0,
        gap_weight=3.45,
        outlier=0.11,
        hinge=250.0,
        interval=0.012,
        run=0.005,
        reach=0.08,
        turn_limit=152000.0,
        metric_weight=134.0,
    )
    return (
        seat,
        settle,
        replace(
            settle,
            steps=217,
            initial=1830,
            iterations=67,
            net_rim=1210.0,
            hinge=349.0,
            net_prior=14.0,
            gap_weight=4.50,
            outlier=0.14,
            slope=395.0,
            angle=3550.0,
            tensile=4630.0,
            compressive=39.0,
            target_extension=1.268,
            turn_limit=226000.0,
            metric_weight=176.0,
        ),
    )


def support(p, base, sewn, n, reach):
    """Smooth geodesic influence across the seam, never between opposite feet."""
    h = np.ptp(base[:, 1])
    require(h > 0 and reach > 0, "degenerate standing height or domain")
    lift = dot(sewn - base, n)
    roots = np.flatnonzero((base[:, 1] < base[:, 1].min() + 0.053 * h) & (lift > h * 0.003))
    if not len(roots):
        return np.zeros(len(base))
    i = p.tri.ravel()
    j = np.roll(p.tri, -1, axis=1).ravel()
    graph = csr_matrix(
        (norm(p.xy[i] - p.xy[j]), (p.weld[i], p.weld[j])), shape=(len(base), len(base))
    )
    paths = graph.minimum(graph.T)
    require(paths.nnz == graph.nnz, "unpaired material")
    radius = reach * h
    ds = dijkstra(paths, indices=roots, limit=radius, min_only=True)
    profile = np.clip((1 - ds / radius) * 1.6, 0, 1)
    return profile**2 * (3 - 2 * profile)


def strain_gradient(g, triangles, upper, lower, cfg):
    """Penalize each principal stretch, including compression on supported fabric."""
    F = g.transpose(0, 2, 1) @ triangles
    length, axes = np.linalg.eigh(F @ F.transpose(0, 2, 1))
    length = np.sqrt(np.maximum(1e-16, length))
    e = np.maximum(length[:, 1] - cfg.target_extension, 0)
    lo = np.minimum(length[:, 0] - cfg.low, 0)
    value = 0.5 * (upper @ (e * e) + lower @ (lo * lo))
    dl = np.stack([lower * lo, upper * e], axis=1) / length
    ds = (axes * dl[:, None, :]) @ axes.transpose(0, 2, 1)
    dy = g @ (ds @ F)
    # F = (dX/dq). A variation of flat coordinates changes the inverse
    # material basis. Include this direct term as well as the adjoint.
    return value, dy, -dy @ F.transpose(0, 2, 1)


class MetricGuard:
    """Control distortion of a paper triangle relative to the incoming net.

    An orientation check alone permits very thin slivers. Penalise singular
    values outside a broad reciprocal band using their material gradients.
    The inverse term diverges as the shortest direction collapses.
    """

    def __init__(self, source, tri, weight, scale=1.58):
        self.g, self.area = jacobian(source, tri)
        self.limit = scale
        self.tri = tri
        self.k = weight * self.area
        require(weight > 0 and scale > 1, "invalid metric penalty")

    def cost(self, q):
        A = self.g.transpose(0, 2, 1) @ q[self.tri]
        length, basis = np.linalg.eigh(A @ A.transpose(0, 2, 1))
        length = np.sqrt(np.maximum(length, 1.0e-16))
        down = np.maximum(1.0 / length - self.limit, 0.0)
        up = np.maximum(length - self.limit, 0.0)
        loss = 0.5 * self.k @ np.sum(down**2 + up**2, axis=1)
        rate = self.k[:, None] * (up / length - down / length**3)
        dA = (basis * rate[:, None, :]) @ (basis.transpose(0, 2, 1) @ A)
        return loss, accumulate(self.tri, self.g @ dA, len(q))


class FoldCost:
    """Penalize new sharp bends between neighboring facets of the seated cloth.

    Retain pre-existing curvature of the support. Count each interior edge
    once and skip the remote boundary of the auxiliary patch.
    """

    def __init__(self, y, t, area, field):
        a = t.astype(np.int64, copy=False).ravel()
        b = np.roll(t, -1, 1).ravel().astype(np.int64, copy=False)
        code = a * len(y) + b
        order = np.argsort(code)
        back = b * len(y) + a
        inv = order[np.minimum(np.searchsorted(code[order], back), len(order) - 1)]
        use = (code[inv] == back) & (a < b)
        (i, j) = np.flatnonzero(use) // 3, inv[use] // 3
        good = field[i] + field[j] > 0
        self.i = i[good]
        self.j = j[good]
        self.t = t
        self.scale = (
            (area[self.i] + area[self.j] + 18.0) * 0.5 * np.maximum(field[self.i], field[self.j])
        )
        _, _, _, n = self.normals(y)
        self.target = np.minimum(0.665, dot(n[self.i], n[self.j]) - 0.06)

    def normals(self, y):
        a, b, c = y[self.t].transpose(1, 0, 2)
        p, q = b - a, c - a
        s = np.cross(p, q)
        d = np.maximum(norm(s), 1.0e-10)
        return p, q, d, s / d[:, None]

    def cost(self, y):
        p, q, d, n = self.normals(y)
        i, j = self.i, self.j
        excess = np.minimum(dot(n[i], n[j]) - self.target, 0.0)
        f = self.scale * excess
        value = 0.5 * (excess @ f)
        dn = accumulate(np.r_[i, j], np.vstack((n[j], n[i])) * np.tile(f, 2)[:, None], len(n))
        dv = (dn - n * dot(dn, n)[:, None]) / d[:, None]
        db = np.cross(q, dv)
        dc = np.cross(dv, p)
        return value, accumulate(self.t, np.stack([-db - dc, db, dc], axis=1), len(y))


class TurnLimit:
    """Keep ordinary curves cuttable. Only existing corners may turn more sharply."""

    def __init__(self, rim, ref, xy, ordinary, k):
        original = wrap(rim.L @ angle(rim.D @ ref))
        # Limit the change of heading between successive needle intervals.
        # Preserve material corners and dart points even inside an active patch.
        length = norm(rim.D @ ref)
        goal = np.clip(0.5 * (length + length[rim.after]) / 30.0, 0.15, 0.38)
        self.cap = np.maximum(abs(original) + 0.05, goal)
        self.weight = k * ordinary
        _, _, _, tangent = rim.derivatives(xy)
        s = csr_matrix(
            (tangent.ravel(), np.arange(tangent.size), 2 * np.arange(len(tangent) + 1)),
            shape=(len(tangent), tangent.size),
        )
        J = rim.L @ s @ rim.edges
        self.metric = J.T @ diags(self.weight) @ J

    def cost(self, turns):
        extra = turns - np.clip(turns, -self.cap, self.cap)
        grad = self.weight * extra
        return 0.5 * (grad @ extra), grad


class Ridge:
    """Fixed data and differentiable costs for one support region."""

    def __init__(self, sub, data, area, region, cfg):
        self.sub = sub
        self.body = data.body
        self.cfg = cfg
        w = region[sub.ids]
        self.visible = w > 0
        self.face = w[sub.t].mean(1)
        self.folds = FoldCost(sub.y, sub.t, area, self.face) if cfg.hinge else None
        self.upper = self.face * (area + 15) * cfg.tensile
        self.lower = self.face * area * cfg.compressive
        self.mass = weights(sub.y, sub.t)
        self.w = w
        a = sub.t.ravel()
        b = np.roll(sub.t, -1, 1).ravel()
        self.edges = np.stack([a, b], axis=1)
        n = data.normals[sub.ids]
        self.direction = n[a] + n[b]
        self.direction /= norm(self.direction)[:, None]
        self.width = norm(sub.y[a] - sub.y[b])
        self.edge_cost = np.repeat(area * self.face / 3.0, 3) / np.maximum(self.width, 1.5) ** 2

    def cost(self, positions, backing, g):
        sub = self.sub
        cfg = self.cfg
        z = positions
        total, dx, dq = strain_gradient(
            g, z[sub.t], self.upper, self.lower * (1 if backing else 0.07), cfg
        )
        dy = accumulate(sub.t, dx, len(z))
        dx = z - sub.y
        radius = np.sqrt(dot(dx, dx) + 1.0e-12)
        # Squared distance to a closest point on the triangle mesh. Its
        # envelope derivative is normal to the active triangle, edge or vertex.
        delta = np.zeros_like(dx)
        delta[self.visible] = z[self.visible] - self.body.nearest(z[self.visible])[1]
        lift = np.sqrt(dot(delta, delta) + 1.0e-16)
        excess = np.maximum(0, lift - cfg.target)
        speed = np.maximum(0, radius - cfg.motion_max)
        offset = self.mass * self.w * cfg.gap_weight
        motion = self.mass * self.w * cfg.motion_weight
        total += 0.5 * (offset @ (excess**2) + motion @ (speed**2))
        total += 0.25 * cfg.outlier * (offset @ (excess**4))
        dy += (offset * excess * (1 + cfg.outlier * excess**2) / lift)[:, None] * delta + (
            motion * speed / radius
        )[:, None] * dx
        # Bound local changes of normal displacement, allowing the whole
        # foot to move tangentially. This discourages single-cell folds.
        a, b = self.edges.T
        slope = dot(dx[a] - dx[b], self.direction)
        slope -= np.clip(slope, -0.17 * self.width, 0.17 * self.width)
        force = cfg.slope * self.edge_cost * slope
        total += 0.5 * (slope @ force)
        dt = force[:, None] * self.direction
        dy += accumulate(self.edges, np.stack((dt, -dt), axis=1), len(z))
        if self.folds:
            s, u = self.folds.cost(z)
            total += cfg.hinge * s
            dy += cfg.hinge * u
        return total, dy, dq


def adjust(p, data, sub, start, cfg):
    region = support(p, data.placed, data.poses[-1], data.normals, cfg.reach)
    ids = np.flatnonzero(region[p.weld] > 0)
    if not len(ids):
        return start
    # The local prediction has a fixed remote rim. No adjustable paper
    # unknown may influence an element outside the simulated domain.
    require(not np.any(region[p.surface[~sub.cells]] > 0), "increase prediction halo")
    cols = (ids[:, None] * 2 + np.arange(2)).ravel()
    flat = sub.cut
    poses = [state.run(start, cfg.initial)[0] for state in sub.states]
    _, area = jacobian(p.xy, flat)
    guard = MetricGuard(p.xy, flat, cfg.metric_weight)
    ridge = Ridge(sub, data, area, region, cfg)
    H, K = regularizer(p.xy, p.tri, p.links, ids, 23.0, 4.0)
    mw = np.bincount(flat.ravel(), np.repeat(area / 3, 3), minlength=len(p.xy))
    base = H * cfg.net_fair + diags(np.repeat(mw[ids] * cfg.net_damp, 2))
    rim = FairRim(p, p.xy, 18, 0.012)
    metric = cfg.net_rim * rim.metric(start)
    # Separate objectives for total lengths and for differential feed
    # between adjacent needle stations. Penalize only the affected rows.
    pairs = []
    for group, tol, weight in (
        (None, cfg.interval, 355000),
        (group_intervals(p), cfg.run, 9800000),
    ):
        v, J = length_rows(p.xy, p.links, group)
        mask = np.flatnonzero(np.asarray(abs(J[:, cols]).sum(1)).ravel() > 0)
        pairs.append((group, mask, np.maximum(np.log1p(tol), abs(v[mask]) * 0.65), weight))
        metric += weight * 0.35 * (J[mask].T @ J[mask])
    # Adjacent signed turns should cancel along an ordinary sewn edge.
    # A dart tip or junction has different intrinsic geometry.
    joined = p.weld[rim.b]
    keys, iarc = np.unique(joined, return_inverse=True)
    Z = csr_matrix((np.ones(len(iarc)), (iarc, np.arange(len(iarc)))))
    mask = (Z @ np.ones(len(iarc)) == 2) & (region[keys] > 0)
    u = Z[mask]
    wa = region[keys[mask]]
    control = TurnLimit(rim, data.reference, start, mask[iarc], cfg.turn_limit)
    metric += 0.09 * control.metric
    prior = H * cfg.net_prior
    solver = positive_factor(
        base + prior + K * 630.0 + metric[cols][:, cols] + diags(np.repeat(mw[ids] * 0.24, 2))
    )

    def evaluate(v):
        q = start.copy()
        q[ids] += v.reshape(-1, 2)
        dc = (q - p.xy)[ids].ravel()
        if np.max(abs(v)) > 31 or np.linalg.det(q[flat[:, 1:]] - q[flat[:, :1]]).max() >= -1.0e-6:
            return np.inf, np.zeros_like(v)
        g, _ = jacobian(q, flat)
        s, gd = rim.cost(q)
        total = s * cfg.net_rim + 0.5 * (dc @ (base @ dc) + v @ (prior @ v))
        bound, sg = guard.cost(q)
        total += bound
        grad = cfg.net_rim * gd + sg
        for group, take, tol, weight in pairs:
            value, J = length_rows(q, p.links, group)
            extra = value[take] - np.clip(value[take], -tol, tol)
            total += 0.5 * weight * (extra @ extra)
            grad += weight * (J[take].T @ extra).reshape(q.shape)
        vec, _, _, G = rim.derivatives(q)
        turns = wrap(rim.L @ angle(vec))
        deviation = u @ turns
        slack = deviation - np.clip(deviation, -0.07, 0.07)
        total += 0.5 * cfg.angle * (wa @ (slack**2))
        raw, dh = control.cost(turns)
        total += raw
        da = G * (rim.L.T @ (dh + u.T @ (cfg.angle * wa * slack)))[:, None]
        grad += rim.D.T @ da
        for state, y0 in zip(sub.states, poses):
            try:
                y, adj = state.model.forward(q, y0, state.backing, cfg.steps)
            except ValueError as exc:
                if str(exc) != "divergent local relaxation":
                    raise
                return np.inf, np.zeros_like(v)
            s, dy, dq = ridge.cost(y, state.backing, g)
            total += s
            grad += accumulate(flat, dq, len(q))
            grad += adj(dy)
        return total, grad[ids].ravel() + base @ dc + prior @ v

    v = np.zeros(len(ids) * 2)
    v, minimum = minim(evaluate, v, solver, cfg.iterations, 1.0e-5, verbose=True, maxmem=16)
    require(np.isfinite(minimum), "invalid trajectory")
    result = start.copy()
    result[ids] += v.reshape(-1, 2)
    return result


def seat(source, pair, out):
    p = Paper(source)
    with TemporaryDirectory() as tmp:
        data = Conditions(pair, p, build_native(tmp, motion=False))
        require(data.passed, "start from a verified standing pair")
        y = data.placed[:, 1]
        # Dimensions of the auxiliary domain in mm, for the neutral
        # calibration only. The 25 mm boundary is outside the optimized area.
        seeds = np.flatnonzero(y < y.min() + 95.0)
        sub = Patch(p, data, compile_library(tmp), seeds, 145.0, 25.0, None, from_placement=True)
        q = p.xy
        stages = schedule()
        for k, cfg in enumerate(stages):
            q = adjust(p, data, sub, q, cfg)
            folder = out if k == len(stages) - 1 else out / f"pass{k + 1}"
            meta = dict(trials=data.files, passes=[asdict(a) for a in stages[: k + 1]])
            # Backtrack the entire proposal if the rounded, stored contour
            # fails the planar checks. Always restart from that rounded net.
            path = p.store(folder, q, meta, p.block["header"]["id"])
            q = Paper(path).xy
        fixed = ~np.isin(p.weld, sub.ids)
        require(np.array_equal(q[fixed], p.xy[fixed]), "outside local fit")
        return path


def distribute(p, pair, *, tensile, interval, total, stiffness):
    """Limit differential feed without shortening material at true stress peaks.

    Use both the open and welded results of both supports. Keep the
    registered foot routes and the rest of the net completely fixed.
    """
    from scipy.sparse import eye, kron
    from routing.ease import samples, solve

    ((identity, tri, states, zone),) = samples(p, pair, ())
    ids = np.unique(tri[zone])
    cols = (ids[:, None] * 2 + np.arange(2)).ravel()
    near = np.isin(tri, ids).any(1)
    # Include the halo of partially fixed cells in the directional strain solve.
    lift = kron(identity[:, ids], eye(2), format="csr")
    blocks = [(identity, lift, tri[near], [s[near] for s in states], tensile)]
    H, _ = regularizer(p.xy, p.tri, p.links, ids, 23.0, 3.0)
    H += FairRim(p, p.xy, 17.0, 0.012).metric(p.xy)[cols][:, cols] * 28.0
    q, history = solve(
        p,
        blocks,
        H,
        ids,
        iterations=8,
        damping=0.77,
        tensile=stiffness,
        interval=(interval, 1600.0),
        whole=(total, 78000.0),
    )
    keep = ~np.isin(np.arange(len(q)), ids)
    require(np.array_equal(q[keep], p.xy[keep]), "adjustment outside foot and ankle")
    return q, history


def finish_foot(source, pair, out):
    p = Paper(source)
    settings = dict(tensile=1.342, interval=0.025, total=0.013, stiffness=2400.0)
    q, history = distribute(p, pair, **settings)
    return p.store(out, q, dict(feedSteps=history, settings=settings), p.block["header"]["id"])

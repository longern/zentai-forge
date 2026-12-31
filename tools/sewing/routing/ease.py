"""Reduce differential feed without forcing short seams through tense areas."""

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags, eye, kron, vstack
from scipy.sparse.csgraph import dijkstra

from accept import compare, read
from block import validate_export
from calibration import Paper, regularizer
from positive import positive_factor
from relief import constraints, jacobian, stretch_rows, transfer
from rim import FairRim
from verify import index, norm, require, xyz


def length_rows(q, arcs, group=None):
    """Value and differential of log(a / b) at needle intervals or whole seams.

    Accumulate lengths before taking the log. A long edge in one interval
    can cancel a short one in the next, hence both sets of residuals matter.
    """
    edges = q[arcs[:, :, 1]] - q[arcs[:, :, 0]]
    lengths = norm(edges)
    directions = edges / lengths[:, :, None]
    parts = [
        constraints(arcs[:, i], np.stack([-v, v], axis=1), len(q))
        for i, v in enumerate(directions.transpose(1, 0, 2))
    ]
    if group is not None:
        lengths = group @ lengths
        parts = [group @ a for a in parts]
    a, b = lengths.T
    return np.log(a / b), diags(1 / a) @ parts[0] - diags(1 / b) @ parts[1]


def group_intervals(p):
    counts = [len(v) // 2 - 1 for _, v in p.block["seams"]]
    n = len(p.links)
    rows = np.repeat(np.arange(len(counts)), counts)
    return coo_matrix((np.ones(n), (rows, np.arange(n))), shape=(len(counts), n)).tocsr()


def read_states(block, folder, keys):
    trials = [read(folder, key) for key in keys]
    if len(trials) == 2:
        compare(*trials)
    deltas = []
    for trial, key in zip(trials, keys):
        validate_export(block, trial)
        r = trial["report"]
        require(
            r["fabric"] == "CL02"
            and r["mode"] == "balanced"
            and not r.get("adjustment")
            and not r["customBody"]
            and r["lineNPerMPerMm"] == 180
            and r["backingKPaPerMm"] == (0 if key == "free" else 1.5),
            "unexpected trial for feed adjustment",
        )
        for phase, material in (("open", "paper"), ("closed", "closed")):
            points = xyz(trial[phase], "xyz")[index(trial[material])]
            deltas.append(points[:, 1:] - points[:, :1])
    return xyz(trials[0]["contact"], "placedXYZ"), deltas


def samples(p, folder, finer):
    assigned, states = read_states(p.block, folder, ("balanced", "free"))
    # Keep the ankle and foot objective distinct from the rest of the suit.
    low = assigned[p.surface, 1].min(1) < assigned[:, 1].min() + 0.137 * np.ptp(assigned[:, 1])
    yield eye(len(p.xy), format="csr"), p.tri, states, low
    for level in finer:
        b, points, parent = transfer(p.block, [level])
        _, states = read_states(b, level, ("free",))
        yield points, b["index"].reshape(-1, 3), states, low[parent]


def adjust(p, material, *, section=0.03, run=0.017, foot=1.34, body=1.375, iterations=6):
    """Sparse Gauss-Newton steps on the original flat coordinates.

    Each surface contributes rows for *increasing* rest lengths in tensile
    directions. Map fine differentials back to the same coarse unknowns.
    Only intervals outside the requested ease band get a feed correction.
    Nothing forces exactly equal lengths at the expense of smooth edges.
    """
    prior, _ = regularizer(p.xy, p.tri, p.links, np.arange(len(p.xy)), 44, 4)
    rim = FairRim(p, p.xy, 17, 0.012)
    prior += rim.metric(p.xy) * 25
    blocks = []
    for positions, faces, states, low in material:
        lift = kron(positions, eye(2), format="csr")
        for mask, limit in ((low, foot), (~low, body)):
            blocks.append((positions, lift, faces[mask], [v[mask] for v in states], limit))
    return solve(
        p,
        blocks,
        prior,
        np.arange(len(p.xy)),
        iterations=iterations,
        damping=0.84,
        tensile=1100,
        interval=(section, 600),
        whole=(run, 25000),
    )


def solve(p, blocks, prior, ids, *, iterations, damping, tensile, interval, whole):
    """All triangular strains and paired lengths act on one set of paper points."""
    group = group_intervals(p)
    col = (ids[:, None] * 2 + np.arange(2)).ravel()
    q = p.xy.copy()
    history = []
    for _ in range(iterations):
        rows = []
        for positions, lift, tri, states, limit in blocks:
            for J, r in stretch_rows(positions @ q, tri, states, limit, lift):
                rows.append((J, r, tensile))
        for aggregate, cap, weight in [(None, *interval), (group, *whole)]:
            residual, J = length_rows(q, p.links, aggregate)
            excess = residual - np.clip(residual, -np.log1p(cap), np.log1p(cap))
            chosen = np.flatnonzero(excess)
            if len(chosen):
                rows.append((-J[chosen][:, col], excess[chosen], weight))
        if not rows:
            break
        A = vstack([a * np.sqrt(w) for a, r, w in rows], format="csr")
        b = np.concatenate([r * np.sqrt(w) for a, r, w in rows])
        step = positive_factor(prior + A.T @ A)(A.T @ b).reshape(-1, 2)
        q[ids] += damping * step
        jacobian(q, p.tri)
        history.append(dict(active=len(b), stepMm=float(norm(step).max())))
    return q, history


def ease_seams(source, pair, finer, dst):
    p = Paper(source)
    q, history = adjust(p, samples(p, pair, finer))
    return p.store(dst, q, dict(feedSteps=history), p.block["header"]["id"])


def affected_region(p, material, warning=1.44, reach=18):
    """Trace fine overstrain back to the parent, across both seam lips.

    Use the shorter of the two rest lengths along sewn edges. A region
    grows along the fabric, never across the air between adjacent digits.
    """
    roots = []
    for points, tri, states in material:
        for matrix, _ in stretch_rows(points @ p.xy, tri, states, warning):
            roots.append(points[np.unique(matrix.indices // 2)].indices)
    if not roots:
        return np.empty(0, dtype=int)
    src = p.tri.ravel()
    dst = np.roll(p.tri, -1, axis=1).ravel()
    graph = csr_matrix((norm(p.xy[src] - p.xy[dst]), (p.weld[src], p.weld[dst])))
    # A closed oriented shell supplies both directions for every edge.
    paths = graph.minimum(graph.T)
    require(paths.nnz == graph.nnz, "unpaired edge in the sewn surface")
    centers = np.unique(p.weld[np.concatenate(roots)])
    dist = dijkstra(paths, indices=centers, limit=reach, min_only=True)
    return np.flatnonzero(dist[p.weld] < reach)


def redistribute(p, material, *, limit=1.395, feed=0.037, run=0.018):
    """Revisit only regions still under high tension after balancing feed.

    A short smoothing radius protects the rest of the net. Include every
    adjacent triangle at *both* levels so correcting a fine hot spot cannot
    silently drop its coarser open or closed constraints.
    """
    ids = affected_region(p, material)
    if not len(ids):
        return p.xy.copy(), []
    col = (ids[:, None] * 2 + np.arange(2)).ravel()
    prior, _ = regularizer(p.xy, p.tri, p.links, ids, 7.0, 1.0)
    prior += 2.0 * FairRim(p, p.xy, 17, 0.012).metric(p.xy)[col][:, col]
    selected = np.zeros(len(p.xy))
    selected[ids] = 1.0
    blocks = []
    for points, tri, states in material:
        near = ((points @ selected)[tri] > 0).any(1)
        lift = kron(points[:, ids], eye(2), format="csr")
        blocks.append((points, lift, tri[near], [v[near] for v in states], limit))
    return solve(
        p,
        blocks,
        prior,
        ids,
        iterations=8,
        damping=0.8,
        tensile=1700,
        interval=(feed, 1100),
        whole=(run, 49500),
    )


def balance_junctions(source, first, second, dst):
    """Two support conditions, two material states and two nested resolutions."""
    p = Paper(source)
    material = []
    for chain in ([first], [first, second]):
        block, points, _ = transfer(p.block, chain)
        _, states = read_states(block, chain[-1], ("balanced", "free"))
        material.append((points, block["index"].reshape(-1, 3), states))
    q, history = redistribute(p, material)
    return p.store(dst, q, dict(junctionSteps=history), p.block["header"]["id"])

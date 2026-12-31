"""Adjust the resting metric of the fingers of a balanced garment.

Use anatomical fingertip landmarks and the initial contact envelope.
Never consult colour, measured errors on an artwork, panel labels, or
individual seam IDs. Only adjust the relaxed paper. Preserve the stitching
graph, original trace and initial 3D registration.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from bands import Margins
from block import attached_position
from calibration import Paper, accumulate, feed_cost, regularizer
from optimize import minim
from positive import positive_factor
from relief import constraints
from rim import FairRim
from scipy.sparse import coo_matrix, csr_matrix, diags, eye, kron
from scipy.sparse.csgraph import dijkstra
from verify import norm, require


def tip_distances(x, t, landmarks):
    """Shortest edge paths on the closed body, in physical units."""
    require(all(0 <= i < len(x) for i in landmarks), "missing fingertip")
    edge = np.stack((t, np.roll(t, -1, axis=1)), -1).reshape(-1, 2)
    g = csr_matrix((norm(x[edge[:, 0]] - x[edge[:, 1]]), tuple(edge.T)), shape=(len(x), len(x)))
    require(
        g.nnz == len(edge) and len(set(landmarks)) == len(landmarks) > 1,
        "invalid digital landmarks",
    )
    return dijkstra(g, indices=landmarks)


def zone(p, x, t, landmarks, low, high):
    """Partition hand regions by intrinsic distances on the neutral body.

    The geodesic distance between nearby fingertips goes through the
    interdigital web, even for adjacent tips only a few mm apart in 3D.
    The first half of that distance estimates the distal extent. Taper
    the fit through the palm, using the same weights for both seam lips.
    """
    require(0 < low < high <= 1, "bad transition interval")
    fields = tip_distances(x, t, landmarks)
    span = fields[:, landmarks].copy()
    np.fill_diagonal(span, np.inf)
    span = np.min(span, axis=1)
    require(np.isfinite(span).all() and span.min() > 0, "ambiguous fingers")
    field = np.min(fields / span[:, None], axis=0)
    a = p.block["triangleAndWeights"].reshape(-1, 3)
    weights = np.c_[1 - a[:, 1] - a[:, 2], a[:, 1:]]
    scale = (weights * field[t[a[:, 0].astype(int)]]).sum(1)[p.weld]
    v = np.clip((high - scale) / (high - low), 0.0, 1.0)
    return v * v * (3.0 - 2.0 * v)


def straight(x, t):
    """Face gradients in an orthonormal chart with the orientation of the net."""
    a, b, c = x[t].transpose(1, 0, 2)
    u, v = b - a, c - a
    l = norm(u)
    area = norm(np.cross(u, v))
    require(np.all(area > 1e-8), "invalid 3D envelope")
    local = np.zeros((len(u), 2, 2))
    local[:, 0, 0] = l
    local[:, 1, 0] = (u * v).sum(1) / l
    local[:, 1, 1] = -area / l
    g = np.linalg.inv(local).transpose(0, 2, 1)
    return np.concatenate([-g.sum(1, keepdims=True), g], axis=1), area * 0.5


def derivative(x, t, g):
    return (x[t[:, 1:]] - x[t[:, :1]]).transpose(0, 2, 1) @ g[:, 1:]


def potential(f, a, goal, bar, low):
    """Fit the two principal scales and penalise excessive local tightening.

    The target is measured on the wrapped envelope with a small air gap.
    The lower bound on the smaller stretch of the inverse map is a
    smooth penalty. Real stretch is measured after an independent solve.
    """
    # Principal rest lengths per mm of initially wrapped cloth.
    f11, f12, f21, f22 = f.reshape(-1, 4).T
    s = np.array([f11 + f22, f21 - f12]).T
    r = np.array([f11 - f22, f21 + f12]).T
    # Sum and difference of singular values in an oriented frame.
    h = np.hypot(*s.T)
    d = np.sqrt((r * r).sum(1) + 1e-12)
    if np.min(h - d) < 0.04:
        return np.inf, 0
    p = h - 2 * goal
    below = np.minimum(h - d - 2 * low, 0.0)
    val = 0.25 * (a @ (p * p + d * d + bar * below**2))
    u, v = (s * (0.5 * a * (p + bar * below) / h)[:, None]).T
    i, j = (r * (0.5 * a * (d - bar * below) / d)[:, None]).T
    df = np.stack([u + i, j - v, j + v, u - i], 1).reshape(f.shape)
    return val, df


def fit(
    p,
    start,
    x,
    t,
    landmarks,
    out,
    name,
    goal=0.92,
    low=0.52,
    high=0.88,
    weight=220.0,
    rimweight=75.0,
    ridge=0.33,
    bar=72.0,
    stretch=0.82,
    steps=180,
):
    active = zone(p, x, t, landmarks, low, high)
    ids = np.flatnonzero(active > 0)
    choice = np.flatnonzero(active[p.tri].max(1) > 0.0)
    print("Active", len(ids), len(choice), "vertices and triangles")
    net = p.xy
    raw = p.block["referencePx"].reshape(-1, 2) * p.block["header"]["mmPerPixel"]
    free = (ids[:, None] * 2 + np.arange(2)).ravel()
    fixed = np.ones(len(net), bool)
    fixed[ids] = False
    tr = p.tri[choice]
    g, A = straight(start, p.surface[choice])
    mask = active[tr].mean(1)
    scale = weight * (mask**1.5 + 0.002) * A
    mass = np.bincount(tr.ravel(), np.repeat(A / 3, 3), minlength=len(net))
    # Weak membrane and bending terms smooth changes to the paper. Freeze
    # the complement and increasingly tether points near the transition.
    H, _ = regularizer(net, p.tri, p.links, ids, 80.0, 1.8)
    reg = diags((mass[ids] * (ridge + 10.0 * (1.0 - active[ids]) ** 2)).repeat(2))
    base = H * 1.2 + reg
    K = coo_matrix(
        (
            (g @ g.transpose(0, 2, 1) * scale[:, None, None]).ravel(),
            (tr.repeat(3, 1).ravel(), np.tile(tr, (1, 3)).ravel()),
        ),
        shape=(len(net), len(net)),
    ).tocsr()
    K = kron(K[ids][:, ids], eye(2), format="csr")
    # Preserve feed, space between distinct edges and the variation in
    # turning angle along each contour. Build a fresh search metric
    # between continuation stages.
    L = p.links
    L = L[active[L].max((1, 2)) > 0.0]
    sl = norm(net[L[:, :, 1]] - net[L[:, :, 0]]).sum(1)
    rim = FairRim(p, raw, 12.0, 0.02)
    margin = Margins(p, 1.72, reach=5.0)

    def task(u, pres, feed, contour, goal, iterations):
        q = net.copy()
        q[ids] += u.reshape(-1, 2)
        edges = q[L[:, :, 1]] - q[L[:, :, 0]]
        dr = edges / norm(edges)[:, :, None] * np.array([1.0, -1.0])[None, :, None]
        C = constraints(L.reshape(-1, 4), np.stack([-dr, dr], 2).reshape(-1, 4, 2), len(net))
        grade = C.T @ C
        barrier = pres * 0.6
        P = grade * (0.18 * pres) + margin.metric(barrier) + rim.metric(q) * contour
        sol = positive_factor(base + K + P[free][:, free])

        def loss(u):
            delta = np.zeros_like(net)
            delta[ids] = u.reshape(-1, 2)
            q = net + delta
            f = derivative(q, tr, g)
            v, df = potential(f, scale, goal, bar, stretch)
            if not np.isfinite(v):
                return np.inf, np.zeros_like(u)
            jac = accumulate(tr, g @ df.transpose(0, 2, 1), len(net))
            s, j = feed_cost(q, L, sl, pres, feed)
            v += s
            jac += j
            s, j = rim.cost(q)
            v += s * contour
            jac += j * contour
            s, j = margin.cost(delta.ravel(), barrier)
            v += s
            jac += j.reshape(-1, 2)
            gu = base @ u
            return v + 0.5 * gu @ u, jac[ids].ravel() + gu

        v0 = loss(u)[0]
        ans, val = minim(loss, u, sol, iterations, 1e-6, verbose=False, maxmem=22)
        print(
            "step",
            goal,
            "loss",
            round(v0, 3),
            round(val, 3),
            "change",
            norm(ans.reshape(-1, 2)).max(),
            flush=True,
        )
        require(np.isfinite(val) and val <= v0, "unstable fit")
        return ans

    # Start nearly isometric. Increase seam and contour weights gradually.
    z = np.zeros(len(free))
    z = task(z, 280.0, 0.071, 0.16 * rimweight, max(1.03, goal), steps // 2)
    z = task(z, 1090.0, 0.077, 0.4 * rimweight, goal, steps)
    z = task(z, 3300.0, 0.086, rimweight, goal, steps)
    q = net.copy()
    q[ids] += z.reshape(-1, 2)
    stats = dict(
        goal=goal,
        low=low,
        high=high,
        weight=weight,
        rimweight=rimweight,
        ridge=ridge,
        bar=bar,
        stretch=stretch,
        steps=steps,
        active=len(ids),
    )
    p.store(out, q, stats, name)
    require(
        np.array_equal(net[fixed], Paper(out / "candidate.zfsew").xy[fixed]),
        "other vertices changed",
    )


def solve(source, model, out, name):
    paper = Paper(source)
    x = np.fromfile(model / "default.body", "<f4").reshape(-1, 3).astype(float) * 1000
    t = np.fromfile(model / "tri.raw", "<u4").reshape(-1, 3).astype(int)
    tags = json.loads((model / "fingertips.json").read_text())
    landmarks = [v["vertex"] for v in tags]
    # Round to the coordinates that actually enter the WebGPU simulation.
    start = attached_position(paper.block, x, t).astype(np.float32).astype(float)
    fit(paper, start, x, t, landmarks, out, name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("model", type=Path, help="Output from prepare.mjs")
    cli.add_argument("out", type=Path)
    cli.add_argument("--name", required=True)
    args = cli.parse_args()
    solve(args.source, args.model, args.out, args.name)

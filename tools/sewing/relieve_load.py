"""Redistribute tension on small radii of a standing garment.

The two full trial results are independent observations. Linearize their
membrane equilibria, keeping the active contact planes approximate. Use
the two predictions to select ONE change in the resting material chart.
No proposed spatial position, load, or colour is saved. Always re-sew and
remeasure both states with bending and collision tests before use.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp

from accept import compare, read
from bands import Margins
from block import validate_export
from calibration import Paper, accumulate, feed_cost, regularizer, stretch
from equilibrium import Equilibrium, Settings, basis, maximum_cost
from fit_digits import zone
from lineage import digest
from optimize import minim
from positive import positive_factor
from relief import constraints, jacobian
from rim import FairRim
from surface_cost import load_derivative
from verify import dot, norm, normal, require, weights


@dataclass(frozen=True)
class Params:
    # Optimization weights only. These do not define pass criteria.
    radius: float = 0.86
    strength: float = 0.185
    smooth: float = 38.0
    tethers: float = 0.12
    limit: float = 1.107
    peak: float = 113.0
    goal: float = 1.20
    feed: float = 850.0
    movement: float = 1.4
    stretch: float = 1.29
    gap: float = 1.65
    rimweight: float = 90.0
    maxiter: int = 82
    peak_load: float = 3.0
    shift: float = 0.032


def build(p, case, zone_mask, cfg):
    """Return value and gradient of a local equilibrium prediction.

    Solve K dy = -C dq for a proposed paper change dq. Approximate the
    change in normal traction with Z dy + Q dq. Pull the derivatives of
    both terms back through the same factorization in the adjoint solve.
    """
    # Keep a band of frozen paper triangles around the variables. Let
    # the accompanying surface deform by a local equilibrium response.
    y = np.array(case["closed"]["xyz"]).reshape(-1, 3)
    c = case["contact"]
    n = np.array(c["tangentNormals"]).reshape(-1, 3)
    x = np.array(c["placedXYZ"]).reshape(-1, 3)
    keep = zone_mask > 0
    for _ in range(3):
        keep[np.isin(p.weld, p.surface[keep[p.tri].any(1)].ravel())] = True
    choice = keep[p.tri].any(1)
    ws, tt = np.unique(p.surface[choice].ravel(), return_inverse=True)
    ids, ii = np.unique(p.tri[choice].ravel(), return_inverse=True)
    sub = SimpleNamespace(tri=ii.reshape(-1, 3), xy=p.xy[ids], surface=tt.reshape(-1, 3))
    t = sub.surface
    f = sub.tri
    mask = zone_mask[ids]
    mask_v = np.zeros(len(ws))
    mask_v[t] = mask[f]
    require(np.array_equal(mask_v[t], mask[f]), "unequal weights across seam")
    support = case["report"]["backingKPaPerMm"]
    state = Equilibrium(sub, y[ws], x[ws], n[ws], support, Settings(shift=cfg.shift))
    g, a = jacobian(sub.xy, f)
    F = g.transpose(0, 2, 1) @ y[ws][t]
    r = sp.kron(basis(g, t), sp.eye(3), format="csr")
    G = sp.kron(basis(g, f), sp.eye(2), format="csr")
    load, Z, Q = load_derivative(t, y[ws], n[ws], F, a, r, G)
    actual = np.asarray(case["closed"]["normalLoadKPaPerNode"])[ws]
    require(np.max(abs(actual - np.maximum(load, 0)) * mask_v) < 0.001, "inconsistent load")
    w = weights(y[ws], t) * mask_v
    wc = a * mask[f].mean(1)
    area = weights(y[ws], t)
    mz = np.minimum(mask_v, 1.0)
    normal_mass = cfg.movement * area

    def evaluate(delta, trace=False):
        d = delta[ids]
        dz = state.response(d)
        force = load + Z @ dz.ravel() + Q @ d.ravel()
        extra = np.maximum(force - cfg.goal, 0.0)
        dl = cfg.strength * w * extra
        v = 0.5 * (dl @ extra)
        value, grad = maximum_cost(force * mz, cfg.goal + 1.8, cfg.peak_load)
        v += value
        dl += grad * mz
        if trace:
            print(
                "support",
                support,
                "load",
                v,
                "max",
                np.max(force * mz),
                "max shift",
                norm(dz).max(),
            )
        dx = (Z.T @ dl).reshape(dz.shape)
        dp = (Q.T @ dl).reshape(d.shape)
        v += 0.5 * normal_mass @ dot(dz, dz)
        dx += normal_mass[:, None] * dz
        # Keep principal extensions controlled on both states.
        change = g.transpose(0, 2, 1) @ (dz[t] - d[f] @ F)
        strain, df = stretch(F + change)
        excess = np.maximum(strain - cfg.limit, 0.0)
        ds = cfg.peak * wc * excess
        v += 0.5 * (ds @ excess)
        value, grad = maximum_cost(strain, cfg.stretch, 4200.0)
        if trace:
            print("peak", value, strain.max(), 0.5 * (ds @ excess))
        v += value
        J = g @ (df * (grad + ds)[:, None, None])
        dx += accumulate(t, J, len(dz))
        dp += accumulate(f, -J @ F.transpose(0, 2, 1), len(d))
        dp += state.adjoint(dx)
        return v, ids, dp

    # Sparse paper derivative as part of the search metric.
    D = sp.coo_matrix(
        (
            np.ones(2 * len(ids)),
            (np.arange(2 * len(ids)), (2 * ids[:, None] + np.arange(2)).ravel()),
        ),
        shape=(len(ids) * 2, len(p.xy) * 2),
    )
    speed = Q @ D
    scale = cfg.strength * w * np.where(load > 0.05, 0.17, 0.04)
    return evaluate, speed.T @ sp.diags(scale) @ speed


def check_inputs(block, cases):
    if compare(*cases):
        return
    # This one intermediate optimizer precedes the anatomical wrap. Only
    # the locked, pre-wrap draft is expected to fail the new placement
    # test. Its full mechanical, sizing and motion checks still apply.
    legacy = json.loads((Path(__file__).parent / "fixtures" / "drafts.json").read_text())
    require(digest(block) == legacy["primary"]["immutable"], "unexpected pre-wrap block")
    for case in cases:
        r = case["report"]
        require(
            r["mechanicalPass"]
            and r["corePass"]
            and r["bandPass"]
            and r["path"]["passed"]
            and r["opening"]["passed"]
            and (r["digitalPass"] or not r["routes"]["passed"]),
            "initial pair not mechanically verified",
        )


def local_metric(p, cases, z, cfg, radius, bend, fade):
    """Smooth changes inside a patch and tether the fade-out to the original net."""
    ids = np.flatnonzero(z > 0)
    free = (2 * ids[:, None] + np.arange(2)).ravel()
    H, K = regularizer(p.xy, p.tri, p.links, ids, radius, bend)
    _, a = jacobian(p.xy, p.tri)
    mass = np.bincount(p.tri.ravel(), np.repeat(a / 3, 3), minlength=len(z))
    W = sp.diags((mass[ids] * (cfg.tethers + fade * (1 - z[ids]) ** 2)).repeat(2))
    base = H * cfg.smooth + W
    P = sp.csr_matrix((p.xy.size, p.xy.size))
    checks = []
    for c in cases:
        f, m = build(p, c, z, cfg)
        P += m
        checks.append(f)
    return ids, free, base, K, P, checks


def descent(p, cfg, ids, fn, solver, clip=np.inf):
    """Verify the joint derivative before changing any rest positions."""
    u = np.zeros(2 * len(ids))
    v0, gr = fn(u, True)
    # Directional finite difference of the entire adjoint + paper objective.
    test = np.random.default_rng(731).normal(size=len(u)) * 1e-6
    delta = (fn(test)[0] - fn(-test)[0]) * 0.5
    print("derivative", delta, gr @ test)
    np.testing.assert_allclose(delta, gr @ test, rtol=1e-4, atol=2e-7)
    ans, val = minim(fn, u, solver, cfg.maxiter, 1e-6, verbose=False, maxmem=20)
    require(val <= v0 and np.isfinite(val), "descent")
    peak = norm(ans.reshape(-1, 2)).max()
    if peak > clip:
        ans = ans * (clip / peak)
        require(fn(ans)[0] < v0, "no improvement within the step limit")
    fn(ans, True)
    q = p.xy.copy()
    q[ids] += ans.reshape(-1, 2)
    print("shift", np.max(norm(ans.reshape(-1, 2))))
    return q


def adjust(p, run, out, model, cfg, name):
    cases = [read(run, k) for k in ("balanced", "free")]
    check_inputs(p.block, cases)
    for c in cases:
        validate_export(p.block, c)
        r = c["report"]
        require(
            r["mode"] == "balanced"
            and not r["customBody"]
            and not r.get("adjustment")
            and r["fabric"] == "CL02",
            "expected neutral CL02 pair",
        )
        require(np.array_equal(p.xy.ravel(), np.array(c["paper"]["xy"])), "different geometry")
    x = np.fromfile(model / "default.body", "<f4").reshape(-1, 3).astype(float) * 1000
    t = np.fromfile(model / "tri.raw", "<u4").reshape(-1, 3).astype(int)
    require(
        np.array_equal(x.ravel(), np.array(cases[0]["contact"]["bodyXYZ"]))
        and np.array_equal(t.ravel(), np.array(cases[0]["contact"]["bodyIndex"])),
        "different reference body",
    )
    tips = [a["vertex"] for a in json.loads((model / "fingertips.json").read_text())]
    z = zone(p, x, t, tips, 0.49, cfg.radius)
    ids, free, base, K, P, checks = local_metric(p, cases, z, cfg, 43.0, 2.2, 2.55)
    raw = p.block["referencePx"].reshape(-1, 2) * p.block["header"]["mmPerPixel"]
    L = p.links[z[p.links].max((1, 2)) > 0]
    edge = p.xy[L[:, :, 1]] - p.xy[L[:, :, 0]]
    sl = norm(edge).sum(1)
    deriv = normal(edge) * np.array([1.0, -1.0])[None, :, None]
    U = constraints(L.reshape(-1, 4), np.stack([-deriv, deriv], 2).reshape(-1, 4, 2), len(z))
    margin = Margins(p, cfg.gap, reach=5.0)
    rim = FairRim(p, raw, 12.0, 0.02)
    P += U.T @ U * (cfg.feed * 0.19) + margin.metric(cfg.feed) + rim.metric(p.xy) * cfg.rimweight
    solver = positive_factor(base + K * (cfg.peak * 0.8) + P[free][:, free])

    def fn(u, trace=False):
        delta = np.zeros_like(p.xy)
        delta[ids] = u.reshape(-1, 2)
        q = p.xy + delta
        v, j = feed_cost(q, L, sl, cfg.feed, 0.084)
        s, h = rim.cost(q)
        v += s * cfg.rimweight
        j += h * cfg.rimweight
        s, h = margin.cost(delta.ravel(), cfg.feed)
        v += s
        j += h.reshape(-1, 2)
        b = base @ u
        v += 0.5 * (u @ b)
        if trace:
            print("base", v)
        for f in checks:
            s, l, h = f(delta, trace)
            v += s
            j[l] += h
        return v, b + j[ids].ravel()

    q = descent(p, cfg, ids, fn, solver)
    p.store(out, q, vars(cfg).copy(), name)
    fixed = z == 0
    require(
        np.array_equal(p.xy[fixed], Paper(out / "candidate.zfsew").xy[fixed]),
        "change outside active area",
    )
    print("proposed", out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("trials", type=Path, help="Pair of supported and free trials")
    cli.add_argument("model", type=Path, help="Output from prepare.mjs")
    cli.add_argument("out", type=Path)
    cli.add_argument("--name", required=True)
    args = cli.parse_args()
    adjust(Paper(args.source), args.trials, args.out, args.model, Params(), args.name)

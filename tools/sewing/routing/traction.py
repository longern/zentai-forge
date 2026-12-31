"""Rebalance distributed contact at the ankle and foot on the 2-D net.

This optional last inverse step sees the two standing solutions. It uses
the same linearized contact derivative as the glove step. Whole seams
and short intervals have separate feed penalties, avoiding a trade of
relief at a pressure concentration for a difficult length mismatch.
"""

import numpy as np

from accept import compare, read
from bands import Margins
from block import validate_export
from calibration import Paper
from positive import positive_factor
from relief import jacobian
from relieve_load import Params, descent, local_metric
from rim import FairRim
from routing.ease import group_intervals, length_rows
from verify import require, xyz


def ankle_weight(placed):
    """Include both feet and ankles, tapering to zero on the lower calves."""
    h = np.ptp(placed[:, 1])
    require(h > 0 and np.isfinite(h), "invalid standing height")
    y = (placed[:, 1] - placed[:, 1].min()) / h
    return np.clip((0.122 - y) / 0.041, 0.0, 1.0)


def relieve_feet(source, run, out):
    p = Paper(source)
    cases = [read(run, key) for key in ("balanced", "free")]
    require(compare(*cases), "the input net must pass both standing checks")
    for trial in cases:
        validate_export(p.block, trial)
        r = trial["report"]
        require(
            r["mode"] == "balanced"
            and not r["customBody"]
            and not r.get("adjustment")
            and r["lineNPerMPerMm"] == 180
            and r["fabric"] == "CL02",
            "expected a neutral CL02 pair",
        )
        require(np.array_equal(p.xy.ravel(), trial["paper"]["xy"]), "different geometry")
    region = ankle_weight(xyz(cases[0]["contact"], "placedXYZ")[p.weld])
    # These weights are only for choosing a small step. They do not define
    # safe pressures or change any limit used to assess the new pattern.
    cfg = Params(
        strength=0.72,
        smooth=132,
        tethers=0.23,
        limit=1.261,
        peak=400,
        goal=3.28,
        movement=2.6,
        rimweight=4900,
        peak_load=91,
        shift=0.013,
        feed=2500,
        stretch=1.36,
        gap=1.72,
        maxiter=105,
    )
    ids, free, base, stiffness, metric, terms = local_metric(p, cases, region, cfg, 23, 3.3, 4.8)
    margin = Margins(p, cfg.gap, reach=5.0)
    rim = FairRim(p, p.xy, 16.0, 0.014)
    pairs = []
    for group, allowance, weight in [
        (None, 0.032, 350_000),
        (group_intervals(p), 0.013, 10_000_000),
    ]:
        residual, a = length_rows(p.xy, p.links, group)
        mask = np.asarray(abs(a[:, free]).sum(1)).ravel() > 0
        limit = np.maximum(np.log1p(allowance), np.abs(residual) * 0.992)
        pairs.append((group, mask, limit, weight))
        metric += 0.12 * weight * (a[mask].T @ a[mask])
    metric += margin.metric(cfg.feed) + rim.metric(p.xy) * cfg.rimweight
    solver = positive_factor(base + stiffness * (cfg.peak * 0.7) + metric[free][:, free])

    def cost(u, trace=False):
        d = np.zeros_like(p.xy)
        d[ids] = u.reshape(-1, 2)
        q = p.xy + d
        force = base @ u
        v = 0.5 * (u @ force)
        deriv = np.zeros_like(d)
        for group, mask, limit, weight in pairs:
            residual, a = length_rows(q, p.links, group)
            excess = (residual - np.clip(residual, -limit, limit))[mask]
            v += 0.5 * weight * (excess @ excess)
            deriv += weight * (a[mask].T @ excess).reshape(-1, 2)
        s, g = rim.cost(q)
        v += s * cfg.rimweight
        deriv += g * cfg.rimweight
        s, g = margin.cost(d.ravel(), cfg.feed)
        v += s
        deriv += g.reshape(-1, 2)
        for term in terms:
            s, local, g = term(d, trace)
            v += s
            deriv[local] += g
        return v, force + deriv[ids].ravel()

    q = descent(p, cfg, ids, cost, solver, clip=1.9)
    jacobian(q, p.tri)
    result = p.store(out, q, vars(cfg).copy(), p.block["header"]["id"])
    fixed = region == 0
    require(np.array_equal(p.xy[fixed], Paper(result).xy[fixed]), "change above ankle region")

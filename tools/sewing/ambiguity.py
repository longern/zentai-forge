"""Bound ambiguity of seam hypotheses before mandrel fitting.

This independent linear program intentionally DROPS all artwork anchors,
whilst retaining the minimum sewing intervals and the same allowed station
ranges. Thus a positive lower bound proves infeasibility for the smaller
set with marks too. The converse is not true. Bound arc-station uncertainty,
not arbitrary redrawings or errors of the input photo.
"""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from accept import write
from pattern import contours, controls, intervals, pinned_controls
from verify import near, require


def minimax(A, b, radii):
    """Minimise the maximum signed constraint residual over a box.

    Check both a primal feasible point and an explicit convex combination
    of rows. The latter is a lower bound even if an optimizer reports an
    incorrect status for an infeasible system.
    """
    m, n = A.shape
    require(b.shape == (m,) and radii.shape == (n,) and np.all(radii >= 0), "constraint dimensions")
    res = linprog(
        np.r_[np.zeros(n), 1],
        A_ub=np.c_[A, -np.ones(m)],
        b_ub=b,
        bounds=[(-x, x) for x in radii] + [(None, None)],
        method="highs",
    )
    require(res.success, "linear program failed")
    x = res.x[:-1]
    require(np.all(np.abs(x) <= radii + 1e-7), "outside knot bounds")
    upper = np.max(A @ x - b)
    witness = np.maximum(0.0, -res.ineqlin.marginals)
    require(witness.sum() > 0, "empty certificate")
    witness /= witness.sum()
    lower = -witness @ b - np.abs(witness @ A) @ radii
    near(upper, lower, "inconsistent primal and dual", 1e-6)
    return x, upper, lower, witness


def model(q, h, flags):
    params = controls(q, h)
    params["ec"] = [params["hd0"][0], 80]
    params.update(pinned_controls(q, h))
    keys = list(params)
    base = np.array([params[k][0] for k in keys])
    wiggle = np.array([params[k][1] * 2.25 for k in keys])
    tags = [row[0] for row in intervals(q, dict(zip(keys, base)), *flags)]

    def gaps(x):
        spans = intervals(q, dict(zip(keys, base + x)), *flags)
        return np.array([[b - a, d - c] for _, _, a, b, _, c, d, _ in spans])

    g = gaps(np.zeros(len(keys)))
    require(np.min(abs(g)) > 0, "collapsed arc")
    derivative = np.stack([gaps(dx) - g for dx in np.eye(len(keys))], 2) * np.sign(g)[:, :, None]
    g = np.abs(g)
    ng = g.mean(axis=1) * 0.35
    left, right = g.T
    d1, d2 = derivative.transpose(1, 0, 2)

    def problem(limit):
        return (
            np.vstack([d1 - (1 + limit) * d2, d2 - (1 + limit) * d1, -d1, -d2]),
            np.r_[(1 + limit) * right - left, (1 + limit) * left - right, left - ng, right - ng],
        )

    rows = [(piece, label) for label in ("A-long", "B-long", "A-short", "B-short") for piece in tags]
    return keys, wiggle, problem, rows


def bound(q, h, flags):
    keys, wiggle, problem, rows = model(q, h, flags)
    out = []
    for allowance in (0, 2, 5):
        # Vary every pinned arc station. Origins built into the path
        # remain fixed, and already free stations keep their ranges.
        radii = np.where(wiggle > 0, wiggle, allowance)
        p, r, lower, witness = minimax(*problem(0.15), radii)
        l, u = 0.0, 2.0
        require(minimax(*problem(u), radii)[1] <= 1e-6, "no upper bracket")
        for _ in range(18):
            mid = (u + l) * 0.5
            if minimax(*problem(mid), radii)[1] > 1e-7:
                l = mid
            else:
                u = mid
        out.append(
            dict(
                allowancePx=allowance,
                relaxedMinFeedInterval=[l, u],
                excluded=bool(lower > 1e-6),
                maxResidualPx=float(r),
                lowerBoundPx=float(lower),
                dual=[
                    dict(seam=rows[i][0], rule=rows[i][1], weight=float(witness[i]))
                    for i in np.flatnonzero(witness > 1e-12)
                ],
                stationOffsetsPx=dict(zip(keys, p.tolist())),
            )
        )
    return dict(flags=list(flags), bounds=out)


def analyse(traces):
    q, h = contours(traces)
    options = [bound(q, h, flags) for flags in product((0, 1), repeat=3)]
    return dict(
        components=["headDart", "waistDart", "heelFold"],
        options=options,
        feedScreen=0.15,
        minimumArcFraction=0.35,
        includesArtwork=False,
        shapeVerified=False,
        originalManufacturerConfirmed=False,
        productionReady=False,
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("traces", type=Path, help="polylines.json from prepare.mjs")
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    result = analyse(args.traces)
    write(args.out, result)
    for row in result["options"]:
        print(
            row["flags"],
            "min feed %, 0/2/5 px",
            *[round(x["relaxedMinFeedInterval"][1] * 100, 3) for x in row["bounds"]],
        )

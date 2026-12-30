"""Necessary rim-length tests for three pairs without obvious fingers.

Keep the traced M, A, C arcs and their cut order. Drop the control points,
self-seams, artwork and notch positions of B, D and E. Each possible role
can use *any* portion of its proposed boundary. This relaxation can rule
out an assignment, not establish the original tailoring.
"""

from argparse import ArgumentParser
from itertools import permutations
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from accept import write
from ambiguity import minimax
from pattern import contours, controls, intervals, pinned_controls
from verify import require, near, norm, xyz


def budget(c, A, b, width):
    """Return matching upper and certified lower bounds for min c.x."""
    res = linprog(c, A_ub=A, b_ub=b, bounds=[(-r, r) for r in width], method="highs")
    require(res.success, "known pieces have no common solution")
    x = res.x
    require(
        np.max(A @ x - b) <= 1.0e-6 and np.max(abs(x) - width) < 1.0e-6, "invalid rim-length solution"
    )
    weights = np.maximum(0, -res.ineqlin.marginals)
    lower = -weights @ b - abs(c + weights @ A) @ width
    near(c @ x, lower, "invalid rim-length certificate", 1.0e-6)
    return float(lower), x, weights


def anchor(trial):
    p = trial["paper"]
    r = trial["report"]
    require(not r["customBody"] and r["mode"] == "reference", "expected raw reference trial")
    limits = r["thresholds"]
    near(
        [limits[k] for k in ("extensionMax", "travelMaxMm", "feedMax")],
        [0.50, 15, 0.15],
        "changed screens",
    )
    w = np.asarray(p["paperToSewn"])
    seams = {i["key"]: w[np.asarray(i["pairedPaperIds"]).reshape(-1, 2)[:, 0]] for i in p["seams"]}
    ends = seams["spine"][[0, -1]]
    # Both sites are also on M. Fix only the separation of their initial
    # registrations. Allow independent travel of either end.
    require(
        ends[0] == seams["seat"][0] and ends[1] == seams["crown-L"][0] == seams["crown-R"][0],
        "expected rear seam between the crown and seat",
    )
    raw = xyz(trial["contact"], "placedXYZ")[ends]
    separation = float(norm(raw[0] - raw[1]))
    required = max(0, separation - 2 * limits["travelMaxMm"]) / (1 + limits["extensionMax"])
    scale = r["mmPerPixel"]
    return dict(
        sites=ends.tolist(),
        initialMm=raw.tolist(),
        separationMm=separation,
        endpointTravelMm=limits["travelMaxMm"],
        peakAllowed=limits["extensionMax"],
        minUnstretchedMm=required,
        mmPerPixel=scale,
        minArcPx=required / scale,
    )


def make_problem(curves, hand):
    params = controls(curves, hand)
    params["ec"] = (params["hd0"][0], 80.0)
    params.update(pinned_controls(curves, hand))
    keys = list(params)
    base = np.array([a for a, _ in params.values()])
    widths = np.array([z * 2.25 for _, z in params.values()])

    def spans(d):
        raw = intervals(curves, dict(zip(keys, base + d)))
        return np.asarray([(b - a, f - e) for _, _, a, b, _, e, f, _ in raw])

    tags = intervals(curves, dict(zip(keys, base)))
    known = "MAC"
    held = np.array([[l in known, r in known] for _, l, _, _, r, _, _, _ in tags])
    g = spans(np.zeros_like(base))
    J = np.stack([spans(d) - g for d in np.eye(len(base))], axis=2) * np.sign(g)[:, :, None]
    return keys, widths, tags, held, np.abs(g), J


def demands(curves, hand, rear, allowance, ratio=1.15):
    keys, widths, tags, held, v, J = make_problem(curves, hand)
    w = np.where(widths > 0, widths, allowance)
    keep = held.all(1)
    a, c = v[keep].T
    g, h = J[keep].transpose(1, 0, 2)
    # Require only non-negative intervals, including those ending on a
    # different, currently unknown piece. Length matching on the fixed
    # pieces, including A/C fingers, is invariant to uniform enlargement.
    A = np.vstack([g - ratio * h, h - ratio * g, -J[held]])
    b = np.r_[ratio * c - a, ratio * a - c, v[held]]
    result = {}
    for role, link in (("back", "E"), ("sole", "B"), ("thumb", "D")):
        select = np.array([[r == link, l == link] for _, l, _, _, r, _, _, _ in tags]) & held
        low, p, dual = budget(J[select].sum(0), A, b, w)
        edge = float((low + v[select].sum()) / ratio)
        # Include a straight-line lower bound for a continuous centre-back
        # seam. No self-closure is charged against the other two pieces.
        share = rear["minArcPx"] if role == "back" else 0.0
        result[role] = dict(
            mates=[row[0] for row, use in zip(tags, select) if use.any()],
            externalMinPx=edge,
            selfMinPx=share,
            requiredPx=edge + share,
            dual=dual.tolist(),
            stationOffsetsPx={
                k: float(x) for k, x, use in zip(keys, p, np.any(J[held] != 0, axis=0)) if use
            },
        )
    tests = []
    for back, sole, thumb in permutations("BDE"):
        assign = dict(back=back, sole=sole, thumb=thumb)
        margin = {r: float(curves[code].L - result[r]["requiredPx"]) for r, code in assign.items()}
        tests.append(
            dict(
                assignment=assign,
                reservePx=margin,
                excluded=[r for r, d in margin.items() if d < -1.0e-6],
            )
        )
    return dict(
        allowancePx=allowance,
        minima=result,
        assignments=tests,
        remaining=[row["assignment"] for row in tests if not row["excluded"]],
    )


def palm(curves, hand, allowance, reverse):
    keys, widths, tags, held, v, J = make_problem(curves, hand)
    w = np.where(widths > 0, widths, allowance)
    idx = np.array([i for i, t in enumerate(tags) if t[0].startswith("finger")])
    require(len(idx) == 8, "eight mirrored edges required")
    if reverse:
        v[idx, 1] = v[idx[::-1], 1]
        J[idx, 1] = J[idx[::-1], 1]
    # Test the four A-C finger rows in isolation. This keeps their
    # adjacent tip and web order, allowing the endpoints to slide.
    a, c = v[idx].T
    g, h = J[idx].transpose(1, 0, 2)

    def test(ratio):
        return minimax(
            np.vstack([g - ratio * h, h - ratio * g, -g, -h]),
            np.r_[ratio * c - a, ratio * a - c, a, c],
            w,
        )

    _, _, cert, _ = test(1.15)
    lo, hi = 0.0, 3.0
    require(test(1 + hi)[1] < 1.0e-6, "finger bracket not found")
    for _ in range(18):
        mid = (lo + hi) * 0.5
        if test(1 + mid)[2] > 1.0e-7:
            lo = mid
        else:
            hi = mid
    return dict(
        reversed=reverse,
        minWorstFeedInterval=[lo, hi],
        excluded=bool(cert > 1.0e-6),
        certifiedResidualPx=float(cert),
    )


def analyse(traces, trial):
    q, hand = contours(traces)
    rear = anchor(trial)
    cases = []
    for a in (0.0, 2.0, 5.0, 12.0):
        item = demands(q, hand, rear, a)
        item["fingers"] = [palm(q, hand, a, v) for v in (False, True)]
        cases.append(item)
    return dict(
        perimeterPx={code: float(q[code].L) for code in "BDE"},
        rear=rear,
        tests=cases,
        fixedRoles=["M", "A", "C"],
        lengthTolerance=0.15,
        arbitraryRedrawingsTested=False,
        originalConfirmed=False,
        usedArtwork=False,
        productionReady=False,
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("traces", type=Path)
    cli.add_argument("trial", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    result = analyse(args.traces, json.loads(args.trial.read_text()))
    write(args.out, result)
    for row in result["tests"]:
        print(
            row["allowancePx"],
            row["remaining"],
            [round(x["minWorstFeedInterval"][1] * 100, 2) for x in row["fingers"]],
        )

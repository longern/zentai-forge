"""Screen whether a *common* planar affine change can fix the inferred net.

A fixed intersection track in a material chart has edge vectors d. For a
global linear map T, its length is sum ||T d||. Up to a positive constant
this is the integral over unit directions u of sum |d dot (T^T u)|. Hence
all possible length vectors lie in the positive cone of directional
projections. Those projections are linear between normals of consecutive
edges, so the rays through the normals suffice. This is a relaxation:
an exclusion is conclusive on the tracks; inclusion proves no fit.

Use both a primal point and a directly checked separating functional. The
latter can also cover independent choices or mixtures of the *observed*
tracks. Neither certificate extends to a new contact or an unseen fold.
"""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from accept import write
from verify import index, near, norm, require, section_segments, xyz


def directions(tracks):
    v = np.vstack([p for example in tracks for p in example])
    d = norm(v)
    require(np.isfinite(d).all() and np.max(d) > 0, "invalid material vector")
    h = v[d > 0][:, ::-1] * [1.0, -1.0] / d[d > 0, None]
    # Include coordinate axes, even for strips parallel to a single direction.
    return np.vstack([h, np.eye(2)])


def projections(tracks, rays):
    """Rows for each trial and ring, columns for each generator."""
    return np.stack([[np.abs(v @ rays.T).sum(0) for v in example] for example in tracks])


def certificate(tracks, worn, minimum=0.05, maximum=0.18):
    worn = np.asarray(worn)
    require(
        0 <= minimum < maximum and worn.shape == (len(tracks), len(tracks[0])) and (worn > 0).all(),
        "invalid contour ranges",
    )
    low = worn.min(0) / (1 + maximum)
    high = worn.max(0) / (1 + minimum)
    rays = directions(tracks)
    P = projections(tracks, rays)
    top = P.max(0)
    bottom = P.min(0)
    n = len(low)
    require(np.min(bottom.sum(0)) > 1.0e-8, "all rings collapse in a common direction")
    # Relaxed primal. Independent envelopes permit a wider choice than
    # a single map or even a single track per ring.
    m = top.shape[1]
    A = np.vstack([-top, bottom])
    res = linprog(
        np.r_[np.zeros(m), 1.0],
        A_ub=np.c_[A, -np.ones(2 * n)],
        b_ub=np.r_[-low, high],
        method="highs",
    )
    require(res.success, "could not compute a width bound")
    a = np.maximum(res.x[:-1], 0.0)
    upper = float(max(0.0, np.max(low - top @ a), np.max(bottom @ a - high)))
    # Solve the dual and check the returned weights independently of
    # solver status and tolerance. The norm-one normalization converts
    # a separation of linear functionals to a lower bound in mm.
    q = linprog(
        np.r_[-low, high],
        A_ub=np.vstack([-A.T, np.ones(2 * n)]),
        b_ub=np.r_[np.zeros(m), 1.0],
        method="highs",
    )
    require(q.success, "could not compute the width witness")
    w = q.x[:n] - q.x[n:]

    def worst(weight):
        return np.maximum(weight, 0.0) @ top + np.minimum(weight, 0.0) @ bottom

    if np.any(w):
        correction = max(0.0, float(np.max(worst(w) / bottom.sum(0)))) + 1.0e-10
        w -= correction
        w /= np.abs(w).sum()
    require(
        np.max(worst(w)) <= 1.0e-8 and np.abs(w).sum() <= 1.0 + 1.0e-10,
        "invalid separating functional",
    )
    lower = float(max(0.0, np.maximum(w, 0.0) @ low + np.minimum(w, 0.0) @ high))
    near(upper, lower, "width certificate disagrees with relaxed optimum", 2.0e-5)
    pairs = []
    for i in range(n):
        for j in range(n):
            if i == j or bottom[j].min() <= 1.0e-10:
                continue
            ratios = top[i] / bottom[j]
            p = int(ratios.argmax())
            ratio = float(ratios[p])
            pairs.append(
                dict(
                    numerator=i,
                    denominator=j,
                    highestProjectionRatio=ratio,
                    lowestTargetRatio=low[i] / high[j],
                    direction=rays[p].tolist(),
                    errorLowerMm=float(max(0.0, (low[i] - ratio * high[j]) / (1.0 + ratio))),
                )
            )
    require(len(pairs) > 0, "need two non-collinear tracks")
    largest = max(pairs, key=lambda r: r["errorLowerMm"])
    require(largest["errorLowerMm"] <= upper + 2.0e-5, "inconsistent pair bound")
    return dict(
        relaxedErrorLowerMm=lower,
        relaxedErrorUpperMm=upper,
        excluded=lower > 1.0e-4,
        weights=w.tolist(),
        maxWeightedProjection=float(worst(w).max()),
        minTargetMm=low.tolist(),
        maxTargetMm=high.tolist(),
        rays=len(rays),
        pair=largest,
        chestToHip=next(
            (r for r in pairs if r["numerator"] == 0 and r["denominator"] == n - 1), None
        ),
        relaxedPoint=[[float(a[i]), *rays[i].tolist()] for i in np.flatnonzero(a > 0)],
    )


def paths(trial):
    p = trial["paper"]
    r = trial["report"]
    pos = xyz(trial["closed"], "xyz")
    raw = np.array(p["referencePx"]).reshape(-1, 2)
    t = index(trial["closed"])
    ref = index(p)
    keys = []
    worn = []
    tracks = []
    for s in r["rings"]:
        _, x, y = section_segments(pos, t, raw, ref, s["level"])
        v = y[:, 1] - y[:, 0]
        h = norm(x[:, 1] - x[:, 0]).sum()
        near(h, s["worn"], "worn length")
        near(norm(v).sum() * r["mmPerPixel"], s["raw"], "material length")
        tracks.append(v)
        keys.append(s["key"])
        worn.append(h)
    return tracks, worn, keys


def audit(prefixes, compare=False):
    cases = []
    names = None
    tracks = []
    worn = []
    for f in prefixes:
        row = json.loads(Path(str(f) + ".trial.json").read_text())
        v, h, keys = paths(row)
        r = row["report"]
        if names is None:
            names = keys
        require(names == keys and len(keys) == 6, "inconsistent section order")
        require(keys[0] == "chest" and keys[-1] == "hip", "unexpected end sections")
        lo, hi = r["thresholds"]["coreMin"], r["thresholds"]["coreMax"]
        require(lo == 0.05 and hi == 0.18, "changed core limits")
        bound = certificate([v], [h], lo, hi)
        if compare:
            require("originalScaleConflict" in r, "missing directional scale check")
            record = r["originalScaleConflict"]
            pair = bound["pair"]
            require(
                (record is not None) == (pair["errorLowerMm"] > 1.0e-4), "scale conflict disagreement"
            )
            if record is not None:
                i, j = keys.index(record["numerator"]), keys.index(record["denominator"])
                require(i != j, "invalid scale conflict")
                ratio = certificate([[v[i], v[j]]], [[h[i], h[j]]], lo, hi)["chestToHip"]
                for k in ("highestProjectionRatio", "lowestTargetRatio", "errorLowerMm"):
                    near(record[k], ratio[k], "wrong scale conflict " + k)
                near(record["errorLowerMm"], pair["errorLowerMm"], "wrong worst pair")
        cases.append(
            dict(
                name=str(f),
                sheetWidthCm=r["sheetWidthCm"],
                mode=r["mode"],
                backing=r["backingKPaPerMm"],
                closedTrackMm=h,
                **bound,
            )
        )
        tracks.append(v)
        worn.append(h)
    require(names is not None, "missing sections")
    return dict(
        rings=names,
        observations=cases,
        observedEnvelope=certificate(tracks, worn),
        reportsChecked=compare,
        curvatureAndSlipFixed=True,
        unseenTracksExcluded=False,
        productionReady=False,
    )


if __name__ == "__main__":
    arg = ArgumentParser(description=__doc__)
    arg.add_argument("out", type=Path)
    arg.add_argument("--compare-report", action="store_true")
    arg.add_argument("trial", nargs="+", type=Path)
    cmd = arg.parse_args()
    results = audit(cmd.trial, cmd.compare_report)
    write(cmd.out, results)
    for v in results["observations"]:
        print(v["name"], v["relaxedErrorLowerMm"])
    print("Fixed observed track envelope", results["observedEnvelope"]["relaxedErrorLowerMm"])

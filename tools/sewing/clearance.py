"""Bound cloth clearance over the whole triangulated body, by region.

Distance to a set is 1-Lipschitz. At any source triangle, one actual cloth
point gives a simultaneous upper bound at all three vertices and hence
everywhere by convexity. A ball around any query gives a lower bound.
Classify entire subtriangles only when these bounds decide the threshold.
No force, material law or physical fit criterion enters this calculation.
"""

import argparse
import json
import tempfile
from pathlib import Path
import numpy as np
from accept import write
from mapping import zones
from verify import Shell, area, norm, require, xyz, index, build_native


def reach(cells, point):
    return norm(cells - point[:, None, :]).max(1)


def quarter(cells):
    pairs = 0.5 * (cells + np.roll(cells, -1, 1))
    return np.concatenate(
        [np.stack([cells, pairs, np.roll(pairs, 1, 1)], 2).reshape(-1, 3, 3), pairs], axis=0
    )


def children(values):
    return np.r_[np.repeat(values, 3), values]


def enclose(garment, mandrel, group, radius=3.0, tolerance=0.01, extent=0.2, max_depth=12):
    """Adaptive bounds. The midpoint of each interval is not a measurement."""
    require(0 < tolerance < 1 and min(radius, extent) > 0, "invalid resolution controls")
    require(
        len(mandrel) > 0
        and np.array_equal(group.shape, (len(mandrel),))
        and np.issubdtype(group.dtype, np.integer),
        "invalid zone indices",
    )
    n = len(mandrel)
    count = int(group.max() + 1)
    require(len(group) == n and group.min() == 0 and len(np.unique(group)) == count, "missing zones")
    cells = mandrel
    label = group.astype(int, copy=True)
    mass = norm(area(cells))
    require(np.isfinite(cells).all() and mass.min() > 0, "invalid mandrel")
    ids = np.arange(n)

    def reduce(w):
        return np.bincount(label, weights=w, minlength=count)

    total = reduce(mass)
    near = np.zeros(count)
    far = near.copy()
    pending = near.copy()
    held = near.copy()
    worst = np.full(count, -np.inf)
    source = np.zeros((count, 3))
    opposite = source.copy()
    faces = np.zeros(count, int)
    cloth = np.zeros(count, int)
    queries = 0
    eps = 1.0e-6

    def sample(center, pos, fid):
        d = norm(center - pos)
        np.maximum.at(worst, label, d - eps)
        refresh = np.flatnonzero(d - eps == worst[label])
        pick = label[refresh]
        source[pick] = center[refresh]
        opposite[pick] = pos[refresh]
        cloth[pick] = fid[refresh]
        faces[pick] = ids[refresh]
        return d

    # Previously reported vertex maxima remain lower witnesses.
    unique, where = np.unique(cells.reshape(-1, 3), axis=0, return_inverse=True)
    fid, pos, _ = garment.nearest(unique)
    queries += len(unique)
    for k, j in enumerate(where.reshape(-1, 3).T):
        sample(cells[:, k], pos[j], fid[j])
    for depth in range(max_depth + 1):
        if not len(cells):
            break
        require(len(cells) < 3_000_000, "clearance budget exceeded, no result")
        center = cells.mean(1)
        fid, pos, _ = garment.nearest(center)
        queries += len(pos)
        r = reach(cells, center)
        d = sample(center, pos, fid)
        upper = reach(cells, pos) + eps
        lower = d - r - eps
        # Move a second query away from the nearest surface. On nearly
        # parallel patches the resulting larger inscribed ball often
        # certifies the whole triangle even when the centre ball cannot.
        outside = (mass > 0) & (lower <= radius) & (d > radius)
        if outside.any():
            s = d[outside]
            offset = np.maximum(2 * r[outside], 4 * radius)
            probe = center[outside] + (center[outside] - pos[outside]) * (offset / s)[:, None]
            actual = garment.nearest(probe)[1]
            queries += len(actual)
            lower[outside] = np.maximum(
                lower[outside], norm(actual - probe) - reach(cells[outside], probe) - eps
            )
        require((lower <= upper).all(), "invalid distance bounds")
        yes = upper <= radius
        no = lower > radius
        near += reduce(mass * yes)
        far += reduce(mass * no)
        uncertain = ~(yes | no)
        keep = uncertain & (mass > 0) & ((reduce(mass * uncertain) > total * tolerance)[label])
        pending += reduce(mass * (uncertain & ~keep))
        by_max = upper > worst[label] + extent
        np.maximum.at(held, label[~by_max], upper[~by_max])
        pick = by_max | keep
        if not pick.any():
            break
        require(depth < max_depth, "clearance accuracy not attained")
        cells = quarter(cells[pick])
        mass = children(mass[pick] * keep[pick] * 0.25)
        ids = children(ids[pick])
        label = children(label[pick])
    require(np.allclose(near + far + pending, total, rtol=1e-9, atol=1e-8), "lost body area")
    require(np.all((held >= worst) & (held - worst <= extent + 1.0e-8)), "invalid clearance maximum")
    require(np.all(pending <= total * tolerance + 1e-8), "area budget exceeded")

    def stats(i):
        j = np.asarray(i).reshape(-1)
        q = total[j].sum()
        m = j[worst[j].argmax()]
        return dict(
            areaMm2=float(q),
            nearLower=float(min(1.0, near[j].sum() / q)),
            nearUpper=float(min(1.0, (near[j] + pending[j]).sum() / q)),
            maxLowerMm=float(max(0.0, worst[m])),
            maxUpperMm=float(held[j].max()),
            witness=dict(
                zone=int(m),
                bodyFace=int(faces[m]),
                bodyXYZmm=source[m].tolist(),
                clothFace=int(cloth[m]),
                clothXYZmm=opposite[m].tolist(),
            ),
        )

    return dict(
        radiusMm=radius,
        maxBracketMm=extent,
        areaBracket=tolerance,
        guardMm=eps,
        queries=queries,
        depth=depth,
        whole=stats(np.arange(count)),
        groups=[stats(i) for i in range(count)],
    )


def measure(prefix, model, lib, tol=0.01):
    data = json.loads(Path(str(prefix) + ".trial.json").read_text())
    c = data["contact"]
    x = xyz(c, "bodyXYZ")
    t = index(c, "bodyIndex")
    ref = np.fromfile(model / "default.body", "<f4").astype(float) * 1000
    tri = np.fromfile(model / "tri.raw", "<u4")
    require(
        np.array_equal(ref, x.ravel()) and np.array_equal(tri, t.ravel()),
        "zone labels are for another body",
    )
    labels = np.fromfile(model / "zones.raw", np.uint8).astype(int)
    layer = data["closed"]
    body = Shell(lib, x, t)
    coat = Shell(lib, xyz(layer, "xyz"), index(layer))
    require(len(labels) == len(t) and labels.max() + 1 == len(zones), "zone count")
    r = enclose(coat, body.x[t], labels, tolerance=tol)
    report = data["report"]
    require(
        r["whole"]["maxLowerMm"] + 2.0e-5 >= report["coverage"]["max"],
        "node gap exceeds lower witness",
    )
    p = data["paper"]
    for row in [r["whole"], *r["groups"]]:
        w = row["witness"]
        k = w["clothFace"]
        w["panel"] = p["panels"][p["panelPerFace"][k]]
        distance = norm(np.array(w["bodyXYZmm"]) - w["clothXYZmm"])
        require(
            np.isclose(distance, row["maxLowerMm"] + r["guardMm"], rtol=0, atol=2.0e-6),
            "changed witness",
        )
    r.update(
        groups=dict(zip(zones, r["groups"], strict=True)),
        template=report["template"],
        backing=report["backingKPaPerMm"],
        nodal=report["coverage"],
        pressureVerified=False,
        productionReady=False,
    )
    write(Path(str(prefix) + ".clearance.json"), r)
    print(
        prefix,
        r["depth"],
        r["queries"],
        [
            (
                k,
                round(row["nearLower"], 3),
                round(row["nearUpper"], 3),
                round(row["maxLowerMm"], 2),
                round(row["maxUpperMm"], 2),
            )
            for k, row in [("whole", r["whole"]), *r["groups"].items()]
        ],
        flush=True,
    )
    return r


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prefix", type=Path, nargs="+")
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--tolerance", type=float, default=0.01)
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        lib = build_native(folder)
        for prefix in args.prefix:
            measure(prefix, args.model, lib, args.tolerance)

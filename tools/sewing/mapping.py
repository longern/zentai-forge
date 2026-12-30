"""Audit paper-to-shell and shell-to-mandrel correspondences in millimetres.

Takes a trial prefix, with no .trial.json suffix. Optional --model is
the folder prepared by prepare.mjs for the *same* body (labels only).
Never transfer template zone labels blindly to a different body.
"""

import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from verify import Shell, build_native, norm, require
from envelope import measure

zones = [
    "头面",
    "颈部",
    "胸背",
    "腰腹",
    "臀裆",
    "上臂",
    "前臂",
    "腕部",
    "手与指",
    "大腿",
    "膝部",
    "小腿",
    "踝部",
    "足部",
]


def boundary_diff(raw, net, faces, step=0.5):
    """Symmetric, point-to-segment shape difference, independent of station IDs.

    Sample from both perimeters. As distance to a fixed set is 1-Lipschitz,
    the maximum lies between the sampled maximum and that value + step/2.
    """
    index = faces.ravel()
    nxt = np.roll(faces, -1, axis=1).ravel()
    n = len(net)
    rim = ~np.isin(index * n + nxt, nxt * n + index)
    a, b = index[rim], nxt[rim]

    def directed(x, y):
        d = x[b] - x[a]
        length = norm(d)
        count = np.ceil(length / step).astype(int)
        require(np.min(count) > 0, "zero rim interval")
        starts = np.cumsum(count) - count
        owner = np.repeat(np.arange(len(a)), count)
        t = (np.arange(len(owner)) - starts[owner]) / count[owner]
        p = x[a[owner]] + t[:, None] * d[owner]
        q = y[a]
        e = y[b] - q
        l = (e * e).sum(1)
        result = []
        for begin in range(0, len(p), 512):
            u = p[begin : begin + 512, None, 0] - q[None, :, 0]
            v = p[begin : begin + 512, None, 1] - q[None, :, 1]
            w = np.clip((e[:, 0] * u + e[:, 1] * v) / l, 0.0, 1.0)
            result.append(np.sqrt(np.min((u - w * e[:, 0]) ** 2 + (v - w * e[:, 1]) ** 2, 1)))
        return np.concatenate(result), length[owner] / count[owner], float(length.sum())

    rv, rw, rlen = directed(raw, net)
    av, aw, alen = directed(net, raw)
    d = np.r_[rv, av]
    w = np.r_[rw, aw]
    order = np.argsort(d)

    def quantile(f):
        return float(d[order[np.searchsorted(w[order].cumsum(), f * w.sum())]])

    return dict(
        rawPerimeterMm=rlen,
        netPerimeterMm=alen,
        stepMm=step,
        medianMm=quantile(0.5),
        p95Mm=quantile(0.95),
        maxLowerMm=float(d.max()),
        maxUpperMm=float(d.max() + step / 2),
    )


def matrices(trial, lib, model=None):
    p = trial["paper"]
    body = trial["contact"]
    m = np.asarray(p["paperToSewn"])
    net = np.asarray(p["xy"]).reshape(-1, 2)
    px = np.asarray(p["referencePx"]).reshape(-1, 2)
    ct = np.asarray(trial["closed"]["index"]).reshape(-1, 3)
    pt = np.asarray(p["index"]).reshape(-1, 3)
    require(np.array_equal(m[pt], ct), "paper indices do not address sewn triangles")
    shell = np.asarray(trial["closed"]["xyz"]).reshape(-1, 3)
    lips = np.asarray(trial["open"]["xyz"]).reshape(-1, 3)
    x = np.array(body["bodyXYZ"]).reshape(-1, 3)
    t = np.array(body["bodyIndex"]).reshape(-1, 3)
    groups = None
    if model:
        orig = np.fromfile(model / "default.body", "<f4").astype(float) * 1000
        faces = np.fromfile(model / "tri.raw", "<u4")
        require(
            np.array_equal(orig, x.ravel()) and np.array_equal(faces, t.ravel()),
            "zone labels are for another mandrel",
        )
        groups = np.fromfile(model / "zones.raw", np.uint8)
        require(len(t) == len(groups) and groups.max() < len(zones), "invalid region data")

    # Each needle station uses one *solved* vertex and the two original
    # material addresses. Project the same position onto the closest
    # mandrel triangle; this can differ from the initial registration.
    mandrel = Shell(lib, x, t)
    ids, nearest, weights = mandrel.nearest(shell)
    back = np.einsum("ijk,ij->ik", x[t[ids]], weights)
    project_error = float(norm(back - nearest).max())
    require(project_error < 1e-7, "body projection drift")
    role = np.asarray(p["panelPerFace"])
    panels = []
    raw = px * trial["report"]["mmPerPixel"]
    for index, part in enumerate(p["panels"]):
        use = np.flatnonzero(role == index)
        uv = net[pt[use]]
        area = -np.linalg.det(uv[:, 1:] - uv[:, :1]) * 0.5
        require((area > 0).all(), "invalid panel")
        region = {}
        if groups is not None:
            mid = mandrel.nearest(shell[ct[use]].mean(1))[0]
            hist = np.bincount(groups[mid], weights=area, minlength=len(zones)) / area.sum()
            region = {zones[k]: float(hist[k]) for k in np.argsort(-hist) if hist[k] > 0}
        src = raw[pt[use]]
        raw_area = -np.linalg.det(src[:, 1:] - src[:, :1]) * 0.5
        require((raw_area > 0).all(), "invalid source panel")
        panels.append(
            dict(
                name=part,
                areaMm2=float(area.sum()),
                regionShares=region,
                rawAreaMm2=float(raw_area.sum()),
                areaChange=float(area.sum() / raw_area.sum() - 1),
                boundaryDistance=boundary_diff(raw, net, pt[use]),
            )
        )
    runs = trial["report"]["seams"]["runs"]
    require(len(runs) == len(p["seams"]), "incomplete seam report")
    stations = []
    edges = []
    summary = []
    for seq, (entry, run) in enumerate(zip(p["seams"], runs), 1):
        key = entry["key"]
        require(key == run["key"], "run order")
        row = np.asarray(entry["pairedPaperIds"]).reshape(-1, 2)
        a, b = row.T
        u = m[a]
        require(np.array_equal(u, m[b]), "addresses not sewn together")
        cloth = np.r_[0, norm(np.diff(shell[u], axis=0)).cumsum()]
        steps = norm(np.diff(net[row], axis=0))
        opening = norm(lips[a] - lips[b])
        sample = mandrel.nearest((shell[u[1:]] + shell[u[:-1]]) * 0.5)[0]
        labels = [] if groups is None else [zones[i] for i in groups[sample]]
        summary.append(
            dict(
                no=seq,
                name=entry["name"],
                **run,
                regionPath=[v for j, v in enumerate(labels) if j == 0 or v != labels[j - 1]],
                maxDistanceToMandrelMm=float(norm(shell[u] - nearest[u]).max()),
            )
        )
        for j, (l, r) in enumerate(row.tolist()):
            vertex = u[j]
            pre = [seq, key, entry["name"], run["a"], run["b"], j]
            stations.append(
                [
                    *pre,
                    cloth[j],
                    l,
                    r,
                    *px[l],
                    *px[r],
                    *net[l],
                    *net[r],
                    opening[j],
                    vertex,
                    *shell[vertex],
                    ids[vertex],
                    *weights[vertex],
                    *nearest[vertex],
                    norm(shell[vertex] - nearest[vertex]),
                    zones[groups[ids[vertex]]] if groups is not None else "",
                ]
            )
            if j < len(steps):
                d, e = steps[j]
                edges.append(
                    [
                        *pre,
                        l,
                        int(a[j + 1]),
                        r,
                        int(b[j + 1]),
                        vertex,
                        u[j + 1],
                        d,
                        e,
                        max(d, e) / min(d, e) - 1,
                        cloth[j + 1] - cloth[j],
                        max(opening[j], opening[j + 1]),
                        labels[j] if labels else "",
                    ]
                )
    require(len(edges) == trial["report"]["topology"]["joinedEdges"], "edge count")
    node = trial["report"]["load"]["hotspot"]["node"]
    at = np.flatnonzero(m == node)
    owner = np.empty(len(m), int)
    owner[pt] = role[:, None]
    require(
        len(at) > 0 and np.array_equal(shell[node], trial["report"]["load"]["hotspot"]["positionMm"]),
        "hotspot projection",
    )
    addresses = [
        dict(id=int(i), panel=p["panels"][owner[i]], sourcePx=px[i].tolist(), xyMm=net[i].tolist())
        for i in at
    ]
    spot = dict(
        sewnId=node,
        xyzMm=shell[node].tolist(),
        paper=addresses,
        mandrelFace=int(ids[node]),
        bary=weights[node].tolist(),
        distanceMm=float(norm(nearest[node] - shell[node])),
    )
    return (
        dict(
            projectionMaxErrorMm=project_error,
            panels=panels,
            seams=summary,
            stations=len(stations),
            edges=len(edges),
            hotspot=spot,
            sheet=measure(
                p,
                trial["report"]["mmPerPixel"],
                shell,
                [zones[i] for i in groups[ids]] if groups is not None else None,
            ),
            productionReady=False,
        ),
        stations,
        edges,
    )


def generate(prefix, model=None):
    data = json.loads(Path(prefix + ".trial.json").read_text())
    with TemporaryDirectory() as tmp:
        report, stations, edges = matrices(data, build_native(tmp), model)
    Path(prefix + ".map.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    )
    key = ["seam", "key", "name", "piece_a", "piece_b", "ordinal_0"]
    for file, head, rows in [
        (
            "stations",
            [
                "arc_mm",
                "a_id",
                "b_id",
                "a_px",
                "a_py",
                "b_px",
                "b_py",
                "ax_mm",
                "ay_mm",
                "bx_mm",
                "by_mm",
                "gap_before_weld_mm",
                "sewn_id",
                "x_mm",
                "y_mm",
                "z_mm",
                "mandrel_face",
                "w0",
                "w1",
                "w2",
                "body_x_mm",
                "body_y_mm",
                "body_z_mm",
                "distance_mm",
                "region",
            ],
            stations,
        ),
        (
            "edges",
            [
                "a0",
                "a1",
                "b0",
                "b1",
                "sewn0",
                "sewn1",
                "a_mm",
                "b_mm",
                "feed_ratio",
                "sewn_mm",
                "max_gap_mm",
                "region",
            ],
            edges,
        ),
    ]:
        with open(prefix + "." + file + ".csv", "w", encoding="utf-8-sig", newline="") as stream:
            w = csv.writer(stream)
            w.writerow(key + head)
            w.writerows(rows)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prefix", nargs="+")
    cli.add_argument("--model", type=Path)
    args = cli.parse_args()
    for k in args.prefix:
        r = generate(k, args.model)
        print(k, r["stations"], r["edges"], r["projectionMaxErrorMm"])

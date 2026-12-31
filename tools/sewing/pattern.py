"""Reference block. Coordinates in source pixels. Positive paths may run either way on paper.
For each pair we orient both curves in the sewing direction, not face-winding order.
"""

import itertools
import json
from pathlib import Path

import numpy as np
from matplotlib.path import Path as Polygon
from scipy.optimize import LinearConstraint, lsq_linear, minimize
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay, cKDTree


def norm(a):
    return np.linalg.norm(a, axis=-1)


def join(*lines):
    return np.vstack(lines)


def bez(xy):
    a, b, c, d = np.array(xy, float)
    steps = int(np.ceil(norm(np.diff(xy, axis=0)).sum()))
    t = np.linspace(0, 1, steps + 1)[:, None]
    return a * (1 - t) ** 3 + 3 * b * t * (1 - t) ** 2 + 3 * c * t * t * (1 - t) + d * t**3


class Rim:
    def __init__(self, pts):
        pts = np.asarray(pts, float)
        self.pts = pts[np.r_[True, norm(np.diff(pts, axis=0)) > 1e-8]]
        self.s = np.r_[0, norm(np.diff(self.pts, axis=0)).cumsum()]
        self.L = self.s[-1]

    def __call__(self, s):
        if np.min(s) < -1e-6 or np.max(s) > self.L + 1e-6:
            raise ValueError((s, self.L))
        return np.stack([np.interp(s, self.s, x) for x in self.pts.T], axis=-1)

    def pos(self, q):
        a = self.pts[:-1]
        b = np.diff(self.pts, axis=0)
        t = np.clip(((q - a) * b).sum(1) / np.square(b).sum(1), 0, 1)
        i = norm(q - a - b * t[:, None]).argmin()
        return self.s[i] + t[i] * (self.s[i + 1] - self.s[i])

    def corners(self, span=2, angle=22):
        co = self(self.s) - self(np.maximum(self.s - span, 0))
        ci = self(np.minimum(self.s + span, self.L)) - self(self.s)
        k = (co * ci).sum(1) / np.maximum(1e-10, norm(co) * norm(ci))
        ids = np.where((self.s >= span) & (self.s < self.L - span) & (k < np.cos(np.deg2rad(angle))))[
            0
        ]
        return np.array(
            [
                self.s[g[k[g].argmin()]]
                for g in np.split(ids, np.where(np.diff(ids) > 1)[0] + 1)
                if len(g)
            ]
        )


def fingerOutline(tips, webs, left, right, up, base=1.4):
    """Round the marked tips. Open a narrow slit at each interdigital valley."""
    pts = [left]
    for i, p in enumerate(tips):
        x, y = p
        x0 = webs[i - 1][0] + base / 2 if i else left[0]
        x1 = webs[i][0] - base / 2 if i < 3 else right[0]
        # The gap between knuckles is a sewing slit. No extra printed finger panel.
        a = [x0, y - up * 11]
        b = [x1, y - up * 11]
        if not i:
            pts.append(
                bez(
                    [
                        left,
                        [left[0] + np.sign(a[0] - left[0]) * 1, left[1] * 0.60 + a[1] * 0.40],
                        a,
                        a,
                    ]
                )
            )
        else:
            pts.append(a)
        pts.extend(
            [bez([a, [x0, y - up * 4], [x - 5, y], p]), bez([p, [x + 5, y], [x1, y - up * 4], b])]
        )
        if i != 3:
            wx, wy = webs[i]
            pts.extend([[wx - base / 2, wy + up * 2], [wx, wy], [wx + base / 2, wy + up * 2]])
        else:
            pts.append(bez([b, b, [right[0], y * 0.33 + right[1] * 0.67], right]))
    return join(*pts)


def contours(path="polylines.json"):
    raw = json.load(open(path))
    r = {k: {mode: [np.array(line) for line in v] for mode, v in p.items()} for k, p in raw.items()}
    main = r["M"]["visible"]
    inf = r["M"]["inferred"]
    half = join(
        main[0],
        inf[0],
        main[1],
        inf[1],
        main[2],
        inf[2],
        main[3],
        inf[3],
        main[4],
        inf[4],
        main[5],
        inf[5],
        main[6][::-1],
        inf[6],
        inf[7],
    )
    e = r["E"]["visible"]
    back = join(e[2][::-1], e[1][::-1], e[0][::-1])
    a = r["A"]["visible"]
    # Marked web and fingertip extrema are picked directly on the reference strokes.
    tipsA = [z[z[:, 1].argmax()] for z in r["A"]["marks"][3:]]
    tipsC = [z[z[:, 1].argmin()] for z in r["C"]["inferred"]]
    websA = [z[z[:, 1].argmin()] for z in r["A"]["marks"][:3]]
    websC = [z[z[:, 1].argmax()] for z in r["C"]["marks"]]
    A = fingerOutline(tipsA, websA, [135, 598], [215, 600], 1)
    C = fingerOutline(tipsC, websC, [312, 574], [400, 570], -1)
    # Complete unobserved lower palm between the indicated finger rows, inside the print.
    c = join(
        C,
        bez([[400, 570], [400, 606], [384, 613], [381, 631]]),
        bez([[381, 631], [375, 649], [342, 640], [331, 625]]),
        bez([[331, 625], [320, 608], [312, 594], [312, 574]]),
    )
    arm = join(r["A"]["inferred"][0], a[1], A[::-1], a[0][::-1])
    # The two side-seams of the thumb meet at the notch in the visible curve.
    d = r["D"]["visible"][0]
    j = norm(d - [111, 734]).argmin()
    thumb = join(d[j:], d[: j + 1])
    sole = r["B"]["visible"][0]
    j = norm(sole - [361, 394]).argmin()
    bottom = join(sole[j::-1], sole[: j - 1 : -1])
    q = {k: Rim(l) for k, l in zip("MEACDB", [half, back, arm, c, thumb, bottom])}
    return q, (tipsA, websA, tipsC, websC)


def controls(q, hand):
    m, e, a, c, d, b = [q[k] for k in "MEACDB"]
    p = {}

    def hint(name, curve, x, y, err):
        p[name] = [curve.pos([x, y]), err]

    hint("hd0", m, 501, 222, 4)
    hint("head", m, 558, 253, 0)
    hint("hd1", m, 520, 295, 4)
    hint("ms", m, 513, 436, 16)
    hint("mu", m, 445, 521, 6)
    hint("wd0", m, 470, 704, 4)
    hint("waist", m, 423, 790, 0)
    hint("wd1", m, 377, 696, 4)
    hint("mc", m, 301, 725, 6)
    hint("rise", m, 189, 884, 0)
    hint("outside", m, 312, 1265, 19)
    hint("toe", m, 418, 1430, 17)
    hint("inside", m, 498, 1283, 19)
    hint("es", e, 215, 1110, 7)
    hint("eu", e, 217, 1240, 7)
    hint("ew", e, 174, 1389, 5)
    hint("eb", e, 73, 1389, 0)
    # Shoulder centre can cross the short inferred segment. Offset the arm origin to the back.
    hint("cap", a, 178, 148, 10)
    hint("right", a, 291, 229, 6)
    hint("left", a, 70, 230, 6)
    hint("wr", a, 233, 536, 14)
    hint("wl", a, 125, 537, 14)
    hint("ar", a, 215, 575, 9)
    hint("ax", a, 215, 604, 8)
    hint("cx", c, 396, 592, 8)
    hint("cr", c, 378, 636, 9)
    hint("cw", c, 334, 628, 8)
    hint("tx", d, 144, 759, 6)
    hint("ty", d, 78, 759, 6)
    hint("tr", d, 111, 796, 9)
    hint("sole0", b, 361, 394, 0)
    hint("sole1", b, 427, 406, 5)
    hint("heel", b, 393, 402, 5)
    hint("front", b, 375, 183, 10)
    for key, s, pts in zip(("at", "av", "ct", "cv"), (a, a, c, c), hand):
        for j, pt in enumerate(pts):
            hint(key + str(j), s, *pt, 1.5)
    return p


def intervals(q, p, hood=True, waist=True, heel=True):
    M, E, A, C, D, B = [q[k] for k in "MEACDB"]
    z = p
    links = []

    def connect(tag, a, start, end, b, l, r, side="both"):
        links.append((tag, a, start, end, b, l, r, side))

    if hood:
        connect("hoodDart", "M", z["hd0"], z["head"], "M", z["hd1"], z["head"])
        connect("crown", "M", 0, z["hd0"], "E", 0, z["ec"])
        begin = z["hd1"]
    else:
        begin = 0
    connect("neck", "M", begin, z["ms"], "E", z["ec"] if hood else 0, z["es"])
    connect("frontArm", "M", z["ms"], z["mu"], "A", z["cap"], z["right"])
    connect("backArm", "E", z["es"], z["eu"], "A", z["cap"], z["left"] - A.L)
    if waist:
        connect("side", "M", z["mu"], z["wd0"], "E", z["eu"], z["ew"])
        connect("waistDart", "M", z["wd0"], z["waist"], "M", z["wd1"], z["waist"])
        connect("yoke", "M", z["wd1"], z["mc"], "E", z["ew"], z["eb"])
    else:
        connect("side", "M", z["mu"], z["mc"], "E", z["eu"], z["eb"])
    connect("seat", "M", z["mc"], z["rise"], "M", z["mc"], z["rise"], "mid")
    connect("spine", "E", z["eb"], E.L, "E", z["eb"], E.L, "mid")
    connect("sleeve", "A", z["left"], z["wl"], "A", z["right"], z["wr"])
    connect("cuff", "A", z["wr"], z["ar"], "C", z["cw"], z["cr"])
    connect("thumbDorsal", "A", z["ar"], z["ax"], "D", z["tr"], z["tx"])
    connect("thumbVolar", "C", z["cx"], z["cr"], "D", z["ty"], z["tr"])
    connect("thumb", "D", z["tx"], 0, "D", z["ty"], D.L)
    a1 = [z["wl"]]
    c1 = [z["cw"] - C.L]
    for j in range(4):
        a1.append(z["at" + str(j)])
        c1.append(z["ct" + str(j)])
        if j != 3:
            a1.append(z["av" + str(j)])
            c1.append(z["cv" + str(j)])
    a1.append(z["ax"])
    c1.append(z["cx"])
    for i in range(8):
        connect("finger" + str(i), "A", a1[i], a1[i + 1], "C", c1[i], c1[i + 1])
    connect("inseam", "M", z["rise"], z["outside"], "M", M.L, z["inside"])
    # For a non-folded foot the ring may start on either side of the heel centre.
    if heel:
        connect("heel", "B", z["sole1"], z["heel"], "B", B.L, z["heel"])
        start, end = 0, z["sole1"]
    else:
        start, end = z["heel"] - B.L, z["heel"]
    connect("footOuter", "M", z["outside"], z["toe"], "B", start, z["front"])
    connect("footInner", "M", z["toe"], z["inside"], "B", z["front"], end)
    return links


"""Discrete seam alternatives + continuous arc matching with noisy registration."""

MAX_STANDARD_SHIFT = 2.25
MARK_NOISE_PX = 1.25


def mark_noise(tag, noise):
    return noise * (1.5 if tag in ("side", "yoke") else 1.0)


def starting_controls(q, hand, weights):
    spec = controls(q, hand)
    spec["ec"] = [spec["hd0"][0], 80]
    if weights:
        spec.update(weights)
    return spec


def proposals(
    q, hand, observations, flags=(True, True, True), noise=MARK_NOISE_PX,
    ease=0.042, limit=0.15, weights=None,
):
    spec = starting_controls(q, hand, weights)
    source = intervals(q, {k: v[0] for k, v in spec.items()}, *flags)
    signs = {tag: np.sign([b - a, d - c]) for tag, i, a, b, j, c, d, _ in source}
    tags = {e[0]: e for e in source}
    knots = {}
    for no, (key, label, px, py) in enumerate(observations):
        if key not in tags:
            continue
        _, i, a, b, j, c, d, _ = tags[key]
        s, t = q[i].pos(px), q[j].pos(py)
        # Dangling marks are not relabelled onto a different candidate.
        if min(s - min(a, b), max(a, b) - s, t - min(c, d), max(c, d) - t) < 0:
            raise ValueError(("outside", key, s, t))
        err = mark_noise(key, noise)
        p1, p2 = "x" + str(no), "y" + str(no)
        spec[p1] = [s, err]
        spec[p2] = [t, err]
        knots.setdefault(key, []).append((p1, p2))
    for tag, points in knots.items():
        points.sort(key=lambda row: spec[row[0]][0] * signs[tag][0])
    keys = [k for k, v in spec.items() if v[1]]
    std = np.array([spec[k][1] for k in keys])
    base = np.array([spec[k][0] for k in keys])

    def rows(x):
        p = {k: v[0] for k, v in spec.items()}
        p.update(zip(keys, base + x * std))
        return intervals(q, p, *flags), p

    def lengths(x, details=False):
        entries, p = rows(x)
        local = []
        result = []
        for tag, i, a, b, j, c, d, mode in entries:
            points = [(a, c)] + [(p[k], p[l]) for k, l in knots.get(tag, [])] + [(b, d)]
            local.extend(np.diff(points, axis=0) * signs[tag])
            result.append((tag, i, j, np.array(points), mode))
        return result if details else np.array(local)

    empty = np.zeros(len(keys))
    L = lengths(empty)
    mean = L.mean(1)
    if np.min(L) < 1:
        raise ValueError(L)
    scales = ease * mean + 0.28

    def obj(x):
        ll = lengths(x)
        return np.r_[x, (ll[:, 0] - ll[:, 1]) / scales]

    b = obj(empty)
    A = np.stack([obj(v) - b for v in np.eye(len(keys))], 1)
    sol = lsq_linear(A, -b, bounds=(-MAX_STANDARD_SHIFT, MAX_STANDARD_SHIFT))

    def screen(x):
        a, b = lengths(x).T
        return np.r_[(1 + limit) * b - a, (1 + limit) * a - b, a - 0.35 * mean, b - 0.35 * mean]

    x = sol.x
    if screen(x).min() < -1e-7 and limit < 0.5:
        c = screen(empty)
        G = np.stack([screen(v) - c for v in np.eye(len(keys))], 1)
        if (c + abs(G).sum(1) * MAX_STANDARD_SHIFT < -1e-6).any():
            return None

        def val(v):
            e = A @ v + b
            return e @ e, 2 * e @ A

        opt = minimize(
            val,
            x,
            jac=True,
            bounds=[(-MAX_STANDARD_SHIFT, MAX_STANDARD_SHIFT)] * len(x),
            method="SLSQP",
            constraints=LinearConstraint(G, -c, np.inf),
            options={"ftol": 1e-10, "maxiter": 300},
        )
        if screen(opt.x).min() < -1e-6:
            return None
        x = opt.x
    return dict(
        links=lengths(x, True),
        params=rows(x)[1],
        cost=np.sum((A @ x + b) ** 2),
        lens=lengths(x),
        flags=flags,
    )


def candidateTable(q, hand, obs, **kw):
    out = []
    for flags in itertools.product((0, 1), repeat=3):
        ans = proposals(q, hand, obs, flags, **kw)
        raw = proposals(q, hand, obs, flags, limit=100.0, **kw)
        imbalance = lambda a: float((a["lens"].max(1) / a["lens"].min(1)).max() - 1)
        out.append(
            dict(
                flags=flags,
                raw=float(raw["cost"]),
                peak=imbalance(raw),
                feasible=ans is not None,
                cost=float(ans["cost"]) if ans else None,
            )
        )
    return out


def error(q, plan, row):
    tag, label, u, v = row
    tag, i, j, pts, _ = next(link for link in plan["links"] if link[0] == tag)
    a, b = q[i].pos(u), q[j].pos(v)
    return np.interp(a, *(pts if pts[0, 0] < pts[-1, 0] else pts[::-1]).T) - b


names = "A-L A-R B-L B-R C-L C-R D-L D-R E-L E-R M".split()


def dualpaths(q, proposal, h):
    # Fractional common refinement per interval, with extra subdivisions for
    # curved edges. A single fold gets at least two edge segments.
    def edge(k, u):
        return q[k](u if k == "M" else np.mod(u, q[k].L))

    def size(k, p):
        if k == "A":
            return h * np.interp(p[1], [450, 540, 605], [0.82, 0.55, 0.29])
        if k == "M":
            return h * np.interp(p[1], [300, 460, 1130, 1260], [0.68, 0.95, 1.0, 0.51])
        return h * dict(C=0.29, D=0.32, B=0.5, E=0.77)[k]

    def detail(i, j, p0, p1):
        v = np.abs(p1 - p0)
        n = max(4, int(v.max()))
        t = np.linspace(0, 1, n + 1)
        x, y = (p0 + t[:, None] * (p1 - p0)).T
        a = edge(i, x)
        b = edge(j, y)
        density = np.maximum(
            v[0] / np.array([size(i, p) for p in a]), v[1] / np.array([size(j, p) for p in b])
        )
        total = np.r_[0, np.cumsum((density[:-1] + density[1:]) * 0.5 / n)]
        intervals = [0.0, 1.0]
        # Include sharp corners on either side. Keep all samples paired.
        for k, lo, hi in [(i, *[p[0] for p in (p0, p1)]), (j, *[p[1] for p in (p0, p1)])]:
            for z in bends[k]:
                if lo < 0 or hi < 0:
                    if z >= max(lo, hi):
                        z -= q[k].L
                frac = (z - lo) / (hi - lo)
                if (
                    0 < frac < 1
                    and min(
                        abs(np.interp(frac, t, total) - np.interp(g, t, total)) for g in intervals
                    )
                    > 0.26
                ):
                    intervals.append(frac)
        out = []
        intervals.sort()
        for u, w in zip(intervals, intervals[1:]):
            start, stop = np.interp([u, w], t, total)
            count = max(1, int(np.rint(stop - start)))
            out.extend(np.interp(np.linspace(start, stop, count + 1)[:-1], total, t))
        # Restrict the geometric deviation of a straight FEM edge from the
        # underlying CAD curve, including around rounded fingertips.
        for it in range(8):
            changed = False
            new = []
            for u, w in zip(out, out[1:] + [1.0]):
                vals = p0 + np.array([u, (u + w) / 2, w])[:, None] * (p1 - p0)
                aa, bb = edge(i, vals[:, 0]), edge(j, vals[:, 1])
                deviation = max(norm(c[1] - 0.5 * (c[0] + c[2])) for c in (aa, bb))
                new.append(u)
                if deviation > min(0.65, h * 0.07) and (w - u) * v.min() > 2.25:
                    changed = True
                    new.append((u + w) / 2)
            if not changed:
                break
            out = new
        return p0 + np.array(out)[:, None] * (p1 - p0)

    bends = {k: r.corners(angle=30) for k, r in q.items()}
    for tag, i, j, points, mode in proposal["links"]:
        arc = np.vstack([detail(i, j, a, b) for a, b in zip(points, points[1:])] + [points[-1]])
        for side in ["L", "R"] if mode == "both" else ["L"]:

            def ridge(k, s, ss):
                if k == "M":
                    return k, s if ss == "L" else 2 * q[k].L - s
                return k + "-" + ss, s

            yield (
                tag + ("-" + side if mode == "both" else ""),
                ridge(i, arc[:, 0], side),
                ridge(j, arc[:, 1], "R" if mode == "mid" else side),
            )


def winding(v):
    return np.linalg.det(v[..., 1:, :] - v[..., :1, :])


def edgeList(f):
    return np.stack((f, np.roll(f, -1, 1)), axis=2).reshape(-1, 2)


def interior(k, Q, h):
    poly = Polygon(Q)
    tree = cKDTree(Q)

    def fill(step, lo=-1e6, hi=1e6):
        a, b = Q.min(0), Q.max(0)
        yy, xx = np.mgrid[max(a[1], lo) : min(b[1], hi) : step * 0.8660254, a[0] : b[0] : step]
        xx[::2] += step / 2
        P = np.c_[xx.ravel(), yy.ravel()]
        p = P[poly.contains_points(P)]
        if not len(p):
            return p
        s = tree.query(p)[0]
        p = p[s > step * 0.79]
        return p

    if k == "A":
        return np.vstack(
            (
                fill(h * 0.8, hi=510),
                fill(h * 0.51, 510 + h * 0.42, 578),
                fill(h * 0.29, 578 + h * 0.22),
            )
        )
    if k == "M":
        return np.vstack(
            (fill(h * 0.68, hi=430), fill(h, 430 + h * 0.5, 1175), fill(h * 0.51, 1175 + h * 0.39))
        )
    return fill(h * dict(C=0.29, D=0.32, B=0.5, E=0.76)[k])


def triangulate(coords, nb):
    start = np.arange(nb)
    bdy = np.c_[start, np.roll(start, -1)]
    raw = Delaunay(coords).simplices
    # Enforce polygon sides with edge flips, e.g. along narrow glove slits.
    cache = set((a, b) for a, b in edgeList(raw))
    missing = [(a, b) for a, b in bdy if (a, b) not in cache and (b, a) not in cache]

    def ccw(p, q, r):
        a = q - p
        b = r - p
        return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]

    for a, b in missing:
        for do in range(100):
            f = edgeList(raw)
            if np.any((f[:, 0] == a) & (f[:, 1] == b)):
                break
            x, y = coords[a], coords[b]
            p, r = coords[f].transpose(1, 0, 2)
            cross = (ccw(x, y, p) * ccw(x, y, r) < -1e-8) & (ccw(p, r, x) * ccw(p, r, y) < -1e-8)
            assert cross.any(), (a, b, x, y)
            matched = {tuple(f[j]): j for j in np.where(cross)[0]}
            for (u, v), j in matched.items():
                k = matched[v, u]
                w = raw[j // 3, (j + 2) % 3]
                z = raw[k // 3, (k + 2) % 3]
                alt = np.array([[u, z, w], [v, w, z]])
                if (winding(coords[alt]) <= 1e-6).any():
                    continue
                p, r = coords[[w, z]]
                if ccw(x, y, p) * ccw(x, y, r) < -1e-8 and ccw(p, r, x) * ccw(p, r, y) < -1e-8:
                    continue
                raw[[j // 3, k // 3]] = alt
                break
            else:
                raise ValueError(("edge recovery", a, b))
        else:
            raise ValueError("Stuck")
    raw = raw[winding(coords[raw]) > 1e-6]
    f = raw[Polygon(coords[:nb]).contains_points(coords[raw].mean(1))]
    edges, count = np.unique(np.sort(edgeList(f)), axis=0, return_counts=True)
    if {tuple(row) for row in edges[count == 1]} != {tuple(row) for row in np.sort(bdy)}:
        print(
            "diff",
            (t := {tuple(row) for row in edges[count == 1]} ^ {tuple(row) for row in np.sort(bdy)}),
            coords[np.unique(list(t))],
        )
    assert {tuple(row) for row in edges[count == 1]} == {tuple(row) for row in np.sort(bdy)}, (
        "Missing edges"
    )
    assert len(f) == 2 * len(coords) - nb - 2 and count.max() == 2
    return f[:, ::-1]


def geometry(q, plan, h=11, verbose=False):
    paths = list(dualpaths(q, plan, h))
    keys = {k: [] for k in names}

    def key(k, s):
        l = q[k[0]].L * (2 if k == "M" else 1)
        return np.round(s % l, 7) if min(s % l, l - s % l) > 1e-5 else 0.0

    for tag, *uv in paths:
        for k, ar in uv:
            keys[k].extend([key(k, x) for x in ar])
    ends = {}
    rims = {}
    reflected = {}
    for k, values in keys.items():
        vals = np.array(sorted(set(values)))
        r = q[k[0]]
        p = r(np.minimum(vals, 2 * r.L - vals) if k == "M" else vals)
        if k == "M":
            p[vals > r.L, 0] = 1174 - p[vals > r.L, 0]
        if k.endswith("R"):
            p[:, 0] = 1174 - p[:, 0]
        rims[k] = p
        ends[k] = {s: i for i, s in enumerate(vals)}
    # Check original arc coverage before tessellating. A shared vertex does not
    # imply complete one-to-one coverage of the segments.
    counts = {k: np.zeros(len(v), int) for k, v in rims.items()}
    offsets = {}
    points = []
    areas = []
    faces = []
    labels = []
    n = 0
    for k, p in rims.items():
        if k.endswith("R"):
            P, f = reflected[k[0]]
            P = P * [-1, 1] + [1174, 0]
            assert np.allclose(P[: len(p)], p)
            f = f[:, ::-1]
        else:
            P = np.vstack((p, interior(k[0], p, h)))
            f = triangulate(P, len(p))
            reflected[k[0]] = (P, f)
        t = P[f]
        ar = -winding(t) / 2
        if verbose:
            print(k, len(p), len(P), len(f), "area", int(ar.sum()), "min", ar.min().round(3))
        offsets[k] = n
        n += len(P)
        points.append(P)
        areas.extend(ar)
        faces.append(f + offsets[k])
        labels.extend([names.index(k)] * len(f))
    points = np.vstack(points)
    faces = np.vstack(faces)
    labels = np.array(labels)
    seams = []
    for tag, *uv in paths:
        ids = []
        for k, A in uv:
            ar = np.array([ends[k][key(k, s)] for s in A])
            w = len(ends[k])
            if A[-1] < A[0]:
                ar = ar[::-1]
            assert np.all((np.diff(ar) % w) == 1), (tag, k)
            np.add.at(counts[k], ar[:-1], 1)
            ids.append((ar if A[-1] > A[0] else ar[::-1]) + offsets[k])
        seams.append((tag, *ids))
    for k, c in counts.items():
        assert np.all(c == 1), ("coverage", k, np.where(c != 1)[0])
    twins = np.vstack([np.column_stack((a, b)) for _, a, b in seams])
    graph = coo_matrix((np.ones(len(twins)), twins.T), shape=(n, n))
    N, w = connected_components(graph, directed=False)
    # A paper triangulation can reuse the same chord twice after folding.
    # Bisect the *interior* diagonals, retaining every true boundary edge.
    for attempt in range(4):
        T = w[faces]
        ids, deg = np.unique(np.sort(edgeList(T)), axis=0, return_counts=True)
        if deg.max() == 2:
            break
        bad = {tuple(e) for e in ids[deg > 2]}
        arcs, multiplicity = np.unique(np.sort(edgeList(faces)), axis=0, return_counts=True)
        splits = [e for e in arcs[multiplicity == 2] if tuple(sorted(w[e])) in bad]
        for u, v in splits:
            choose = np.flatnonzero((faces == u).any(axis=1) & (faces == v).any(axis=1))
            new = []
            for fi in choose:
                m, n, o = np.roll(faces[fi], -np.flatnonzero(faces[fi] == u)[0])
                if n != v:
                    m, n, o = o, m, n
                faces[fi] = [m, len(points), o]
                new.append([len(points), n, o])
            points = np.vstack((points, (points[u] + points[v]) / 2))
            w = np.append(w, N)
            N += 1
            faces = np.vstack((faces, new))
            labels = np.r_[labels, labels[choose]]
    T = w[faces]
    ids, deg = np.unique(np.sort(edgeList(T)), axis=0, return_counts=True)
    count = len(np.unique(edgeList(T), axis=0))
    if not (deg.min() == deg.max() == 2 and count == len(T) * 3):
        bad = ids[deg != 2]
        for a, b in bad[:5]:
            print(a, b, points[w == a], points[w == b])
        raise ValueError(("Seam topology error", len(bad), len(T) * 3 - count))
    assert N - len(ids) + len(T) == 2 and len(np.unique(T)) == N
    # Check vertex links to rule out two disconnected fans touching at a point.
    adjacent = [{} for _ in range(N)]
    for a, b, c in T:
        adjacent[a][b] = c
        adjacent[b][c] = a
        adjacent[c][a] = b
    for d in adjacent:
        start = next(iter(d))
        j = start
        for _ in range(len(d)):
            j = d.pop(j)
        assert j == start
    return dict(paper=points, faces=faces, weld=w, tri=T, panel=labels, seams=seams)


def save(g, file="net.npz"):
    pairs = []
    titles = []
    ids = []
    for i, (key, a, b) in enumerate(g["seams"]):
        titles.append(key)
        pairs.append(np.c_[a, b])
        ids.extend([i] * len(a))
    np.savez(
        file,
        **{k: v for k, v in g.items() if k != "seams"},
        pairs=np.vstack(pairs),
        titles=titles,
        ids=ids,
    )


def pinned_controls(q, h):
    # Corner stations picked on traced curves are fixed. A tabulated
    # uncertainty allows less visible stations to move along their curve.
    fixed = "mu left right es ew hd0 hd1 sole1 front tx ty wd1".split()
    ctl = controls(q, h)
    limits = {k: (ctl[k][0], 0) for k in fixed}
    limits.update(wr=(q["A"].pos([239, 551]), 0), wl=(q["A"].pos([120, 552]), 0))
    return limits


def corner_bound(lengths, shift, budget=0.15):
    """Optimistic bound for two lengths ending at one proposed fixed corner.

    Let the marks slide independently by the full reading allowance, even
    if that would conflict with other marks. A failure rules out this
    corner given these observations. A pass cannot prove the placement.
    """
    short, long = sorted(lengths)
    if short <= 0 or shift < 0 or budget < 0:
        raise ValueError("invalid mark interval")
    return dict(
        nominalPx=list(lengths),
        rawFeed=long / short - 1,
        minFeed=max(0.0, (long - shift) / (short + shift) - 1),
        markShiftPx=shift,
        minMarkShiftForBudgetPx=max(0.0, (long - (1 + budget) * short) / (2 + budget)),
        minAdditionalShortArcPx=max(0.0, (long - shift) / (1 + budget) - short - shift),
    )


def check_marks(q, h, obs, flags, limits, plan):
    """Hold out related marks together. Several bands can constrain
    the same segment. Removing a single band can overstate accuracy.
    Each ablation retains the selected topology and corner constraints.
    """
    blind = proposals(q, h, [], flags, weights=limits)
    groups = {
        key: proposals(q, h, [r for r in obs if r[1] != key], flags, weights=limits)
        for key in sorted({r[1] for r in obs})
    }
    seams = {
        key: proposals(q, h, [r for r in obs if r[0] != key], flags, weights=limits)
        for key in sorted({r[0] for r in obs})
    }
    initial = {k: v[0] for k, v in starting_controls(q, h, limits).items()}
    proposed = {k: (a, l, r, b, u, v) for k, a, l, r, b, u, v, _ in intervals(q, initial, *flags)}
    rows = []
    for entry in obs:
        by_seam, by_group = seams[entry[0]], groups[entry[1]]
        name, _, left, right = entry
        a, l, r, b, u, v = proposed[name]
        shift = mark_noise(name, MARK_NOISE_PX) * MAX_STANDARD_SHIFT
        markers = np.array([q[a].pos(left), q[b].pos(right)])
        fitted = next(c[3] for c in plan["links"] if c[0] == name)
        corners = []
        for end, pair in ((0, [l, u]), (-1, [r, v])):
            record = corner_bound(abs(markers - pair), shift)
            record["fittedEndpointFromMarkPx"] = abs(markers - fitted[end]).tolist()
            corners.append(record)
        rows.append(
            dict(
                group=entry[1],
                seam=entry[0],
                marks=entry[2:],
                assignedPx=error(q, plan, entry),
                heldOutPx=error(q, by_group, entry) if by_group else None,
                heldOutSeamPx=error(q, by_seam, entry) if by_seam else None,
                noMarksPx=error(q, blind, entry) if blind else None,
                fixedEndpoints=corners,
            )
        )
    return rows


def solve_map(alternative=False):
    """Both topology alternatives use the same measured corners and marks."""
    q, h = contours()
    obs = json.loads(Path(__file__).with_name("observed.json").read_text())
    limits = pinned_controls(q, h)
    rows = candidateTable(q, h, obs, weights=limits)
    valid = sorted([r for r in rows if r["feasible"]], key=lambda r: r["cost"])
    flags = valid[int(alternative)]["flags"]
    plan = proposals(q, h, obs, flags, weights=limits)
    report = dict(
        flagNames=["headDart", "waistDart", "heelFold"],
        options=rows,
        selected=flags,
        checks=check_marks(q, h, obs, flags, limits, plan),
    )
    Path("hypotheses.json").write_text(json.dumps(report, indent=2))
    # The previous surface used for registration seeds is remeshed once
    # without corner locking, before transfer to the chosen exact stations.
    save(geometry(q, proposals(q, h, obs), 11))
    save(geometry(q, plan, 11), "locked.npz")


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--alternative", action="store_true", help="build the next feasible pairing")
    solve_map(cli.parse_args().alternative)

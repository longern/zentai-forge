"""Independent measurements of the final, welded seam routes in the standing frame.

No use of registration targets, solver normals, assigned textures, or vertex IDs
of a particular garment. Only paired half-edges, settled xyz and body landmarks.
"""

import json
from collections import defaultdict

import numpy as np

from accept import root
from sections import planes
from verify import near, norm, require


def cuts(line, z, axis=2):
    """Parameter and intersection of each crossing (count a shared vertex once)."""
    h = line[:, axis]
    i = np.flatnonzero((h[1:] > z) != (h[:-1] > z))
    s = (z - h[i]) / (h[i + 1] - h[i])
    return i + s, line[i] + s[:, None] * (line[i + 1] - line[i])


def at(line, s=0.5, *, mm=False):
    length = np.r_[0.0, np.cumsum(norm(np.diff(line, axis=0)))]
    target = s if mm else s * length[-1]
    return np.array([np.interp(target, length, a) for a in line.T])


def foot(body, sign):
    h = np.ptp(body[:, 1])
    half = body[body[:, 0] * sign > 0]
    low = half[half[:, 1] < half[:, 1].min() + h * 0.017][:, [0, 2]]
    _, _, axes = np.linalg.svd(low - low.mean(0), full_matrices=False)
    x, z = axes[0] * np.sign(axes[0, 1])
    R = np.array([[sign * z, 0, -sign * x], [0, 1, 0], [x, 0, z]]).T
    foot = half[half[:, 1] < half[:, 1].min() + h * 0.05] @ R
    length = np.ptp(foot[:, 2])
    start = np.array([0, foot[:, 1].min(), foot[:, 2].min()])
    return length, lambda q: q @ R - start


def spans(xyz, tri, sign, local, length):
    """Clip each cross-section polyline *after* intersecting the triangles."""
    surface = local(xyz)
    cap = length / 3
    faces = tri[np.all(sign * xyz[tri, 0] > 0, axis=1)]
    q = surface[faces]
    q = q[q[:, :, 1].min(1) < cap]
    low, high = q[:, :, 2].min(1), q[:, :, 2].max(1)
    for percent in range(20, 85):
        z = percent * 0.01 * length
        part = q[(low <= z) & (high > z)]
        to = np.roll(part, -1, axis=1)
        crossing = (part[:, :, 2] <= z) != (to[:, :, 2] <= z)
        a, b = part[crossing], to[crossing]
        uv = a + (b - a) * ((z - a[:, 2]) / (b[:, 2] - a[:, 2]))[:, None]
        a, b = uv[0::2], uv[1::2]
        cross = (a[:, 1] <= cap) != (b[:, 1] <= cap)
        a, b = a[cross], b[cross]
        more = a + (b - a) * ((cap - a[:, 1]) / (b[:, 1] - a[:, 1]))[:, None]
        v = np.vstack([uv[uv[:, 1] <= cap], more])
        require(len(v) > 0, "no foot cross section")
        yield percent, z, v[:, 0].min(), v[:, 0].max(), v[:, 1].min()


def misplaced_ends(paths):
    """Compare complete *incident sets* at each welded node independent of xyz.

    A plus indicates the start, a minus the end of a directed seam. Free
    tips of darts are the remaining one-edge endpoints. These meeting
    points are specified by the construction, not by template vertex ids.
    """
    stars = [
        {"-spine", "+crown-L", "+crown-R"},
        {"+spine", "+seat", "-yoke-L", "-yoke-R"},
        {"-seat", "+inseam-L", "+inseam-R"},
    ]
    for side in ("-L", "-R"):
        local = [
            {"-crown", "+hoodDart", "+neck"},
            {"-neck", "+frontArm", "+backArm"},
            {"-frontArm", "-backArm", "+sleeve", "+side"},
            {"-side", "+waistDart", "+yoke"},
            {"-sleeve", "+cuff", "+finger0"},
            {"-cuff", "+thumbDorsal", "-thumbVolar"},
            {"-finger7", "-thumbDorsal", "+thumbVolar", "+thumb"},
            {"-inseam", "+footOuter", "-footInner"},
            {"-footOuter", "+footInner"},
        ]
        if "heel" + side in paths:
            local[-2].add("+heel")
        local.extend({f"-finger{i}", f"+finger{i + 1}"} for i in range(7))
        stars.extend({token + side for token in row} for row in local)
    expected = {token: row for row in stars for token in row}
    actual = defaultdict(set)
    for key, vertices in paths.items():
        actual[vertices[0]].add("+" + key)
        actual[vertices[-1]].add("-" + key)
    return {
        token[1:] for row in actual.values() for token in row if expected.get(token, {token}) != row
    }


def measure(body, xyz, tri, paths):
    p = {key: xyz[vertices] for key, vertices in paths.items()}
    frames = {k: (o, R) for k, o, R, _ in planes(body)}
    tags = json.loads((root / "src/engine/fingertips.json").read_text())
    neck = frames["neck"][0]
    height = np.ptp(body[:, 1])
    tests, profiles = {}, []

    def record(key, rule, valid):
        tests[key] = dict(key=key, rule=rule, passed=bool(valid))

    back = p["spine"]
    seat = p["seat"]
    record(
        "spine",
        "backCentre",
        np.max(abs(back[:, 0] - neck[0])) < 0.03 * height and at(back)[2] < neck[2],
    )
    record(
        "seat",
        "seatCentre",
        np.max(abs(seat[:, 0] - neck[0])) < 0.03 * height
        and seat[0, 2] < seat[-1, 2]
        and seat[:, 1].min() < frames["thigh-L"][0][1] + 0.06 * height,
    )
    for sign, side in [(-1, "L"), (1, "R")]:
        s = "-" + side

        def run(key):
            return p[key + s]

        def test(key, rule, good):
            record(key + s, rule, good)

        def out(v):
            return sign * (v[0] - neck[0])

        length, local = foot(body, sign)
        levels = list(spans(xyz, tri, sign, local, length))
        for k, direction in [("footOuter", 1), ("footInner", -1)]:
            q = local(run(k)[::direction])
            heel, toe = q[[0, -1], 2]
            values = []
            for i, z, lo, hi, base in levels:
                _, intersection = cuts(q, z)
                hits = intersection[intersection[:, 1] < length / 3]
                width = hi - lo
                good = len(hits) == 1 and width > 0
                inset = rise = 0.0
                if good:
                    u, y, _ = hits[0]
                    rise = y - base
                    inset = hi - u if direction == 1 else u - lo
                    good = -1e-5 <= inset <= width * 0.2 and rise >= width * 0.05
                values.append(
                    dict(station=i, widthMm=width, insetMm=inset, riseMm=rise, passed=bool(good))
                )
            good = bool(
                heel < 0.28 * length and toe > 0.92 * length and all(r["passed"] for r in values)
            )
            test(k, "footSide", good)
            profiles.append(
                dict(
                    key=k + s, heelMm=heel, toeMm=toe, lengthMm=length, sections=values, passed=good
                )
            )
        if "heel" + s in p:
            a = local(run("heel"))
            test(
                "heel", "heelBack", a[:, 2].max() < 0.28 * length and a[:, 1].min() > 0.05 * length
            )
        for k in ["crown", "hoodDart"]:
            test(k, "headSide", run(k)[:, 1].min() > neck[1] and out(at(run(k))) > 0)
        test(
            "neck",
            "neckSide",
            run("neck")[0, 1] > neck[1] > run("frontArm")[0, 1] and out(at(run("neck"))) > 0,
        )
        for k in ["frontArm", "backArm"]:
            z = at(run(k))
            test(
                k,
                "armhole",
                out(z) > 0
                and z[1] > frames["elbow" + s][0][1]
                and at(run("frontArm"))[2] > at(run("backArm"))[2],
            )
        for k in ["side", "waistDart"]:
            v = run(k)
            test(k, "torsoSide", out(at(v)) > 0.04 * height and v[0, 1] > v[-1, 1])
        v = run("yoke")
        test("yoke", "backWaist", out(at(v)) > 0 and at(v)[2] < neck[2] and out(v[0]) > out(v[-1]))
        for k, locations in [
            ("sleeve", ["bicep", "elbow", "forearm", "wrist"]),
            ("inseam", ["thigh", "midThigh", "knee", "calf"]),
        ]:
            previous = -1.0
            for key in locations:
                o, R = frames[key + s]
                params, a = cuts((run(k) - o) @ R, 0.0, axis=1)
                if len(params) != 1 or a[0, 0] * sign >= 0 or params[0] <= previous:
                    test(k, "limbInside", False)
                    break
                previous = params[0]
            else:
                test(k, "limbInside", True)
        tips = {a["finger"]: body[a["vertex"]] for a in tags if a["side"] == side}
        wrist = frames["wrist" + s][0]
        e = tips[2] - wrist
        across = tips[1] - tips[4]
        across -= e * ((across @ e) / (e @ e))
        width = norm(across)
        span = across / width

        def grip(v):
            u = v - wrist
            dist = (u @ e) / (e @ e)
            return np.any((dist > 0.2) & (dist < 0.47) & (np.abs(u @ span) < 0.25 * width))

        cuff = run("cuff")
        test("cuff", "palmBase", norm(cuff - wrist).max() < 0.32 * norm(e) and not grip(cuff))
        for k in ["thumbDorsal", "thumbVolar"]:
            test(k, "thumbWeb", not grip(run(k)) and (at(run(k)) - wrist) @ span > 0)
        test("thumb", "thumbTip", norm(run("thumb") - tips[0]).min() < 0.25 * width)
        for i in range(4):
            a, b = ["finger" + str(2 * i + j) for j in (0, 1)]
            u, v = run(a)[::-1], run(b)
            reach = min(norm(np.diff(q, axis=0)).sum() for q in (u, v))
            meets = np.array_equal(u[0], v[0]) and norm(u[0] - tips[4 - i]) < width * 0.2
            for f in [0.22, 0.35, 0.5, 0.6]:
                delta = at(v, f * reach, mm=True) - at(u, f * reach, mm=True)
                meets = meets and norm(delta) > 0 and delta @ span >= 0.5 * norm(delta)
            test(a, "fingerSide", meets and not grip(u))
            test(b, "fingerSide", meets and not grip(v))
    require(set(tests) == set(paths), "unclassified or missing seam")
    for key in misplaced_ends(paths):
        record(key, "junction", False)
    runs = [tests[k] for k in paths]
    return dict(passed=all(row["passed"] for row in runs), runs=runs, profiles=profiles)


def seam_bends(paper, xyz, triangles, paths):
    """Report turn of each flat lip and bend across each sewn edge.

    Do not measure between separate paths at a dart tip, junction or cuff.
    Retain deliberate corners in the source trace. The gentle interval
    statistic is diagnostic and never changes the digital pass criteria.
    """
    xy = np.asarray(paper["xy"], float).reshape(-1, 2)
    original = np.asarray(paper["referencePx"], float).reshape(-1, 2)
    # Directed edges identify the two faces on either side of each needle
    # interval, even if another part of the garment is very close in 3-D.
    a, b, c = xyz[triangles].transpose(1, 0, 2)
    normal = np.cross(b - a, c - a)
    length = norm(normal)
    require((length > 0).all(), "collapsed sewn cell")
    normal /= length[:, None]
    codes = triangles.astype(np.int64) * len(xyz) + np.roll(triangles, -1, axis=1)
    order = np.argsort(codes.ravel())
    table = codes.ravel()[order]

    def faces(i, j):
        code = i.astype(np.int64) * len(xyz) + j
        at = np.searchsorted(table, code)
        require((at < len(table)).all() and np.array_equal(table[at], code), "missing seam edge")
        return normal[order[at] // 3]

    def angles(q):
        e = np.diff(q, axis=0)
        u, v = e[:-1], e[1:]
        turn = np.arctan2(u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0], (u * v).sum(-1))
        return np.degrees(abs(turn))

    out = {}
    for seam in paper["seams"]:
        k = seam["key"]
        rail = np.asarray(paths[k])
        x, y = rail[:-1], rail[1:]
        a, b = faces(x, y), faces(y, x)
        fold = np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))
        pair = np.asarray(seam["pairedPaperIds"]).reshape(-1, 2)
        ref = angles(original[pair])
        turns = angles(xy[pair])
        gentle = ref < 20.0
        stat = dict(
            foldMaxDeg=float(fold.max()),
            foldSegment=int(fold.argmax()),
            turnMaxDeg=float(turns.max(initial=0.0)),
            gentlePoints=int(gentle.sum()),
            gentleOver30=int((turns[gentle] > 30).sum()),
        )
        if gentle.any():
            i, j = np.unravel_index(np.where(gentle, turns, -1.0).argmax(), turns.shape)
            stat.update(
                gentlePeak=dict(
                    lip=int(j),
                    vertex=int(i) + 1,
                    sourceDeg=float(ref[i, j]),
                    turnDeg=float(turns[i, j]),
                )
            )
        out[k] = stat
    require(set(out) == set(paths), "missing seam bend data")
    return out


def seam_clearance(body, xyz, paths, resolution=0.05):
    """Bracket the largest cloth-to-mandrel distance along each polyline.

    A needle line can lift even when a different triangle of the same panel
    stays close to every body point. Bound this direction independently.
    Distance to the skin is 1-Lipschitz. If both witnesses lie on a single
    body triangle, interpolating them gives a tighter bound by convexity.
    """
    require(np.isfinite(resolution) and resolution >= 1.0e-4, "invalid seam precision")
    keys = list(paths)
    rails = [np.asarray(xyz[paths[k]], dtype=float) for k in keys]
    require(len(keys) and all(len(a) >= 2 for a in rails), "empty needle line")
    points = np.vstack(rails)
    require(points.shape[1:] == (3,) and np.isfinite(points).all(), "invalid seam point")
    lengths = np.array([len(a) for a in rails])
    group = np.repeat(np.arange(len(keys)), lengths)
    stops = np.cumsum(lengths) - 1
    first = np.ones(len(points), bool)
    first[stops] = False
    i = np.flatnonzero(first)
    segments = np.concatenate([np.arange(n - 1) for n in lengths])
    face, near, _ = body.nearest(points)
    dist = norm(points - near)
    peak = np.zeros(len(keys))
    witness = np.zeros((len(keys), 3))
    chosen = np.zeros(len(keys), int)
    station = np.zeros(len(keys))

    def update(g, x, gap, edge, t):
        np.maximum.at(peak, g, gap)
        # Resolve ties deterministically for coincident or flat segments.
        hits = np.flatnonzero(gap == peak[g])
        index, flags = np.unique(g[hits], return_index=True)
        ids = hits[flags]
        witness[index] = x[ids]
        station[index] = t[ids]
        chosen[index] = edge[ids]

    a, b = points[i], points[i + 1]
    da, db = dist[i], dist[i + 1]
    fa, fb = face[i], face[i + 1]
    labels = group[i]
    lo = np.zeros(len(i))
    hi = lo + 1
    update(labels, a, da, segments, lo)
    update(labels, b, db, segments, hi)
    bound = peak.copy()
    for _ in range(32):
        limit = np.maximum(da, db)
        limit = np.where(fa == fb, limit, 0.5 * (da + db + norm(a - b)))
        active = limit > peak[labels] + resolution
        np.maximum.at(bound, labels[~active], limit[~active])
        if not active.any():
            break
        a, b, da, db, fa, fb, lo, hi, labels, segments = (
            arr[active] for arr in (a, b, da, db, fa, fb, lo, hi, labels, segments)
        )
        mid = (a + b) * 0.5
        t = 0.5 * (lo + hi)
        face, near, _ = body.nearest(mid)
        dist = norm(mid - near)
        update(labels, mid, dist, segments, t)
        a, b = np.vstack((a, mid)), np.vstack((mid, b))
        da, db = np.r_[da, dist], np.r_[dist, db]
        fa, fb = np.r_[fa, face], np.r_[face, fb]
        lo, hi = np.r_[lo, t], np.r_[t, hi]
        labels = np.tile(labels, 2)
        segments = np.tile(segments, 2)
    else:
        raise ValueError("failed to bound seam clearance")
    require(np.all(bound + 1.0e-6 >= peak), "invalid clearance bracket")
    return {
        k: dict(
            lowerMm=float(max(0.0, peak[j] - 1e-6)),
            upperMm=float(max(bound[j], peak[j]) + 1e-6),
            segment=int(chosen[j]),
            fraction=float(station[j]),
            pointMm=witness[j].tolist(),
        )
        for j, k in enumerate(keys)
    }


def follow(trial, body, tri, initial, moved, *, shell=None):
    """Track the same material stations after a new contact solve, with no retargeting."""
    from foot_path import certify

    paper = trial["paper"]
    welded = np.asarray(paper["paperToSewn"])
    require(
        initial.shape == moved.shape and welded.min() >= 0 and welded.max() < len(moved),
        "invalid released topology",
    )
    paths = {}
    for seam in paper["seams"]:
        key = seam["key"]
        ids = np.asarray(seam["pairedPaperIds"]).reshape(-1, 2)
        require(
            key not in paths and len(ids) > 1 and ids.min() >= 0 and ids.max() < len(welded),
            "invalid seam to track",
        )
        a, b = welded[ids].T
        require(np.array_equal(a, b), "split seam on released shell")
        paths[key] = a.tolist()
    verify_routes(body, initial, tri, paths, trial["report"]["routes"])
    lifted = measure(body, moved, tri, paths)
    bounds = certify(body, moved, tri, paths)
    for row in lifted["runs"]:
        vertices = paths[row["key"]]
        old, new = initial[vertices], moved[vertices]
        change = norm(new - old)
        row.update(
            oldMm=float(norm(np.diff(old, axis=0)).sum()),
            newMm=float(norm(np.diff(new, axis=0)).sum()),
            maxShiftMm=float(change.max()),
            medianShiftMm=float(np.median(change)),
        )
    if shell is not None:
        lifted["seamClearance"] = seam_clearance(shell, moved, paths)
    lifted["continuousSides"] = bounds
    lifted["passed"] = lifted["passed"] and all(r["passed"] for r in bounds.values())
    return lifted


def verify_routes(body, xyz, tri, paths, reported):
    actual = measure(body, xyz, tri, paths)
    require(
        actual["runs"] == reported["runs"] and actual["passed"] is reported["passed"],
        "seam placement result",
    )
    for m, r in zip(actual["profiles"], reported["profiles"], strict=True):
        key = m["key"]
        require(key == r["key"] and m["passed"] is r["passed"], "foot route " + key)
        for k in ["heelMm", "toeMm", "lengthMm"]:
            near(m[k], r[k], key + " " + k, 1e-6)
        for a, b in zip(m["sections"], r["sections"], strict=True):
            require(
                a["station"] == b["station"] and a["passed"] is b["passed"], "foot section " + key
            )
            for k in ["widthMm", "insetMm", "riseMm"]:
                near(a[k], b[k], key + " " + str(a["station"]) + " " + k, 1e-6)
    return dict(
        passed=actual["passed"],
        checked=len(paths),
        misplaced=[r["key"] for r in actual["runs"] if not r["passed"]],
        sections=sum(len(p["sections"]) for p in actual["profiles"]),
    )

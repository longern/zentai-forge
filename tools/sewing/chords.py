"""Necessary rim movement on fixed measured circuits.

A tape is broken into continuous material paths by the seam graph. A path
cannot be shorter than the chord between the two cuts of the sewing line.
If each registered boundary vertex can move at most r mm, so can every
affine interpolation on a boundary edge. The chord can lose at most 2r.
This statement allows arbitrary interior remeshing that preserves these
boundary addresses. It does not apply to a new tape path after slipping.
"""

import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np

from accept import write
from bands import gauges
from sections import plane_series
from verify import index, near, norm, require, section_segments, xyz


def lower_bound(chords, total):
    """First r with sum(max(0,c_i-2r)) <= total; allow short chords to vanish."""
    c = np.sort(np.array(chords, float))[::-1]
    require(len(c) > 0 and total > 0.0 and c.min() >= 0.0, "invalid chord sum")
    values = (np.cumsum(c) - total) / (2 * np.arange(1, len(c) + 1))
    count = int(values.argmax() + 1)
    radius = float(max(0.0, values[count - 1]))
    require(np.maximum(c - 2 * radius, 0.0).sum() <= total + 1.0e-6, "invalid bound")
    if radius:
        near(np.maximum(c - 2 * radius, 0.0).sum(), total, "chord residual", 1.0e-6)
    return dict(radiusMm=radius, sortedChordsMm=c.tolist(), active=count if radius else 0)


def edge_table(p):
    table = {}
    for path in p["seams"]:
        pairs = np.asarray(path["pairedPaperIds"]).reshape(-1, 2)
        for k, ends in enumerate(zip(pairs, pairs[1:])):
            for side, uv in enumerate(np.array(ends).T):
                a, b = map(int, uv)
                require((a, b) not in table and (b, a) not in table, "duplicate rim interval")
                table[a, b] = dict(key=path["key"], side=side, interval=k)
    return table


def encounter(u, closed, sheet, data, table, owners, labels, *, trace=False):
    # Recover seam crossings from the spatial face walk, independent of
    # coordinate proximity. A self seam still terminates a material path.
    faces, space, q = section_segments(u, closed, data, sheet, 0.0, through=[0.0, 0.0])
    seg = norm(space[:, 1] - space[:, 0])
    raw = norm(q[:, 1, :2] - q[:, 0, :2])
    current = norm(q[:, 1, 2:] - q[:, 0, 2:])
    welded = closed[faces]
    chart = sheet[faces]

    def hit(i, twin):
        match = np.isin(welded[i], welded[twin])
        require(match.sum() == 2, "ambiguous spatial crossing")
        a, b = map(int, chart[i, match])
        y = u[welded[i, match], 1]
        require((y[0] < 0) != (y[1] < 0), "uncut neighbour")
        parameter = float(-y[0] / (y[1] - y[0]))
        return a, b, parameter

    cuts = {}
    for i in range(len(faces)):
        if len(set(chart[i - 1]) & set(chart[i])) == 2:
            continue
        before, after = [], []
        for j, other, slot, store in ((i - 1, i, 1, before), (i, i - 1, 0, after)):
            a, b, t = hit(j, other)
            if (a, b) not in table:
                a, b, t = b, a, 1.0 - t
            require((a, b) in table and 0.0 <= t <= 1.0, "unregistered crossing")
            near(data[a] + t * (data[b] - data[a]), q[j, slot], "rim interpolation", 1.0e-6)
            store.append(
                dict(
                    **table[a, b],
                    ends=[a, b],
                    fraction=t,
                    rawMm=q[j, slot, :2].tolist(),
                    netMm=q[j, slot, 2:].tolist(),
                )
            )
        left, right = before[0], after[0]
        require(
            left["key"] == right["key"]
            and left["interval"] == right["interval"]
            and right["side"] != left["side"],
            "station mismatch",
        )
        near(left["fraction"], right["fraction"], "opposite station", 1.0e-7)
        cuts[i] = (left, right)
    require(cuts, "measured circuit does not cross a seam")
    keys = sorted(cuts)
    paths = []
    for start, finish in zip(keys, keys[1:] + keys[:1]):
        begin = cuts[start][1]
        end = cuts[finish][0]
        span = np.arange(start, finish if finish > start else finish + len(faces)) % len(faces)
        which = np.unique(owners[faces[span]])
        require(len(which) == 1, "paper tape traverses a chart boundary")
        c = float(norm(np.subtract(begin["rawMm"], end["rawMm"])))
        d = float(norm(np.subtract(begin["netMm"], end["netMm"])))
        require(
            c <= raw[span].sum() + 1.0e-5 and d <= current[span].sum() + 1.0e-5, "impossible chord"
        )
        paths.append(
            dict(
                part=labels[which[0]],
                start=begin,
                end=end,
                chordMm=c,
                netChordMm=d,
                paperLengthMm=float(current[span].sum()),
                originalLengthMm=float(raw[span].sum()),
            )
        )
        if trace:
            # Preserve the true curved route through each element on the
            # most restrictive tape. The bound itself only needs its ends.
            stations = np.vstack((q[span, 0], q[span[-1], 1]))
            paths[-1].update(
                rawTrackMm=stations[:, :2].tolist(),
                netTrackMm=stations[:, 2:].tolist(),
                crossedFaces=faces[span].tolist(),
            )
    return dict(
        paths=paths,
        relaxedMm=float(current.sum()),
        wornMm=float(seg.sum()),
        rawMm=float(raw.sum()),
        extension=float(seg.sum() / current.sum() - 1.0),
    )


def assess(trial):
    report = trial["report"]
    p = trial["paper"]
    body = SimpleNamespace(x=xyz(trial["contact"], "bodyXYZ"), t=index(trial["contact"], "bodyIndex"))
    shell = xyz(trial["closed"], "xyz")
    closed = index(trial["closed"])
    sheet = index(p)
    data = np.c_[
        np.asarray(p["referencePx"]).reshape(-1, 2) * report["mmPerPixel"],
        np.asarray(p["xy"]).reshape(-1, 2),
    ]
    owners = np.asarray(p["panelPerFace"])
    table = edge_table(p)
    ids = np.unique(np.array(list(table)).ravel())
    maximum = norm(data[ids, 2:] - data[ids, :2]).max()
    observations = []

    def add(name, c, A, prescribed, low):
        row = encounter((shell - c) @ A, closed, sheet, data, table, owners, p["panels"])
        chords = [path["chordMm"] for path in row["paths"]]
        limit = row["wornMm"] / (1.0 + low)
        target = lower_bound(chords, limit)
        actual = lower_bound(chords, row["relaxedMm"])
        require(maximum + 1.0e-5 >= actual["radiusMm"], "impossible material change")
        observations.append(
            dict(
                name=name,
                originMm=c.tolist(),
                normal=A[:, 1].tolist(),
                prescribed=prescribed,
                minimumExtension=low,
                upperLengthMm=limit,
                required=target,
                observed=actual,
                **row,
            )
        )

    for name, c, A, torso in plane_series(trial, body.x):
        add(name, c, A, True, 0.05 if torso else 0.03)
    for num, (c, A) in enumerate(gauges(body)):
        # The dense profiles are a diagnostic. Include the same 3% goal
        # for comparison only; do not replace the specified 25 screens.
        if not any(norm(c - item["originMm"]) < 0.01 for item in observations):
            add("profile-" + str(num), c, A, False, 0.03)

    def largest(key, all_rows):
        return max(
            (i for i, r in enumerate(observations) if r["prescribed"] or all_rows),
            key=lambda i: observations[i][key]["radiusMm"],
        )

    primary = largest("required", False)
    selected = observations[primary]
    name, c, A, _ = next(s for s in plane_series(trial, body.x) if s[0] == selected["name"])
    tracked = encounter((shell - c) @ A, closed, sheet, data, table, owners, p["panels"], trace=True)
    near(tracked["relaxedMm"], selected["relaxedMm"], "selected profile changed")
    selected["paths"] = tracked["paths"]
    return dict(
        template=report["template"],
        mmPerPixel=report["mmPerPixel"],
        maximumRimMovementMm=float(maximum),
        sections=observations,
        primaryIndex=primary,
        denseIndex=largest("required", True),
        givenLengthIndex=largest("observed", True),
        fixedPathsOnly=True,
        productionReady=False,
    )


if __name__ == "__main__":
    for prefix in sys.argv[1:]:
        summary = assess(json.loads(Path(prefix + ".trial.json").read_text()))
        row = summary["sections"][summary["primaryIndex"]]
        write(Path(prefix + ".chords.json"), summary)
        print(
            prefix,
            "fixed guide",
            row["name"],
            row["required"]["radiusMm"],
            "mm",
            "profiles",
            summary["sections"][summary["denseIndex"]]["required"]["radiusMm"],
            flush=True,
        )

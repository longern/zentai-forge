"""Conditional reconstruction of the crotch and inner leg seams.

Cut the three joins back out of the graph. Keep the six arc boundaries,
back waist and foot attachments. Enumerate pairings without consulting 3-D
coordinates, the target weld table or a colour sample. This tests edge
identity and orientation, NOT where to put a notch or how to grade a size.
"""

from argparse import ArgumentParser
from itertools import product
import json
from pathlib import Path

import numpy as np

from block import check, decode

JOINS = ("seat", "inseam-L", "inseam-R")


def pairings(ids):
    if not ids:
        yield ()
        return
    first, *rest = ids
    for i, b in enumerate(rest):
        for tail in pairings(rest[:i] + rest[i + 1 :]):
            yield ((first, b), *tail)


def union(parent, a, b):
    a, b = parent[a], parent[b]
    if a != b:
        parent[parent == b] = a


def length(x):
    return np.linalg.norm(np.diff(x, axis=0), axis=-1).sum(axis=0)


def mismatch(a, b):
    return float(max(a, b) / min(a, b) - 1)


def fans(triangles, xy):
    """Intrinsic angle contributed by the paper at each vertex, including reflex corners."""
    face = xy[triangles]
    a, b = (np.roll(face, i, axis=1) - face for i in (-1, 1))
    cross = abs(a[:, :, 0] * b[:, :, 1] - a[:, :, 1] * b[:, :, 0])
    angle = np.degrees(np.arctan2(cross, (a * b).sum(axis=2)))
    return np.bincount(triangles.ravel(), angle.ravel(), minlength=len(xy))


def sensitivity(raw, triangles, paths):
    """Change the split of the same traced edges. No fits, body labels or welds.

    A large excess angle would require gathering, buckling, shear or a curved
    surface. An angle near a full turn alone cannot prove the connection.
    """
    seat = paths["seat"]
    leg = [paths["inseam-" + side] for side in ("L", "R")]
    check(np.array_equal(seat[-1], [a[0, 0] for a in leg]), "split back corners")
    centre = leg[0][0, 1]
    check(centre == leg[1][0, 1], "split front fork")
    degrees = fans(triangles, raw)
    outer = [np.r_[seat[:-1, i], q[:, 0]] for i, q in enumerate(leg)]
    tips = []
    for shift in (-2, -1, 0, 1, 2):
        k = len(seat) - 1 + shift
        points = [a[k] for a in outer] + [centre]
        ratios = [mismatch(length(raw[a[k:]]), length(raw[q[:, 1]])) for a, q in zip(outer, leg)]
        tips.append(
            dict(
                offsetStations=shift,
                cornerPx=raw[points].tolist(),
                angleDeg=float(degrees[points].sum()),
                worstLegFeed=max(ratios),
            )
        )

    # Only the central V is obscured. Move it in the sheet's vertical
    # direction and fade the perturbation over the first quarter of each
    # inner edge. These are alternate trace hypotheses, not new paper.
    central = []
    for shift in (-20, -10, 0, 10, 20):
        ratios, lengths = [], []
        for q in leg:
            curve = raw[q[:, 1]].copy()
            s = np.r_[0, np.linalg.norm(np.diff(curve, axis=0), axis=1).cumsum()]
            u = np.clip(1 - 4 * s / s[-1], 0, 1)
            curve[:, 1] += shift * u**2 * (3 - 2 * u)
            lengths.append(float(length(curve)))
            ratios.append(mismatch(length(raw[q[:, 0]]), lengths[-1]))
        central.append(dict(deltaYPx=shift, innerLengthPx=lengths, worstLegFeed=max(ratios)))

    # The waist has four incident pieces. Shift the M endpoint towards
    # the nearest upstream corner and the E endpoint along the hem,
    # accounting for the arc lost to (or gained by) the side seam.
    waist = []
    for j, suffix in enumerate(("-L", "-R")):
        yoke, side, dart = (paths[k + suffix] for k in ("yoke", "side", "waistDart"))
        check(
            yoke[-1, 0] == seat[0, j] and yoke[-1, 1] == paths["spine"][0, j], "disconnected waist"
        )
        check(
            side[-1, 1] == yoke[0, 1] and np.array_equal(dart[0], [side[-1, 0], yoke[0, 0]]),
            "disconnected side seam",
        )
        side_m, side_e = length(raw[side])
        for dm, de in product(range(4), repeat=2):
            m = yoke[: len(yoke) - dm, 0]
            e = yoke[de:, 1]
            gained = length(raw[yoke[: de + 1, 1]])
            waist.append(
                dict(
                    side=suffix[1:],
                    mainOffset=-dm,
                    backOffset=de,
                    mainPx=raw[m[-1]].tolist(),
                    backPx=raw[e[0]].tolist(),
                    halfWaistDeg=float(degrees[m[-1]] + degrees[e[-1]]),
                    dartDeg=float(degrees[dart[0]].sum() + degrees[e[0]]),
                    yokeFeed=mismatch(length(raw[m]), length(raw[e])),
                    sideFeed=mismatch(side_m, side_e + gained),
                )
            )
    return dict(
        wing=tips,
        hiddenFront=central,
        backWaist=waist,
        diagnosticOnly=True,
        newEquilibriaSolved=False,
    )


def profile(trial):
    """Report how far the 3-way fork lies from the lowest rear stitch.

    This is conditional on the mandrel registration. The lowest point
    on a polygonal line in Y is always attained at a vertex. Z is forward.
    """
    paper = trial["paper"]
    paths = {k["key"]: np.asarray(k["pairedPaperIds"]).reshape(-1, 2) for k in paper["seams"]}
    weld = np.asarray(paper["paperToSewn"])
    v = np.asarray(trial["closed"]["xyz"]).reshape(-1, 3)
    check(np.isfinite(v).all() and weld.min() >= 0 and weld.max() < len(v), "invalid closed mesh")
    for name in JOINS:
        ids = weld[paths[name]]
        check(np.array_equal(ids[:, 0], ids[:, 1]), "unjoined fork")
    q = paths["seat"]
    ids = weld[q[:, 0]]
    for name in JOINS[1:]:
        check(weld[paths[name][0, 0]] == ids[-1], "disconnected leg")
    x = v[ids]
    k = int(x[:, 1].argmin())
    p = np.asarray(paper["xy"]).reshape(-1, 2)
    l = np.linalg.norm(np.diff(p[q], axis=0), axis=2)
    check(l.min() > 0, "degenerate seat segment")
    worn = np.linalg.norm(np.diff(x, axis=0), axis=1)
    axial = worn[:, None] / l - 1
    i = int(axial.max(axis=1).argmax())
    return dict(
        trialPassed=trial["report"]["digitalPass"],
        lowestStationFromZero=k,
        forkMm=x[-1].tolist(),
        lowestMm=x[k].tolist(),
        offsetMm=(x[-1] - x[k]).tolist(),
        alongSeatMm=float(worn[k:].sum()),
        steps=len(worn),
        wornMm=float(worn.sum()),
        restMm=l.sum(axis=0).tolist(),
        peakAxialStepFromOne=i + 1,
        peakStepRestMm=l[i].tolist(),
        peakStepWornMm=float(worn[i]),
        peakStepAxialStrain=axial[i].tolist(),
    )


def audit(block, feed=0.15):
    check(0 <= feed < 1, "invalid feed budget")
    raw = block["referencePx"].reshape(-1, 2)
    # Reconstruct boundary directions from triangle winding alone.
    triangles = block["index"].reshape(-1, 3)
    directed = set(zip(triangles.ravel(), np.roll(triangles, -1, axis=1).ravel()))
    paths = {key: path.reshape(-1, 2).astype(int) for key, path in block["seams"]}
    arcs = [path for key in JOINS for path in paths[key].T]
    signs, lengths = [], []
    for arc in arcs:
        edges = list(zip(arc[:-1], arc[1:]))
        sides = {int((i, j) in directed) - int((j, i) in directed) for i, j in edges}
        check(len(sides) == 1 and 0 not in sides, "not a continuous oriented rim")
        signs.append(sides.pop())
        lengths.append(float(length(raw[arc])))
    base = np.arange(len(raw))
    for key, pairs in paths.items():
        if key not in JOINS:
            for i, j in pairs:
                union(base, i, j)
    # The back centre and the two heel closures are three distinct
    # anatomical locations before any of the six arcs is reattached.
    ends = np.array([[a[0], a[-1]] for a in arcs])
    anchors = [paths[name][0, 0] for name in ("spine", "footOuter-L", "footOuter-R")]
    check(len(set(base[anchors])) == 3, "waist or heels already identified")
    check(set(base[anchors]) <= set(base[ends.ravel()]), "disconnected anchors")
    counts = dict(tried=0, oriented=0, withinFeed=0, distinctAnchors=0)
    solutions = []
    for pairs in pairings(list(range(len(arcs)))):
        for reverse in product((False, True), repeat=len(pairs)):
            counts["tried"] += 1
            if any((signs[i] == signs[j]) != rev for (i, j), rev in zip(pairs, reverse)):
                continue
            counts["oriented"] += 1
            if any(
                max(lengths[i], lengths[j]) > (1 + feed) * min(lengths[i], lengths[j])
                for i, j in pairs
            ):
                continue
            counts["withinFeed"] += 1
            parent = base.copy()
            for (i, j), flip in zip(pairs, reverse):
                for a, b in zip(ends[i], ends[j, :: -1 if flip else 1]):
                    union(parent, a, b)
            if len(set(parent[anchors])) != 3:
                continue
            counts["distinctAnchors"] += 1
            groups = list(dict.fromkeys(parent[ends.ravel()]))
            solutions.append(
                dict(
                    pairs=pairs,
                    reverse=reverse,
                    endGroups=[[groups.index(i) for i in row] for row in parent[ends]],
                )
            )
    current = [
        s for s in solutions if s["pairs"] == ((0, 1), (2, 3), (4, 5)) and not any(s["reverse"])
    ]
    check(len(current) == 1, "stored pairing violates a necessary condition")
    # Verify the complete stored identification after independent enumeration.
    weld = block["paperToSewn"]
    for path in (paths[k] for k in JOINS):
        check(np.array_equal(weld[path[:, 0]], weld[path[:, 1]]), "mismatched stitch station")
    for j, a in enumerate(ends.ravel()):
        group = np.asarray(current[0]["endGroups"]).ravel()
        check(np.array_equal(group == group[j], weld[ends.ravel()] == weld[a]), "junction mismatch")
    return dict(
        conditionalOnEndpointsAndOtherSeams=True,
        originalStitchPositionsVerified=False,
        maxFeed=feed,
        counts=counts,
        arcLengthsPx=lengths,
        solutions=solutions,
        arcEndpointsPx=raw[ends].tolist(),
        endpoints=sensitivity(raw, triangles, paths),
        productionReady=False,
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("block", type=Path)
    cli.add_argument("--feed", type=float, default=0.15)
    args = cli.parse_args()
    print(json.dumps(audit(decode(args.block), args.feed), indent=2))

"""Sewing landmarks for the traced 11-panel block, independent of size and paint.

Each station is a junction on the closed reference body. Left paper coordinates
are mirrored on the right, reversing the direction around the contour. These
are hypotheses for a toile, not measurements of factory stitch allowances.
"""
import numpy as np
from scipy.spatial import cKDTree


def edges(faces):
    return np.stack([faces, np.roll(faces, -1, 1)], 2).reshape(-1, 2)


def neighbours(body, pieces):
    return {(b, a): p for (a, b), p in zip(edges(body), np.repeat(pieces, 3))}


# (previous panel, following panel) on an oriented paper rim. A repeated
# panel denotes the lips of a cut, e.g. the two ends of the sleeve cap.
junctions = {
    "A": {"AE": (305, 217), "EM": (236, 155), "ME": (113, 126),
          "EA": (50, 220), "AC": (100, 542), "CA": (258, 534),
          "CD": (231, 631), "DC": (246, 576)},
    "M": {"EA": (482, 450), "AE": (434, 562),
          "MB": (292, 1257), "BM": (523, 1278)},
    "E": {"MA": (240, 1244), "AM": (196, 1076)},
    "C": {"AD": (376, 658), "DA": (397, 612)},
    "D": {"CA": (141, 805), "AD": (157, 780),
          "DA": (67, 784), "AC": (83, 809)},
}


def rim_data(faces, surface, rim, neighbours):
    pairs = dict(zip(map(tuple, edges(faces)), edges(surface)))
    weld = np.array([pairs[a, b] for a, b in zip(rim, np.roll(rim, -1))])
    adjacent = np.array([neighbours[a, b] for a, b in weld])
    return weld[:, 0], adjacent


def slit_tips(blocks, mates):
    # A slit endpoint on one piece can fall in the middle of a continuous
    # edge of its neighbour. Detect that T junction by body ID, not distance.
    tips = {}
    for key, block in blocks.items():
        w, adj = rim_data(*block, mates)
        for i in np.flatnonzero((adj == key) & (np.roll(adj, 1) != key)):
            tips[w[i]] = key[0]
    return tips



def sole_marks(vamp, sole):
    """Balance heel, toe and inseam intervals, preserving both outlines.

    The two loops have different lengths. Project the tentative toe/heel
    landmarks onto the nearest arc positions with equal relative feed on
    each interval. Do not assume the inner-leg cut ends at the heel.
    """
    def arcs(path):
        q = np.vstack([path, path[0]])
        s = np.r_[0, np.linalg.norm(np.diff(q, axis=0), axis=1).cumsum()]

        def point(t):
            return tuple(np.interp(t % s[-1], s, c) for c in q.T)

        def station(xy):
            return s[cKDTree(path).query(xy)[1]]

        return station, point, s[-1]

    v, vp, _ = arcs(vamp)
    b, bp, perimeter = arcs(sole)
    a = v(junctions["M"]["MB"])
    feed = perimeter / (v(junctions["M"]["BM"]) - a)
    heel, toe = v((293, 1366)), v((411, 1452))
    rear, front = b((385, 419)), b((375, 167))
    # Least-squares projection onto rear - front = feed * (toe - heel).
    err = (rear - front - feed * (toe - heel)) / (2 * (1 + feed**2))
    toe += feed * err
    heel -= feed * err
    rear -= err
    front += err
    assert 0 < heel - a < toe - a < perimeter / feed
    return vp(toe), vp(heel), bp(front), bp(rear), bp(rear + feed * (heel - a))


def register_notches(key, faces, surface, rim, neighbours, xyz, t, s, at, fingers, tips, sole):
    nodes3d, adjacent = rim_data(faces, surface, rim, neighbours)
    pos = xyz[nodes3d]
    targets = {}
    if fingers:
        nodes, points = fingers
        for node, point in zip(nodes, points):
            targets[np.flatnonzero(rim == node)[0]] = point

    def mark(i, point, right):
        x, y = point
        targets[i] = (1174 - x if right else x, y)

    for i in np.where(adjacent != np.roll(adjacent, 1))[0]:
        a, b = adjacent[i - 1], adjacent[i]
        right = "-R" in (key if key != "M" else a + b)
        direction = b[0]+a[0] if right else a[0]+b[0]
        point = junctions.get(key[0], {}).get(direction)
        if point:
            mark(i, point, right)

    stations = {("A", "D"): (231, 602), ("C", "A"): (325, 640), ("E", "A"): (198, 1152), ("B", "M"): sole[4]}
    for i, node in enumerate(nodes3d):
        station = stations.get((key[0], tips.get(node)))
        if station:
            mark(i, station, key.endswith("R"))

    # The sole and vamp share the *same* extremal vertex in bind space.
    # Keep the tibial opening medial, so the longer branch turns round the heel.
    if key == "M":
        _, inv, count = np.unique(nodes3d, return_inverse=True, return_counts=True)
        fork = np.flatnonzero(count[inv] == 3)
        assert len(fork) == 3
        # The two wings and the inside-leg fork meet at the same crotch.
        for i in fork:
            px = at(np.array([t[i]]))[0, 0]
            mark(i, (587, 863) if abs(px - 587) < 200 else (161.5, 881), px > 587)
        for foot in ("B-L", "B-R"):
            which = (adjacent == foot) | (np.roll(adjacent, 1) == foot)
            mark(np.argmax(np.where(which, pos[:, 2], -np.inf)), sole[0], foot == "B-R")
            mark(np.argmin(np.where(which, pos[:, 2], np.inf)), sole[1], foot == "B-R")
    if key[0] == "D":
        fold = np.flatnonzero((adjacent == key) & (np.roll(nodes3d, -1) == np.roll(nodes3d, 1)))
        assert len(fold) == 1
        mark(fold[0], (111, 699), key.endswith("R"))
    if key[0] == "B":
        mark(np.argmax(pos[:, 2]), sole[2], key.endswith("R"))
        mark(np.argmin(pos[:, 2]), sole[3], key.endswith("R"))

    # Constrain arc length independently between consecutive notches. Avoid
    # projecting onto just Bezier vertices: some of the lines are very long.
    length = s[-1]
    sample = np.arange(0, length, 0.05)
    knots = np.array(sorted(targets))
    arcs = sample[cKDTree(at(sample)).query([targets[i] for i in knots])[1]]
    old = t[knots]
    arcs = (arcs - arcs[0]) % length + arcs[0]
    assert (np.diff(arcs) > 0).all(), (key, knots, arcs)
    z = np.interp(t, np.r_[old[-1]-length, old, old[0]+length],
                  np.r_[arcs[-1]-length, arcs, arcs[0]+length])
    # Do not rotate distant waist, crotch or hood sections along the rim.
    if key == "M":
        bias = round(np.median(z - t) / length) * length
        original = t + bias
        for left, right in zip(knots, np.r_[knots[1:], knots[0] + len(t)]):
            if right - left < 90:
                continue
            seq = np.arange(left, right + 1)
            ids = seq % len(t)
            q = original[ids] + (seq >= len(t)) * length
            ends = z[ids[[0, -1]]] + [0, length if right >= len(t) else 0]
            span = np.minimum(np.abs(ends-q[[0,-1]]) * 1.5 + 28, (q[-1]-q[0]) * 0.47)
            z[ids] = np.interp(q, [q[0], q[0]+span[0], q[-1]-span[1], q[-1]],
                    [ends[0], q[0]+span[0], q[-1]-span[1], ends[1]]) - (seq >= len(t))*length
        assert np.all(np.diff(z)>0)
    return z, rim[knots]

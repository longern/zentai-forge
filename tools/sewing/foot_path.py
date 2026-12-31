"""Bound foot-side placement between measurement stations on the welded mesh.

The low part of each triangle is clipped at the same ankle plane as the
front-end check. Between successive vertex stations its edge crossings
are affine in longitudinal position. The two seam points are also affine.
This yields conservative bounds over closed intervals, including vertices
of the mesh between the 1% stations. No load or anatomy is interpolated.
"""

from itertools import pairwise

import numpy as np

from route_audit import foot


def low_edges(faces, cap):
    """Edges of the triangle polygons after clipping below the ankle plane."""
    pairs = np.stack([faces, np.roll(faces, -1, axis=1)], axis=2)
    ends = pairs.reshape(-1, 2, 3)
    a, b = ends.transpose(1, 0, 2)
    low_a, low_b = a[:, 1] <= cap, b[:, 1] <= cap
    # Sort by height before interpolation so shared intersections are identical.
    cut = low_a != low_b
    low = np.where(low_a[cut, None], a[cut], b[cut])
    high = np.where(low_a[cut, None], b[cut], a[cut])
    along = (cap - low[:, 1]) / (high[:, 1] - low[:, 1])
    hit = low + along[:, None] * (high - low)
    # A plane crossing a triangle produces exactly two hits. Include the
    # new cap edge as well as the retained parts of the original edges.
    return np.concatenate(
        (ends[low_a & low_b], np.stack((low, hit), axis=1), hit.reshape(-1, 2, 3))
    )


def crossings(segments, z0, z1):
    """Values at the two ends of each segment meeting the closed interval.

    At a station parallel to a mesh edge its two ends can both contribute
    extrema. Retain those ends but never use that edge as a floor witness.
    """
    a, b = segments.transpose(1, 0, 2)
    dz = (b - a)[:, 2:3]
    t = np.broadcast_to([0.0, 1.0], (len(dz), 2)).copy()
    np.divide([z0, z1] - a[:, 2:3], dz, out=t, where=dz != 0)
    points = a[:, None] + np.clip(t, 0, 1)[:, :, None] * (b - a)[:, None]
    return points


def bound(edges, rails, start, stop, cap):
    """Outer then inner seam, both ordered from heel to toe.

    A rail must cross every station once below the ankle. The separation
    between the rails is a lower bound for section width. Adding the
    inset on the tested side gives an even sharper lower bound.
    """
    cropped = []
    for rail in rails:
        z = rail[:, 2]
        meet = (np.maximum(z[1:], z[:-1]) >= start) & (np.minimum(z[1:], z[:-1]) <= stop)
        if (
            len(z) < 2
            or z[0] >= start
            or z[-1] <= stop
            or np.any(np.diff(z)[meet] <= 0)
            or np.any(np.maximum(rail[1:, 1], rail[:-1, 1])[meet] >= cap)
        ):
            return {"passed": False, "reason": "missing or reversed side section"}
        active = np.flatnonzero(meet)
        cropped.append(rail[active[0] : active[-1] + 2])
    z = edges[:, :, 2]
    lo, hi = z.min(axis=1), z.max(axis=1)
    v = np.concatenate([z.ravel(), *(q[:, 2] for q in cropped)])
    marks = np.unique(np.r_[start, v[(v > start) & (v < stop)], stop])
    # Restrict np.interp to the increasing part for constructions in which
    # the seams turn over the toe and come slightly back beyond the domain.
    rails = np.array([[np.interp(marks, q[:, 2], a) for a in q[:, :2].T] for q in cropped])
    inset_fraction = np.zeros(2)
    rise_fraction = np.full(2, np.inf)
    rise_mm = np.full(2, np.inf)
    for i, (a, b) in enumerate(pairwise(marks)):
        seen = (lo <= b) & (hi >= a)
        through = (lo[seen] <= a) & (hi[seen] >= b)
        cut = crossings(edges[seen], a, b)
        outer, inner = rails[:, :, i : i + 2]
        sep = np.min(outer[0] - inner[0])
        if sep <= 0 or not through.any() or np.ptp(cut[:, :, 0]) <= 0:
            return {"passed": False, "reason": "crossed rails or missing floor"}
        x = cut[:, :, 0]
        # Max of an affine difference is attained at an endpoint. End-only
        # hits do not span the slab, so use the actual clipped z to evaluate
        # the seam, including both ends of edges parallel to the section.
        t = np.clip((cut[:, :, 2] - a) / (b - a), 0, 1)
        out = outer[0, 0] + t * (outer[0, 1] - outer[0, 0])
        ins = inner[0, 0] + t * (inner[0, 1] - inner[0, 0])
        inset = np.maximum([np.max(x - out), np.max(ins - x)], 0)
        inset_fraction = np.maximum(inset_fraction, inset / (sep + inset))
        # Any one spanning edge bounds the floor from above. Choose the
        # edge with the lowest upper endpoint. The x range over the entire
        # slab bounds the section width from above everywhere.
        floor = cut[through, :, 1].max(1).min()
        rise = np.array([outer[1].min(), inner[1].min()]) - floor
        rise_mm = np.minimum(rise_mm, np.maximum(rise, 0))
        # A seam on a mesh edge cannot be lower than the section minimum.
        rise_fraction = np.minimum(rise_fraction, np.maximum(rise, 0) / np.ptp(x))
    return {
        "passed": bool(np.all(inset_fraction <= 0.2) and np.all(rise_fraction >= 0.05)),
        "intervals": int(len(marks) - 1),
        "upperInsetFraction": inset_fraction.tolist(),
        "lowerRiseFraction": rise_fraction.tolist(),
        "lowerRiseMm": rise_mm.tolist(),
    }


def certify(body, xyz, tri, paths):
    checks = {}
    for side, sign in (("L", -1), ("R", 1)):
        length, local = foot(body, sign)
        cap = length / 3
        faces = local(xyz)[tri[np.all(xyz[tri, 0] * sign > 0, axis=1)]]
        edges = low_edges(faces[faces[:, :, 1].min(1) <= cap], cap)
        rails = (
            local(xyz[paths["footOuter-" + side]]),
            local(xyz[paths["footInner-" + side]][::-1]),
        )
        checks[side] = bound(edges, rails, 0.2 * length, 0.84 * length, cap)
    return checks

"""Exact panel boundary distances in a projected, one-to-one front chart.

Compute the whole disc reaching a label change, as opposed to perturbations
along isolated rays. The quantities concern the *given* registration only.
They provide no bound on the camera model or the flat pose.
"""

import numpy as np
from verify import norm, dot, require


def boundaries(faces, xy, owners):
    """Edges of the visible chart or of the partition into material panels."""
    edges = np.stack([faces, np.roll(faces, -1, axis=1)], axis=2).reshape(-1, 2)
    labels = np.repeat(owners, 3)
    a, b = np.sort(edges, axis=1).T
    order = np.lexsort((b, a))
    start = np.r_[True, (np.diff(a[order]) != 0) | (np.diff(b[order]) != 0)]
    rows = np.flatnonzero(start)
    count = np.diff(np.r_[rows, len(order)])
    require((count <= 2).all(), "non-manifold front chart")
    one = order[rows]
    two = order[rows + count - 1]
    twin = count == 2
    require(np.array_equal(edges[one[twin]], edges[two[twin], ::-1]), "front chart orientation")
    mask = (~twin) | (labels[one] != labels[two])
    segments = xy[edges[one[mask]]]
    require(
        len(segments) > 0 and (norm(segments[:, 0] - segments[:, 1]) > 0).all(),
        "missing region edges",
    )
    return segments, (~twin)[mask]


def radius(q, segments):
    v = segments[:, 1] - segments[:, 0]
    a = q - segments[:, 0]
    nearest = segments[:, 0] + v * np.clip(dot(a, v) / dot(v, v), 0, 1)[:, None]
    length = norm(nearest - q)
    idx = length.argmin()
    return float(length[idx]), nearest[idx], int(idx)


def capsule_intervals(start, end, boundary, r):
    """Parameter intervals within r of any closed segment.

    A segment's r-neighbourhood is the union of its rectangle and a disc
    about each endpoint. Intersect with the infinite query line, then
    clip, sort and merge on [0,1]. Tangencies have zero arclength.
    """
    v = end - start
    size = v @ v
    require(size > 0 and r > 0, "invalid capsule query")
    use = (
        (boundary.max(1) + r >= np.minimum(start, end))
        & (boundary.min(1) - r <= np.maximum(start, end))
    ).all(1)
    b = boundary[use]
    if not len(b):
        return []
    axis = b[:, 1] - b[:, 0]
    length = norm(axis)
    require(length.min() > 0, "degenerate region boundary")
    e = axis / length[:, None]
    # Coordinates of the query in each rectangle's local basis.
    basis = np.stack((e, e[:, ::-1] * [-1, 1]), axis=1)
    u = np.einsum("nkj,nj->nk", basis, start - b[:, 0])
    slope = basis @ v
    lo = np.array([0.0, -r])
    hi = np.c_[length, np.full_like(length, r)]
    fixed = np.abs(slope) < 1.0e-12
    miss = (fixed & ((u < lo) | (u > hi))).any(1)
    denom = np.where(fixed, 1.0, slope)
    x = (lo - u) / denom
    y = (hi - u) / denom
    left = np.where(fixed, -np.inf, np.minimum(x, y)).max(1)
    right = np.where(fixed, np.inf, np.maximum(x, y)).min(1)
    # End discs. Project each centre onto the query line.
    delta = b.reshape(-1, 2) - start
    at = (delta @ v) / size
    offset = delta - at[:, None] * v
    span = np.sqrt(np.maximum(0.0, r * r - dot(offset, offset)) / size)
    low = np.maximum(0.0, np.r_[left[~miss], at - span])
    high = np.minimum(1.0, np.r_[right[~miss], at + span])
    merged = []
    for a, b in sorted(zip(low[low < high], high[low < high])):
        if not merged or merged[-1][1] < a:
            merged.append([a, b])
        else:
            merged[-1][1] = max(b, merged[-1][1])
    return merged


def robust_length(runs, boundary, r):
    total = 0.0
    for a, b in runs:
        length = norm(a - b)
        if length < 1e-10:
            continue
        uncertain = sum(y - x for x, y in capsule_intervals(a, b, boundary, r))
        require(-1.0e-10 <= uncertain <= 1 + 1.0e-10, "invalid interval union")
        total += float(length * max(0.0, 1.0 - uncertain))
    return total

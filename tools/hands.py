"""Hand landmarks are defined once on the bind pose and the paper template.
No input artwork, sample-specific labels or wearer dimensions enter this step.
"""

from itertools import pairwise

import numpy as np
from scipy.spatial import cKDTree


def joints(weights):
    with np.load(weights) as g:
        p = g["template_joint_positions"] * 100
        names = list(g["joint_names"])
    # Same temporary sleeve rotation as shell.py.
    x, y, _ = p.T
    a = -np.radians(16)
    u, r = abs(x) - 17.6, y - 137.1
    p[:, 0] = np.sign(x) * (17.6 + u * np.cos(a) - r * np.sin(a))
    p[:, 1] = 137.1 + r * np.cos(a) + u * np.sin(a)
    return {
        sign: np.array(
            [
                [p[names.index(f"{side}_hand_{name}_{i}")] for i in range(1, 5)]
                for name in ("thumb", "index", "middle", "ring", "pinky")
            ]
        )
        for sign, side in ((-1, "right"), (1, "left"))
    }


def separate(points, bones):
    axis = (bones[:, -1] - bones[:, 0]).mean(0)
    across = bones[0].mean(0) - bones[-1].mean(0)
    normal = np.cross(across, axis)
    normal /= np.linalg.norm(normal)
    if normal[0] < 0:
        normal = -normal
    start = bones[:, :-1].reshape(-1, 3)
    vec = np.diff(bones, axis=1).reshape(-1, 3)
    delta = points[:, None, :] - start
    u = np.clip((vec * delta).sum(-1) / (vec * vec).sum(1), 0, 1)
    u[:, ::3] = np.minimum(1, (vec * delta).sum(-1)[:, ::3] / (vec * vec).sum(1)[::3])
    off = delta - u[:, :, None] * vec
    d = (off * off).sum(-1)
    weights = np.exp(-d / 2)
    height = ((off @ normal) * weights).sum(-1) / weights.sum(-1)
    return height > 0


# Tip and inter-finger landmarks in the paper reference, index through pinky.
marks = {
    "A": np.array(
        [
            [205, 688],
            [192, 689],
            [176, 700],
            [160, 687],
            [149, 688],
            [137, 673],
            [124, 666],
        ]
    ),
    "C": np.array(
        [
            [402, 512],
            [391, 507],
            [365, 489],
            [346, 498],
            [333, 500],
            [318, 522],
            [308, 528],
        ]
    ),
}


def stitch(xyz, seed, faces, rim, tips, key, boundary):
    # Identify the distal joint at the A/C perimeter for each of the four fingers.
    loc = np.linalg.norm(xyz[rim][None, :, :] - tips[:, None, :], axis=-1)
    pos = loc.argmin(1)
    assert loc.min(1).max() < 0.9
    step = 1 if ((pos[1] - pos[0]) % len(rim)) < len(rim) / 2 else -1
    pos = ((pos - pos[0]) * step) % len(rim) + pos[0] * step
    assert all(np.diff(pos) > 0)
    alias = np.arange(len(xyz))
    landmarks = []
    fins = []

    for lo, hi in pairwise(pos):
        ar = rim[(step * np.arange(lo, hi + 1)) % len(rim)]
        n = len(ar) - 1

        # Fold both sides of the slit onto identical print positions.
        def merge(z, count, ar=ar, alias=alias):
            q = alias.copy()
            q[ar[z + 1 : z + count + 1]] = ar[z - count : z][::-1]
            t = q[faces]
            if (np.diff(np.sort(t, axis=1), axis=1) == 0).any():
                return
            e = t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
            _, c = np.unique(np.min(e, 1) * len(q) + np.max(e, 1), return_counts=True)
            if c.max() == 2:
                return q

        best = None
        for z in range(3, n - 2):
            height = xyz[ar[z], 1]
            count = min(z, n - z) - 2
            if height < xyz[ar, 1].max() - 1.8:
                continue
            q = merge(z, count)
            if q is not None:
                score = height + 0.19 * count
                if best is None or score > best[0]:
                    best = score, q, z, count
        assert best is not None
        _, alias, z, count = best
        fins.append(ar[z - count : z + 1])
        landmarks.extend([ar[0], ar[z - count]])

    landmarks.append(ar[-1])
    points = marks[key[0]].copy()
    if key.endswith("R"):
        points[:, 0] = 1174 - points[:, 0]
    ids, rev = np.unique(alias, return_inverse=True)
    flat = rev[faces]
    (rim,) = boundary(flat)
    guide = seed[ids].copy()
    guide[rev[landmarks]] = points
    for i, branch in enumerate(fins):
        start = points[2 * i + 1]
        delta = 1 if key[0] == "C" else -1
        guide[rev[branch]] = start + np.linspace(0, 1, len(branch))[:, None] * [
            0,
            delta * 54,
        ]
    return flat, rim, guide, (rev[landmarks], points)


def align(t, s, path, rim, anchors):
    nodes, points = anchors
    x = np.array([np.where(rim == i)[0][0] for i in nodes])
    y = cKDTree(path).query(points)[1]
    length = s[-1]
    if (x[1] - x[0]) % len(rim) > len(rim) / 2:
        x = x[::-1]
        y = y[::-1]
    x = (x - x[0]) % len(rim) + x[0]
    assert (np.diff(x) > 0).all()
    y = (s[y] - s[y[0]]) % length + s[y[0]]
    assert (np.diff(y) > 0).all()
    temp = t[(np.arange(len(t)) + x[0]) % len(t)]
    temp = (temp - temp[0]) % length
    stop = x[-1] - x[0]
    start = stop + 1
    # Bound the influence on arm and wrist placement.
    temp[: stop + 1] = np.interp(np.arange(stop + 1), x - x[0], y)
    offset = y[0]
    forig = (t[x[0]] - offset + length / 2) % length - length / 2 + offset
    p = temp[start:] + forig
    margin = (y[0] + length - y[-1]) / (len(p) + 1) * 0.3
    low = y[-1] + margin * np.arange(1, len(p) + 1)
    high = y[0] + length - margin * np.arange(len(p), 0, -1)
    temp[start:] = np.clip(p, low, high)
    assert (np.diff(temp) > 0).all()
    temp = np.roll(temp, x[0])
    return (temp - temp[0]) % length + temp[0]

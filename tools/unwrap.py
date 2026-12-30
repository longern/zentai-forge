"""Mark anatomical charts on the closed GNM-derived garment.
These are registration guides for pack.py, not final print coordinates.
Run after shell.py. The fit and template geometry are in centimetres.
"""

import sys

import numpy as np
import scipy.sparse as sp
from hands import joints, separate
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

data = np.load(sys.argv[1])
# Keep labels, cuts and harmonic coordinates tied to the published atlas.
v, f = data["atlas"], data["f"]
x, y, z = v[f].mean(axis=1).T
side = np.sign(x).astype(int)
a = abs(x)
arm = (a - 17.6) * 0.49 - (y - 137.1) * 0.871
rad = (a - 17.6) * 0.871 + (y - 137.1) * 0.49
# Signed labels. Each patch needs a single boundary for the harmonic solve.
lab = np.where(z > 2.1, 1, side * np.where(y >= 104, 2, 3))
hood = y > 140 + np.maximum(0, a - 5) * 0.95
lab[hood] = (side * np.where(z > 2.2, 4, 13))[hood]
leg = y < 79
lab[leg] = (
    side
    * np.where(z > np.interp(y, [0, 8, 34, 46, 70], [0, -4.3, -4.2, -1.2, 2]), 5, 6)
)[leg]
lab[y < 2.48] = 7 * side[y < 2.48]
sleeve = (a > 17.9 - 0.16 * (y - 136)) & (y > 72)
lab[sleeve] = (
    side
    * np.where(rad > np.interp(arm, [0, 15, 31, 50], [0.35, -1.18, -1.18, -0.2]), 9, 10)
)[sleeve]
hand = sleeve & (arm > 52.5)
bones = joints(sys.argv[3])
for side0 in [-1, 1]:
    selected = hand & (side == side0)
    faces0 = np.stack((a[selected], y[selected], z[selected]), axis=1)
    lab[selected] = side0 * np.where(
        separate(faces0, bones[side0][1:] * [side0, 1, 1]), 11, 12
    )
thumb = sleeve & (a < 43.95) & (z > 9.6) & (y < 92.4)
lab[thumb] = (side * np.where(a > 42.25, 8, 14))[thumb]
# Keep the largest connected component of each label, flood-fill stray facets.
e = np.stack((f, np.roll(f, -1, axis=1)), axis=2).reshape(-1, 2)
order = np.lexsort(np.sort(e, axis=1).T).reshape(-1, 2) // 3
neighbours = sp.coo_matrix((np.ones(len(order)), order.T), shape=(len(f),) * 2).tocsr()
neighbours += neighbours.T
neigh = neighbours.indices.reshape(-1, 3)


def clean():
    for key in np.unique(lab):
        ids = np.where(lab == key)[0]
        _n, cc = connected_components(neighbours[ids][:, ids])
        lab[ids[cc != np.bincount(cc).argmax()]] = 0
    while (lab == 0).any():
        idx = np.where(lab == 0)[0]
        choices = lab[neigh[idx]]
        lab[idx] = choices[np.arange(len(idx)), np.argmax(abs(choices) > 0, axis=1)]


clean()


def boundary(faces):
    edges = np.stack((faces, np.roll(faces, -1, axis=1)), axis=2).reshape(-1, 2)
    _ue, id, cnt = np.unique(
        np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True
    )
    return edges[id[cnt == 1]]


for key in np.unique(lab):
    faces = f[lab == key]
    b = boundary(faces)
    n = len(np.unique(faces))
    assert n - (len(faces) + len(b)) // 2 == 1 and len(b) == len(np.unique(b[:, 0])), (
        f"Invalid disk {key}"
    )

# Four garment landmarks per patch, ordered as upper-left, upper-right,
# lower-right, lower-left. Mirror these landmarks on the opposite side.
corners = {
    1: [[-8.6, 143, 2], [8.6, 143, 2], [20, 80, 2], [-20, 80, 2]],
    2: [[0, 140, -7], [16.6, 143, 2], [16, 104, 2], [0, 104, -7]],
    3: [[0, 104, -7], [16, 104, 2], [20, 80, 2], [0, 79, -7]],
    4: [[6, 167, 2], [0, 170, 5], [0, 140, 8], [8, 144, 2]],
    13: [[0, 169, -1], [6, 167, 2], [8, 144, 2], [0, 140, -7]],
    5: [[0, 76, 2], [20, 80, 2], [22, 2, 0], [14, 2, 0]],
    6: [[20, 80, 2], [0, 76, 2], [14, 2, 0], [22, 2, 0]],
    7: [[17, 2, 12], [23, 2, 12], [20, 2, -9], [15, 2, -9]],
    8: [[42, 86, 14], [42, 87, 15], [42, 92, 10], [42, 89, 10]],
    14: [[42, 86, 14], [42, 87, 15], [42, 92, 10], [42, 89, 10]],
    9: [[18, 136, 6], [18, 136, -8], [43, 91, 1], [43, 91, 10]],
    10: [[18, 136, -8], [18, 136, 6], [43, 91, 10], [43, 91, 1]],
    11: [[43, 91, 10], [43, 91, 1], [48, 79, 4], [49, 78, 11]],
    12: [[49, 78, 11], [48, 79, 4], [43, 91, 1], [43, 91, 10]],
}


def unwrap(points, faces, marks):
    pairs = boundary(faces)
    links = dict(pairs.tolist())
    assert len(links) == len(pairs)
    start = next(iter(links))
    b = [start]
    while links[b[-1]] != start:
        b.append(links[b[-1]])
    assert len(b) == len(pairs)
    b = np.array(b)
    at = np.linalg.norm(points[b][None, :, :] - marks[:, None, :], axis=2).argmin(
        axis=1
    )
    b = np.roll(b, -at[0])
    at = (at - at[0]) % len(b)
    if at[1] > at[3]:
        b = b[(-np.arange(len(b))) % len(b)]
        at = (-at) % len(b)
    assert (np.diff(at) > 0).all(), at
    uv = np.zeros((len(points), 2))
    square = np.array([[0.015, 0.015], [0.985, 0.015], [0.985, 0.985], [0.015, 0.985]])
    for j, (lo, hi) in enumerate(zip(at, [*at[1:], len(b)])):
        edge = b[np.arange(lo, hi + 1) % len(b)]
        lengths = np.linalg.norm(np.diff(points[edge], axis=0), axis=1)
        t = np.r_[0, lengths.cumsum()] / lengths.sum()
        direction = square[(j + 1) % 4] - square[j]
        uv[edge] = (
            square[j]
            + t[:, None] * direction
            + 0.014
            * np.sin(np.pi * t[:, None])
            * np.array([direction[1], -direction[0]])
        )
    # Positive mean value weights give a bijection onto a convex patch.
    i, j, k = faces.T
    row = np.r_[i, j, k]
    col = np.r_[j, k, i]
    other = np.r_[k, i, j]
    a = points[col] - points[row]
    b2 = points[other] - points[row]
    norm = np.linalg.norm(a, axis=1)
    cosine = np.sum(a * b2, axis=1) / (norm * np.linalg.norm(b2, axis=1))
    weights = np.tan(np.arccos(np.clip(cosine, -0.9999999, 0.9999999)) * 0.5)
    graph = sp.coo_matrix(
        (
            np.r_[weights / norm, weights / np.linalg.norm(b2, axis=1)],
            (np.r_[row, row], np.r_[col, other]),
        ),
        shape=(len(points),) * 2,
    ).tocsr()
    mat = sp.diags(graph.sum(axis=1).A1) - graph
    inside = np.setdiff1d(np.arange(len(points)), b)
    uv[inside] = spsolve(mat[inside][:, inside], -mat[inside][:, b] @ uv[b])
    return uv


if len(sys.argv) > 2:
    # Vertex indirection welds normals across cuts. Each draw vertex stores
    # source ID, signed atlas chart and two local coordinates.
    rows = []
    indices = []
    offset = 0
    for key in np.unique(lab):
        ids, idx = np.unique(f[lab == key].ravel(), return_inverse=True)
        idx = idx.reshape(-1, 3)
        landmarks = np.array(corners[abs(key)]) * [np.sign(key), 1, 1]
        uv = unwrap(v[ids], idx, landmarks)
        rows.append(
            np.column_stack((ids, np.full(len(ids), key + 16), np.round(uv * 65535)))
        )
        indices.append(idx + offset)
        offset += len(ids)
    assert offset < 65536
    with open(sys.argv[2], "wb") as file:
        np.array([len(v), offset, len(f) * 3], dtype="<u4").tofile(file)
        data["v"].astype("<f4").tofile(file)
        np.vstack(rows).astype("<u2").tofile(file)
        np.vstack(indices).astype("<u2").tofile(file)

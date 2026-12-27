"""Prevent inverted UVs and check mapped boundaries before packing the mesh."""

from scipy.optimize import minimize
from scipy.spatial import cKDTree
import sys
from matplotlib.path import Path
import re, json
import numpy as np


def outline(key):
    d = json.load(open("src/engine/regions.json"))[key]
    pts = []
    for cmd, s in re.findall("([MCLZ])([^MCLZ]+)", d):
        p = np.fromstring(s, sep=" ").reshape(-1, 2)
        if cmd == "C":
            t = np.linspace(0, 1, 81)[1:, None]
            pts.extend(
                pts[-1] * (1 - t) ** 3
                + 3 * p[0] * t * (1 - t) ** 2
                + 3 * p[1] * t * t * (1 - t)
                + p[2] * t**3
            )
        else:
            pts.extend(p)
    return Path(pts)


def name(key):
    return (
        "M"
        if abs(key) in [1, 3, 4, 5, 6]
        else {
            13: "E",
            14: "D",
            2: "E",
            7: "B",
            8: "D",
            9: "A",
            10: "A",
            11: "A",
            12: "C",
        }[abs(key)]
        + ("-R" if key > 0 else "-L")
    )


def fix(p, tri, mask):
    # Smoothly constrain the UV triangle signed area while minimizing
    # displacement from the reference fit. Coordinates are in atlas pixels.
    i, j, k = tri.T

    def area(q):
        a, b, c = q[i], q[j], q[k]
        return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (
            c[:, 0] - a[:, 0]
        )

    sign = np.sign(area(p).sum())
    tree = cKDTree(mask.vertices)
    q = p.copy()
    for it in range(4):
        outside = ~mask.contains_points(q)
        if outside.any():
            d, ind = tree.query(q[outside])
            edge = mask.vertices[ind]
            p[outside] = edge + (edge - q[outside]) / np.maximum(d[:, None], 0.1) * 2
            q[outside] = p[outside]
        if it and (sign * area(q) > 0.0001).all() and not outside.any():
            break

        def objective(flat):
            v = flat.reshape(-1, 2)
            det = area(v)
            bad = sign * det < 0.26
            a, b, c = tri[bad].T
            indices = np.concatenate((a, b, c))
            opposite = v[np.r_[b, c, a]] - v[np.r_[c, a, b]]
            deriv = opposite[:, ::-1] * [1, -1]
            gap = sign * det[bad] - 0.26
            scale = 10 ** (2 + it)
            wt = np.tile(sign * gap * scale, 3)
            delta = v - p
            grad = delta + np.stack(
                [
                    np.bincount(indices, weights=wt * val, minlength=len(v))
                    for val in deriv.T
                ],
                axis=1,
            )
            return 0.5 * ((delta**2).sum() + scale * (gap**2).sum()), grad.ravel()

        q = minimize(
            objective,
            q.ravel(),
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 400, "ftol": 1e-11},
        ).x.reshape(-1, 2)
    return q, (area(q) * sign <= 0).sum(), (~mask.contains_points(q)).sum()


source, atlas, dest = sys.argv[1:]
n, k, l = map(int, np.fromfile(source, dtype="<u4", count=3))
f = np.fromfile(source, offset=12 + n * 12 + k * 8, dtype="<u2").reshape(-1, 3)
data = np.fromfile(source, offset=12 + n * 12, count=k * 4, dtype="<u2").reshape(-1, 4)
lab = data[f[:, 0], 1].astype(int) - 16
uv = np.fromfile(atlas, dtype="<f4").reshape(-1, 2) * [1200, 1600]
for key in np.unique(lab):
    ids, tri = np.unique(f[lab == key].ravel(), return_inverse=True)
    uv[ids], flip, miss = fix(uv[ids], tri.reshape(-1, 3), outline(name(key)))
    assert flip == 0 and miss == 0, f"Invalid atlas {key}"

# A convex initial embedding and the signed-area constraints control local
# folds. Also check the final binary precision and all pairs of seam edges.
uv = (uv / [1200, 1600]).astype("<f4") * [1200, 1600]


def det(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


p, q, r = uv[f].transpose(1, 0, 2)
assert np.all(det(q - p, r - p) < 0), "Reversed UV winding"
edges = np.stack((f, np.roll(f, -1, axis=1)), axis=2).reshape(-1, 2)
_, first, cnt = np.unique(
    np.sort(edges, axis=1), axis=0, return_index=True, return_counts=True
)
boundary = first[cnt == 1]
A, B = uv[edges[boundary]].transpose(1, 0, 2)
for a, b in zip(A, B):
    crossed = (det(a - b, A - a) * det(a - b, B - a) < 0) & (
        det(A - B, a - A) * det(A - B, b - A) < 0
    )
    assert not crossed.any(), "Crossing seam edges"
for key in np.unique(lab):
    select = lab[boundary // 3] == key
    t = np.linspace(0.02, 0.98, 10)[None, :, None]
    sample = A[select, None, :] + (B - A)[select, None, :] * t
    assert outline(name(key)).contains_points(sample.reshape(-1, 2)).all(), (
        f"Out of bounds {key}"
    )
with open(dest, "wb") as out:
    with open(source, "rb") as src:
        out.write(src.read(12 + n * 12))
    (uv / [1200, 1600]).astype("<f4").tofile(out)
    data[:, 0].tofile(out)
    f.tofile(out)

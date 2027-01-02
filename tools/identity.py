"""Compress GNM v4's posed identity subspace for anthropometric fitting.

The original 352-component vertex basis is linear. The Jacobian of each
measurement at the rest surface is sparse. Projecting before shipping avoids
sending unused face, skeleton and expression modes to every browser.
"""

import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree
from stance import pose_surface

weights, garment, dest = sys.argv[1:]
n, k, l = map(int, np.fromfile(garment, dtype="<u4", count=3))
v = (
    np.fromfile(garment, offset=12, count=n * 3, dtype="<f4")
    .reshape(-1, 3)
    .astype(float)
)
ids = np.fromfile(garment, offset=12 + n * 12, count=4 * k, dtype="<u2").reshape(-1, 4)[
    :, 0
]
f = ids[np.fromfile(garment, offset=12 + n * 12 + k * 8, count=l, dtype="<u2")].reshape(
    -1, 3
)
edges = np.c_[f.ravel(), np.roll(f, -1, axis=1).ravel()]
adj = sp.coo_matrix((np.ones(len(edges)), edges.T), shape=(n, n)).tocsr()
smooth = 0.5 * (sp.eye(n) + adj.multiply(1 / adj.sum(axis=1)))
# Undo the temporary sleeve rotation used to separate the sleeve UV charts.
# Invert the same smooth blend as tools/shell.py, reusing the triangle IDs.
x, y, z = v.T.copy()
u, w = abs(x) - 17.6, y - 137.1
ax, ay = abs(x), y
for _ in range(24):
    t = np.clip((ax - 15.1 + (ay - 136) * 0.09) / 10, 0, 1)
    angle = np.radians(16) * t * t * (3 - 2 * t)
    ax, ay = (
        17.6 + u * np.cos(angle) - w * np.sin(angle),
        137.1 + w * np.cos(angle) + u * np.sin(angle),
    )
unposed = np.c_[np.sign(x) * ax, ay, z]
with np.load(weights, allow_pickle=False) as d:
    assert d["variant"] == "body" and float(d["version"]) == 4.0
    p = d["template_vertex_positions"] * 100
    skin = d["vertex_groups"][list(d["vertex_group_names"]).index("skin")] > 0.5
    basis = d["vertex_identity_basis"][:, skin, :] * 100
    skel = d["skeletal_pca_mapping"].astype(float)
# Transfer the neutral shape modes to the closed surface by smooth local binding.
dist, index = cKDTree(p[skin]).query(unposed, k=6)
weight = 1 / (0.10 + dist**2) ** 1.4
weight /= weight.sum(axis=1)[:, None]
bind = sp.coo_matrix(
    (weight.ravel(), (np.repeat(np.arange(n), 6), index.ravel())), shape=(n, skin.sum())
).tocsr()
bind = smooth @ smooth @ bind
# Keep the UV cuts in bind space. Fit lengths and circumferences only after
# the skeleton and all shape directions have been posed together.
with np.load(weights, allow_pickle=False) as d:
    rest, basis = pose_surface(d, skin, bind, unposed, basis)
floor = rest[:, 1].min()
rest[:, 1] -= floor
x, y, z = rest.T
# Linear measurement functionals: exact distances for landmarks, analytic
# derivative of the section perimeter for girths. Ring intersections use
# barycentric positions on template edges, not the nearest vertex.
measures = {}


def ring(name, h, mask, coord=y, lat=x, depth=z):
    i, j = edges.astype(int).T
    keep = (coord[i] < h) & (coord[j] >= h) & mask[i] & mask[j]
    i, j = i[keep], j[keep]
    t = (h - coord[i]) / (coord[j] - coord[i])
    coords = np.c_[lat, depth]
    sample = (1 - t[:, None]) * coords[i] + t[:, None] * coords[j]
    order = np.argsort(np.arctan2(*(sample - sample.mean(axis=0)).T))
    measures[name] = np.c_[i, j, t][order]


def line(name, i, j):
    measures[name] = np.array([[i, i, 0], [j, j, 0.0]])


def near(xyz):
    return np.linalg.norm(unposed - xyz, axis=1).argmin()


line("height", y.argmin(), y.argmax())
ring("head", 162, abs(x) < 12)
ring("chest", 122, abs(x) < 19)
ring("waist", 110, abs(x) < 21)
ring("hip", 86, abs(x) < 22)
left = near([-20, 143, 0])
right = near([20, 143, 0])
line("shoulder", left, right)
# Wrist centre, averaged over the section.
line("arm", right, near([52.4, 102, 3]))
groin = np.where(abs(x) < 0.8, y, 200).argmin()
line("inseam", y.argmin(), groin)
ring("neck", 147, abs(x) < 12)
# Keep arm sections at the same material landmarks used by the sleeve charts.
sx, sy, _ = v.T
along = (sx - 17.6) * 0.49 - (sy - 137.1) * np.sqrt(1 - 0.49**2)
across = (sx - 17.6) * np.sqrt(1 - 0.49**2) + (sy - 137.1) * 0.49
for key, h in [("bicep", 16), ("wrist", 49)]:
    ring(key, h, (sx > 15) & (across > -8), along, across)
for key, h in [("thigh", 71), ("calf", 35), ("ankle", 13)]:
    ring(key, h, (x > 0) & (x < 26))
foot = np.where((x > 0) & (y < 8))[0]
line("foot", foot[z[foot].argmin()], foot[z[foot].argmax()])


# Preserve the original 15 directions so saved measurements reproduce the
# same GLB. New sections are located in the same reference pose.
original = len(measures)
for key, h in [("underbust", 116), ("abdomen", 101), ("highHip", 95)]:
    ring(key, h, abs(x) < 21)
for key, h in [("elbow", 24), ("forearm", 30)]:
    ring(key, h, (sx > 15) & (across > -8), along, across)
for key, h in [("midThigh", 60), ("knee", 46)]:
    ring(key, h, (x > 0) & (x < 26))
ring("ball", 7, (x > 0) & (y < 10), z, x, y)
forefoot = foot[(z[foot] > 4) & (z[foot] < 11)]
line("footWidth", forefoot[x[forefoot].argmin()], forefoot[x[forefoot].argmax()])
tip = np.where(sx > 45, along, 0).argmax()
line("hand", tip, tip)
line("upperArm", right, right)
line("waistHeight", y.argmin(), y.argmin())
line("kneeHeight", y.argmin(), y.argmin())
# Substitute the centre of a measured section for an endpoint. The same
# constraints are applied to each fitted surface in mesh.ts.
centres = {
    "arm": "wrist",
    "hand": "wrist",
    "upperArm": "elbow",
    "waistHeight": "waist",
    "kneeHeight": "knee",
}
axes = {
    "height": 1,
    "inseam": 1,
    "shoulder": 0,
    "foot": 2,
    "footWidth": 0,
    "waistHeight": 1,
    "kneeHeight": 1,
}


def sample(line):
    a, b, t = line.T
    return sp.coo_matrix(
        (np.r_[1 - t, t], (np.tile(np.arange(len(t)), 2), np.r_[a, b].astype(int))),
        shape=(len(t), n),
    ).tocsr()


def measurement(key, line):
    mat = sample(line)
    if key in centres:
        mat = sp.vstack(
            [mat[:1], sp.csr_matrix(sample(measures[centres[key]]).mean(axis=0))]
        )
    p = mat @ rest
    if len(p) == 2:
        dim = axes.get(key)
        delta = p[1] - p[0]
        if dim is not None:
            delta[np.arange(3) != dim] = 0
        size = np.linalg.norm(delta)
        g = np.outer([-1, 1], delta / size)
    else:
        d = p - np.roll(p, 1, axis=0)
        length = np.linalg.norm(d, axis=1)
        size = length.sum()
        t = d / length[:, None]
        g = t - np.roll(t, -1, axis=0)
    return size, mat.T @ g


values, gradients = zip(*(measurement(k, m) for k, m in measures.items()))
gradient = np.stack(gradients)
jac = gradient.reshape(len(values), -1) @ basis.reshape(len(basis), -1).T
# GNM's correlated skeleton prior. Other identity coefficients are unit normal.
prior = np.eye(len(basis))
prior[:61, :61] = skel.T @ skel
tol = np.array(
    [
        0.15,
        0.22,
        0.40,
        0.40,
        0.40,
        0.33,
        0.30,
        0.30,
        0.35,
        0.25,
        0.24,
        0.40,
        0.28,
        0.27,
        0.18,
        0.40,  # underbust
        0.40,  # abdomen
        0.40,  # high hip
        0.24,  # elbow
        0.24,  # forearm
        0.33,  # mid thigh
        0.28,  # knee
        0.23,  # ball girth
        0.14,  # forefoot width
        0.18,  # hand length
        0.25,  # upper arm length
        0.30,  # waist height
        0.25,  # knee height
    ]
)
# For a subset S the normal equations only involve gram[S,S]. Factor
# the fixed basis once, leaving a small change of coordinates for the web.
# Block elimination keeps the leading projected modes identical to v1.
gram = jac @ prior @ jac.T + np.diag(tol**2)
mapping = gram.copy()
mapping[original:, :original] = 0
mapping[original:, original:] -= gram[original:, :original] @ np.linalg.solve(
    gram[:original, :original], gram[:original, original:]
)
project = prior @ jac.T @ np.linalg.inv(mapping)
# Associativity gives the same identity as applying the regularized linear
# fit to 352 weights, followed by the posed garment basis.
modes = (project.T @ basis.reshape(len(basis), -1)).reshape(len(values), -1, 3)
meta = {
    "names": list(measures),
    "axes": axes,
    "centres": centres,
    "gram": gram.round(10).tolist(),
    "mapping": mapping.round(10).tolist(),
    "reference": values,
    "landmarks": {k: line.round(6).tolist() for k, line in measures.items()},
}
out = Path(dest)
out.mkdir(exist_ok=True, parents=True)
(out / "measurements.json").write_text(json.dumps(meta, separators=(",", ":")))
print("rest", np.round(values, 2))
print("modes", np.max(abs(modes), axis=(1, 2)).round(2))

with open(out / "basis.bin", "wb") as file:
    rest.astype("<f4").tofile(file)
    assert np.max(np.abs(modes)) < 4
    np.round(modes * 8191).astype("<i2").tofile(file)

# Use the very same fitted identity for a second surface. No voxelization,
# garment UV cuts or smoothing on the skin. Keep the outer eyes so that
# looking through an open hood does not expose empty eye sockets.
with np.load(weights, allow_pickle=False) as d:
    exterior = skin | (
        d["vertex_groups"][list(d["vertex_group_names"]).index("eye_exteriors")] > 0.5
    )
    triangles = d["triangles"]
    faces = (exterior.cumsum() - 1)[triangles[exterior[triangles].all(axis=1)]]
    body, directions = pose_surface(
        d,
        exterior,
        sp.eye(exterior.sum(), format="csr"),
        p[exterior].astype(float),
        d["vertex_identity_basis"][:, exterior, :] * 100,
    )
body[:, 1] -= floor
changes = project.T @ directions.reshape(len(directions), -1)
assert len(body) < 65536 and len(np.unique(faces)) == len(body)
assert np.max(np.abs(changes)) < 4
with open(out / "mannequin.bin", "wb") as file:
    file.write(b"ZFSKIN1 ")
    np.array([len(body), faces.size, len(project.T)], dtype="<u4").tofile(file)
    body.astype("<f4").tofile(file)
    np.round(changes * 8191).astype("<i2").tofile(file)
    faces.astype("<u2").tofile(file)

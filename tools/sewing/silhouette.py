"""Sensitivity to pose registration using only external contours and axes.

The continuous mapping estimates image pose, NOT strain or a revised pattern.
Its arguments exclude internal artwork points. Apply exactly the same mapping
to both disks and check all triangles again before revealing the landmarks.
"""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist

from layout import determinant, require, simple_boundary
from photo import registration, norm, root, closest, trunk_frame


def samples(curve, step):
    d = np.r_[0, np.cumsum(norm(np.diff(curve, axis=0)))]
    require(d[-1] > 0, "invalid contour")
    t = np.arange(0, d[-1], step)
    return np.vstack([np.interp(t, d, x) for x in np.asarray(curve).T]).T


def stats(distance):
    q = np.percentile(distance, [50, 95, 100])
    return dict(zip(("median", "p95", "max"), q.tolist()))


def register(x, loop, tri, axes, observed, outline, smoothness=112):
    """Robust, symmetric contour ICP with a smooth similarity prior.

    Coordinates of x are in mm with Y down. Both unobserved closing arcs at
    the top and bottom of the photo are excluded from the target samples.
    The source resampling is arclength based, independent of mesh density.
    """
    # Express the radial grid and leg split in the garment frame. Keeping
    # them in the camera frame changes the fit after a rigid table move.
    centre, F = trunk_frame(axes["torso"])
    axes = {k: (np.array(v) - centre) @ F for k, v in axes.items()}
    x = (x - centre) @ F
    paths = outline["paths"]
    key = list(axes)
    a = np.vstack([axes[k] for k in key])
    b = np.vstack([observed[k] for k in key])
    base, offset = registration(a, b)
    scale = np.sqrt(np.linalg.det(base))
    # Initialize and regularize each limb along its own axis. Without
    # intermediate stations the outer edge of a narrow limb is easily
    # attracted to the opposite, nearly parallel edge during ICP.
    t = np.linspace(0.125, 0.875, 7)[None, :, None]

    def segment(x):
        return ((1 - t) * x[::2, None] + t * x[1::2, None]).reshape(-1, 2)

    a = np.vstack((a, segment(a)))
    b = np.vstack((b, segment(b)))
    observed = np.concatenate([samples(np.asarray(p), 5) for p in paths])
    fixed = cKDTree(observed)
    rim = samples(x[np.r_[loop, loop[0]]], 5 / scale)

    # Basis positions are chosen on a regular grid covering the model.
    # Nothing about pattern or motif placement enters the fit.
    step = 126
    control = np.unique(np.rint(x / step).astype(int), axis=0) * step
    radius = 1.2 * step

    def radial(v):
        return np.exp(-cdist(v, control, metric="sqeuclidean") / (2 * radius**2))

    # A single Euclidean field couples the ankles across empty space.
    # Add one differential rotation-like mode starting below the fork
    # where the two legs have separated, with a smooth onset.
    cx, cy = axes["torso"][1]
    splitY = max(cy, x[np.abs(x[:, 0] - cx) < 6, 1].max())

    def split(v):
        z = np.maximum(0, v[:, 1] - splitY)
        side = np.sign(v[:, 0] - cx) / radius
        return side * np.where(z < 72, z * z / 144, z - 36), side * np.minimum(z / 72, 1)

    def kernel(v):
        return np.c_[radial(v), split(v)[0]]

    # Sample the prior on material, including the thin distal parts.
    # Rounding kernel centres to a grid does not ensure those coordinates
    # are on the cloth (especially between the legs).
    _, prior_ids = np.unique(np.rint(x / 31).astype(int), axis=0, return_index=True)
    probes = x[prior_ids]
    d = probes[:, None, :] - control[None, :, :]
    grad = -radial(probes)[:, :, None] * d / radius**2
    dx, dy = grad.transpose(2, 0, 1)
    dx, dy = np.c_[dx, np.zeros(len(dx))], np.c_[dy, split(probes)[1]]
    basis = kernel(rim)
    pins = kernel(a)
    # Penalize change in local scale and shear. Allow limb rotations.
    weight = smoothness / scale * np.sqrt(len(control) / len(probes))
    h = (dx.T @ dx + dy.T @ dy) * weight**2 + 0.1 * np.eye(dx.shape[1])
    anchors = np.full(len(a), 42.0)
    anchors[len(key) * 2 :] = 8.0
    # Photo axes with ends outside the frame were visually extrapolated.
    anchors[(b[:, 1] <= 0) | (b[:, 1] >= outline["height"])] *= 0.2
    h += pins.T @ (anchors[:, None] * pins)
    target = b - (a @ base + offset)
    rhs = pins.T @ (anchors[:, None] * target)
    c = np.zeros((dx.shape[1], 2))
    orig = rim @ base + offset
    for i in range(36):
        J = np.stack([dx @ c, dy @ c], 1) + base
        theta = np.arctan2(J[:, 0, 1] - J[:, 1, 0], J[:, 0, 0] + J[:, 1, 1])
        r = np.c_[np.cos(theta), np.sin(theta)] * scale
        p = np.stack([r, r[:, ::-1] * [-1, 1]], axis=1) - base
        load = rhs + weight**2 * (dx.T @ p[:, 0] + dy.T @ p[:, 1])
        if i < 5:
            c = np.linalg.solve(h, load)
            continue
        image = orig + basis @ c
        allowed = np.flatnonzero((image[:, 1] > 4) & (image[:, 1] < outline["height"] - 4))
        _, seen = fixed.query(image[allowed])
        _, that = cKDTree(image).query(observed)
        u = np.r_[allowed, that]
        v = np.r_[seen, np.arange(len(observed))]
        error = norm(image[u] - observed[v])
        w = 1 / (1 + (error / 20) ** 2)
        left = basis[u].T * w[None, :]
        c = np.linalg.solve(h + left @ basis[u], load + left @ (observed[v] - orig[u]))
    z = x @ base + offset + kernel(x) @ c
    ratio = determinant(z[tri]) / determinant(x[tri])
    require(np.isfinite(ratio).all() and ratio.min() > 0, "pose registration folded")
    require(not simple_boundary(z[loop]), "pose registration not injective")
    errors = norm((a @ base + offset + pins @ c) - b)[: 2 * len(key)]
    projected = samples(z[np.r_[loop, loop[0]]], 3)
    in_frame = projected[(projected[:, 1] >= 4) & (projected[:, 1] <= outline["height"] - 4)]
    # Evaluate singular values of the image transform separately, relative to
    # the global scale. These are not the singular values of the cloth.
    affine = np.linalg.solve(x[tri[:, 1:]] - x[tri[:, :1]], z[tri[:, 1:]] - z[tri[:, :1]])
    sv = np.linalg.svd(affine, compute_uv=False) / scale
    return z, dict(
        controls=len(control),
        lengthScaleMm=radius,
        smoothness=smoothness,
        splitY=float(splitY),
        axesPx=stats(errors),
        outOfFrame=int(len(projected) - len(in_frame)),
        outlineToModelPx=stats(cKDTree(projected).query(observed)[0]),
        modelToOutlinePx=stats(fixed.query(in_frame)[0]),
        scalePxPerMm=float(scale),
        minLocalRelativeScale=float(sv[:, 1].min()),
        maxLocalRelativeScale=float(sv[:, 0].max()),
        reversed=0,
        crossings=0,
    )


def check(data, projected, layer):
    # Wall separating geometry inputs from held out targets. Each trial
    # point uses its face on the previously split layout and the barycentric
    # weights measured in the original 1200 by 1600 reference.
    src = np.asarray(layer["x"]) * [1, -1]
    T = layer["T"]
    q = []
    for mark in data["landmarks"]:
        r = mark["ray"]
        i = T[r["face"]]
        b = np.asarray(r["bary"])
        require(np.allclose(b @ src[i], mark["flat"], rtol=0, atol=1e-6), "ray address")
        u = b @ projected[i]
        err = norm(u - mark["photo"])
        row = {k: mark[k] for k in ("name", "paper", "photo", "primary", "region")}
        row.update(expected=u.tolist(), error=float(err), visible=r["visible"])
        if "bandProjection" in mark:
            # Recover split triangle addresses for each band sample. These
            # are saved by photo.py, not nearest points in image space.
            if "bandFaces" in mark:
                path = np.einsum("bi,bij->bj", mark["bandBary"], projected[T[mark["bandFaces"]]])
                valid = mark["bandVisible"]
                near = [
                    closest(path[j : j + 2], mark["photo"])
                    for j in range(len(path) - 1)
                    if valid[j] and valid[j + 1]
                ]
                if near:
                    _, dist, point = min(near, key=lambda v: v[1])
                    row.update(distanceToVisibleBand=dist, nearestVisible=point.tolist())
                row.update(bandProjection=path.tolist(), bandVisible=valid)
        q.append(row)
    return dict(
        landmarks=q,
        allPrimaryPx=stats([m["error"] for m in q if m["primary"]]),
        visiblePrimaryPx=stats([m["error"] for m in q if m["primary"] and m["visible"]]),
        visible=sum(m["visible"] and m["primary"] for m in q),
        count=sum(m["primary"] for m in q),
    )


def run(d, axes, observed, shape):
    return register(d["x"] * [1, -1], d["b"], d["T"], axes, observed, shape)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Specify case prefix(es) without .layer.npz")
    for prefix in sys.argv[1:]:
        meta = json.loads(Path(prefix + ".layer.json").read_text())
        with np.load(prefix + ".layer.npz") as d:
            shape = json.loads((root / "outline.json").read_text())
            z, fit = run(d, meta["originalAxes"], meta["referenceAxes"], shape)
            result = check(meta, z, d)
            result.update(alignment=fit, physicalDrape=False, productionReady=False)
            np.save(prefix + ".posed.npy", z)
            Path(prefix + ".posed.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
            print(prefix, fit, result["allPrimaryPx"], result["visible"])

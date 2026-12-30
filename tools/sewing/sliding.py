"""Predict a correction of the paper from drift on a uniformly split mesh.

The zero-backing simulation reveals long-wavelength material drift. First
fit a smooth displacement field on the original, separate 2D pattern pieces,
reconciling both 3D tangents at a seam. Then apply the principal extension
constraints from both boundary conditions, on either side of closure. The
predicted change in slip is only a first order estimate, never a test result.
"""

import argparse
from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import factorized

from accept import read
from calibration import Paper, regularizer
from optimize import minim
from relief import jacobian, constraints, Inverse
from verify import normal, norm, require, xyz


@dataclass(frozen=True)
class Weights:
    goal: float = 6.25
    distance: float = 59.0
    bending: float = 10.0
    join: float = 0.9
    reach: float = 225.0
    rigidity: float = 1.1
    feed: float = 11.0


def tangents(paper, x):
    """Area-average the element tangent maps at each material vertex.

    Separate copies of an assembled node can have different tangent frames.
    Do not average frames across cuts.
    """
    q, t = paper.xy, paper.tri
    g, area = jacobian(q, t)
    n = len(q)
    M = sp.coo_matrix(
        (np.repeat(area / 3, 3), (t.ravel(), np.arange(len(t)).repeat(3))), shape=(n, len(t))
    ).tocsr()
    mass = np.bincount(t.ravel(), np.repeat(area / 3, 3), minlength=n)
    require((mass > 0).all(), "isolated material point")
    U = (g.transpose(0, 2, 1) @ x[paper.surface]).transpose(0, 2, 1)
    A = ((M @ U.reshape(len(t), 6)) / mass[:, None]).reshape(n, 3, 2)
    return sp.bsr_matrix((A, np.arange(n), np.arange(n + 1)), shape=(3 * n, 2 * n)).tocsr(), mass


def excess(B, current, weight, goal, reg):
    """Squared distance to the ball of radius goal, weighted by nodal area."""

    def cost(d):
        z = reg @ d
        val = z @ d
        dist = current + (B @ d).reshape(-1, 3)
        a = norm(dist)
        residual = np.maximum(0, a - goal)
        val += (residual**2) @ weight
        z += B.T @ (dist * (residual * weight / np.maximum(a, 1.0e-6))[:, None]).ravel()
        return val * 0.5, z

    return cost


def predict(p, x, y, settings):
    require(x.shape == y.shape == (p.weld.max() + 1, 3), "missing retained vertices")
    require(all(np.isfinite(a) and a > 0 for a in asdict(settings).values()), "invalid drift options")
    n = len(p.xy)
    B, mass = tangents(p, x)
    R, _ = regularizer(p.xy, p.tri, p.links, np.arange(n), settings.reach, settings.bending)
    H = R * settings.rigidity
    edges = np.unique(p.links.transpose(0, 2, 1).reshape(-1, 2), axis=0)
    e = edges[edges[:, 0] != edges[:, 1]]
    J = sp.coo_matrix(
        (np.tile([1.0, -1.0], len(e)), (np.arange(len(e)).repeat(2), e.ravel())), shape=(len(e), n)
    ).tocsr()
    J = sp.kron(J, sp.eye(3), format="csr") @ B
    H += settings.join * J.T @ J
    links = p.links
    v = p.xy[links[:, :, 1]] - p.xy[links[:, :, 0]]
    u = normal(v) * np.array([1.0, -1.0])[None, :, None]
    L = constraints(links.reshape(-1, 4), np.stack([-u, u], axis=2).reshape(-1, 4, 2), n)
    H += settings.feed * L.T @ L
    wt = mass / settings.distance**2
    pre = (B.T @ sp.diags(np.repeat(wt, 3))) @ B
    solve = factorized((H + pre).tocsc())
    initial = (x - y)[p.weld]
    cost = excess(B, initial, wt, settings.goal, H)
    start = np.zeros(n * 2)
    d, value = minim(cost, start, solve, 44)
    before, _ = cost(start)
    require(np.isfinite(value) and value <= before, "invalid migration estimate")
    return d.reshape(-1, 2), dict(
        settings=asdict(settings),
        maxCorrectionMm=float(norm(d.reshape(-1, 2)).max()),
        objectiveBefore=float(before),
        objective=float(value),
        maxJointDifferenceMm=float(norm((J @ d).reshape(-1, 3)).max()),
    )


def revise(block, folder, out, settings, limit, identifier=None):
    require(0.0 < limit < 0.5, "invalid design goal")
    p = Paper(block)
    # Inverse validates matching paired measurements and the correspondence
    # of the two material meshes. Require a genuine 1-to-4 subdivision.
    inv = Inverse(p.block, [folder], 9.0)
    with np.load(folder / "correspondence.npz", allow_pickle=False) as table:
        require(
            np.array_equal(np.bincount(table["parent"]), np.full(len(p.tri), 4)),
            "expected uniform split",
        )
    free = read(folder, "free")
    r = free["report"]
    require(
        r["mode"] == "balanced"
        and r["fabric"] == "CL02"
        and not r.get("adjustment")
        and r["lineNPerMPerMm"] == 180,
        "wrong calibration state",
    )
    w = p.weld.max() + 1
    for k in ("triangleAndWeights", "offsetXYZ"):
        require(np.array_equal(free["contact"][k][: 3 * w], p.block[k]), "changed binding")
    require(np.array_equal(free["paper"]["paperToSewn"][: len(p.xy)], p.weld), "changed seam")
    x = xyz(free["closed"], "xyz")[:w]
    y = xyz(free["contact"], "placedXYZ")[:w]
    delta, meta = predict(p, x, y, settings)
    q = p.xy + delta
    jacobian(q, p.tri)
    q, history = inv.propose(q, 1 + limit)
    inputs = {
        k: hashlib.sha256((folder / (k + ".trial.json")).read_bytes()).hexdigest()
        for k in ("balanced", "free")
    }
    meta.update(method="sliding", inputs=inputs, limit=limit, history=history)
    return p.store(out, q, meta, identifier or p.block["header"]["id"] + "-drift")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("block", type=Path)
    cli.add_argument("uniform", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--name")
    cli.add_argument("--plan", type=float, default=0.407)
    for key, value in asdict(Weights()).items():
        cli.add_argument("--" + key, type=float, default=value)
    args = cli.parse_args()
    weights = Weights(**{k: vars(args)[k] for k in asdict(Weights())})
    revise(args.block, args.uniform, args.out, weights, args.plan, args.name)

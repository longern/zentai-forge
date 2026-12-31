"""Shared material controls for the offline inverse design stage.

The stored pattern is a sampling of the same charts at all resolutions.
Proposals can move only the balanced 2D points. We never optimize the fitted
body, attachment coordinates, seam indices, or the acceptance predicates.
"""

from dataclasses import dataclass
from pathlib import Path
import hashlib

import numpy as np
from scipy.sparse import coo_matrix, diags, eye, kron
from scipy.sparse.csgraph import dijkstra

from accept import compare, read, write
from block import attached_position, decode, validate_export
from refine import edge_lengths
from relief import jacobian, save
from trajectory import LocalPatch
from verify import Shell, index, norm, normal, require, xyz, planar_audit


def accumulate(indices, gradients, size):
    """Scatter cell gradients into nodal coordinates."""
    return np.column_stack(
        [
            np.bincount(indices.ravel(), v.ravel(), minlength=size)
            for v in np.moveaxis(gradients, -1, 0)
        ]
    )


def stretch(F):
    """Maximum principal stretch and its derivative w.r.t. the 2 by 3 map."""
    C = F @ F.transpose(0, 2, 1)
    values, vectors = np.linalg.eigh(C)
    left = vectors[:, :, 1]
    peak = np.sqrt(values[:, 1])
    require(peak.min() > 1.0e-10, "collapsed material element")
    right = np.einsum("ni,nij->nj", left, F) / peak[:, None]
    return peak, left[:, :, None] * right[:, None, :]


def regularizer(q, t, links, ids, reach, bend):
    # Linear membrane + screened mass + discrete biharmonic bending.
    # Omit second derivatives at seam boundaries with no neighbour.
    g, a = jacobian(q, t)
    n = len(q)
    K = coo_matrix(
        (
            (g @ g.transpose(0, 2, 1) * a[:, None, None]).ravel(),
            (t.repeat(3, axis=1).ravel(), np.tile(t, (1, 3)).ravel()),
        ),
        shape=(n, n),
    ).tocsr()
    mass = np.bincount(t.ravel(), np.repeat(a / 3, 3), minlength=n)
    inv = 1 / np.maximum(1.0e-12, mass)
    inv[links.ravel()] = 0.0
    R = (K + diags(mass / reach**2) + bend**2 * (K.T @ diags(inv) @ K))[ids][:, ids]
    return kron(R, eye(2), format="csr"), kron(K[ids][:, ids], eye(2), format="csr")


def feed_cost(q, links, scale, seam, feed):
    """Symmetric per-interval length mismatch and its material gradient."""
    v = q[links[:, :, 1]] - q[links[:, :, 0]]
    lengths = norm(v)
    m = lengths[:, 0] - lengths[:, 1]
    size = lengths.sum(1)
    fraction = m / (size + 1.0e-10)
    tol = feed / (2 + feed)
    extra = fraction - np.clip(fraction, -tol, tol)
    weight = seam
    value = 0.5 * weight * (extra**2 * scale**2 + 0.045 * m**2).sum()
    sign = np.array([1.0, -1.0])
    derivative = (
        extra[:, None] * scale[:, None] ** 2 * (sign - fraction[:, None]) / size[:, None]
        + 0.045 * m[:, None] * sign
    )
    u = normal(v) * (derivative * weight)[:, :, None]
    return value, accumulate(links, np.stack([-u, u], axis=2), len(q))


def safe_fraction(origin, target, tri, links, owner, max_feed=0.15):
    """Backtrack the *entire* proposal, testing the stored float32 contour.

    Positive Jacobians by themselves allow a cut to overlap itself. Do
    not trim, repack, move seam stations or smooth isolated bad edges.
    Keep an audit of rejected steps and require a fresh physical run.
    """
    attempts = []
    for i in range(12):
        scale = 2.0 ** (-i)
        trial = (origin + scale * (target - origin)).astype(np.float32).astype(float)
        record = dict(fraction=scale)
        attempts.append(record)
        edges = trial[tri[:, 1:]] - trial[tri[:, :1]]
        record["flips"] = int((np.linalg.det(edges) >= -2.0e-7).sum())
        if record["flips"]:
            continue
        lengths = norm(trial[links[:, :, 0]] - trial[links[:, :, 1]])
        record["maxFeed"] = float((lengths.max(1) / lengths.min(1) - 1).max())
        record["rims"] = planar_audit(links.reshape(-1, 2), trial, owner)
        if not any(record["rims"].values()) and record["maxFeed"] <= max_feed:
            return trial, attempts
    raise ValueError("no admissible nonzero update of the net")


class Paper:
    def __init__(self, source):
        self.source = Path(source)
        b = self.block = decode(source)
        self.xy = b["balanced"].reshape(-1, 2)
        self.weld = b["paperToSewn"].astype(int)
        self.tri = b["index"].astype(int).reshape(-1, 3)
        self.surface = self.weld[self.tri]
        stations = [seq.astype(int).reshape(-1, 2) for _, seq in b["seams"]]
        self.links = np.vstack([np.stack([a[:-1], a[1:]], 2) for a in stations])

    def store(self, out, q, meta, template_id=None):
        out = Path(out)
        out.mkdir(exist_ok=True, parents=True)
        path = out / "candidate.zfsew"
        require(path.resolve() != self.source.resolve(), "must save a separate candidate")
        require(q.shape == self.xy.shape and np.isfinite(q).all(), "invalid proposal")
        owners = np.full(len(q), -1)
        owners[self.tri.ravel()] = np.repeat(self.block["panelPerFace"], 3)
        require(owners.min() >= 0, "missing material owner")
        q, history = safe_fraction(self.xy, q, self.tri, self.links, owners)
        meta.update(planarChecks=history, acceptedFraction=history[-1]["fraction"])
        jacobian(q, self.tri)
        save(self.source, q, path, template_id)
        other = Paper(path)
        self.check_correspondence(other)
        new = other.xy
        _, area = jacobian(new, self.tri)
        _, base = jacobian(self.xy, self.tri)
        shift = norm(new - self.xy)
        length = norm(new[self.links[:, :, 1]] - new[self.links[:, :, 0]])
        meta.update(
            fromSHA256=hashlib.sha256(self.source.read_bytes()).hexdigest(),
            toSHA256=hashlib.sha256(path.read_bytes()).hexdigest(),
            maxChangeMm=float(shift.max()),
            maxFeed=float((length.max(1) / length.min(1) - 1).max()),
            areaDeltaMm2=float(area.sum() - base.sum()),
            digitalPass=None,
            productionReady=False,
        )
        write(out / "proposal.json", meta)
        print(
            "Candidate",
            path,
            "largest change",
            meta["maxChangeMm"],
            "mm, pending full tests",
            flush=True,
        )
        return path

    def check_correspondence(self, other):
        for k in (
            "index",
            "referencePx",
            "local",
            "paperToSewn",
            "panelPerFace",
            "offsetXYZ",
            "triangleAndWeights",
        ):
            require(np.array_equal(self.block[k], other.block[k]), "incompatible calibration: " + k)
        require(np.array_equal(self.links, other.links), "incompatible needle stations")
        for k, v in self.block["header"].items():
            if k != "id":
                require(v == other.block["header"][k], "changed pattern " + k)


class Conditions:
    """Two actual paired exports, which need not have passed the screens."""

    def __init__(self, source, paper, lib):
        folder = Path(source)
        cases = [read(folder, k) for k in ("balanced", "free")]
        self.passed = compare(*cases)
        faces = paper.surface
        self.poses = []
        self.open = []
        for case in cases:
            validate_export(paper.block, case)
            r = case["report"]
            require(
                not r["customBody"]
                and r["fabric"] == "CL02"
                and r["mode"] == "balanced"
                and not r.get("adjustment")
                and r["lineNPerMPerMm"] == 180,
                "wrong calibration state",
            )
            require(np.array_equal(index(case["closed"]), faces), "different closed faces")
            self.poses.append(xyz(case["closed"], "xyz"))
            lips = xyz(case["open"], "xyz")
            require(
                len(lips) == len(paper.xy) and np.isfinite(lips).all(), "invalid free seam edges"
            )
            self.open.append(lips)
        trial = cases[0]
        self.levels = [a["level"] for a in trial["report"]["rings"]]
        self.stiffness = trial["report"]["materialNPerM"]
        self.reference = (
            np.asarray(trial["paper"]["referencePx"], dtype=float).reshape(-1, 2)
            * trial["report"]["mmPerPixel"]
        )
        contact = trial["contact"]
        self.body = Shell(lib, xyz(contact, "bodyXYZ"), index(contact, "bodyIndex"))
        self.rest = attached_position(contact, self.body.x, self.body.t)
        self.placed = xyz(contact, "placedXYZ")
        self.normals = xyz(contact, "tangentNormals")
        require(norm(self.rest - self.placed).max() < 2.0e-4, "changed registration")
        self.files = {
            k: hashlib.sha256((folder / (k + ".trial.json")).read_bytes()).hexdigest()
            for k in ("balanced", "free")
        }


@dataclass
class State:
    model: LocalPatch
    start: np.ndarray
    backing: float
    active: int

    def run(self, paper, steps):
        return self.model.forward(paper, self.start, self.backing, steps)


class Patch:
    """A material subdomain with fixed remote boundary and local support frames."""

    def __init__(
        self, paper, data, lib, sources, radius, margin, threshold, *, from_placement=False
    ):
        tri = paper.surface
        # An equilibrium restart uses the fitted obstacle and its reaction
        # frame. A fresh trajectory starts on the recorded mandrel with no
        # presumed active constraints from the previous endpoint.
        y = data.placed if from_placement else data.rest
        dist = self.dist = dijkstra(edge_lengths(y, tri), indices=sources, min_only=True)
        require(np.isfinite(dist).all(), "disconnected calibration domain")
        cells = self.cells = dist[tri].min(1) < radius
        ids, self_tri = np.unique(tri[cells], return_inverse=True)
        self.ids = ids
        t = self.t = np.ascontiguousarray(self_tri.reshape(-1, 3), np.int32)
        self.cut = paper.tri[cells]
        require(len(t) > 0, "empty local solve")
        fixed = dist[ids] >= radius - margin
        target = self.y = y[ids]
        self.states = []
        n = data.normals[ids] if from_placement else data.body.project(target)[1]
        fn = normal(n[t].sum(1))
        for k, backing in enumerate((1.5, 0.0)):
            model = LocalPatch(
                lib, t, self.cut, target, n, fn, fixed, np.zeros((len(ids), 4)), data.stiffness
            )
            start = target if from_placement else data.poses[k][ids]
            active = (
                0 if from_placement else model.contact_frame(paper.xy, start, backing, threshold)
            )
            self.states.append(State(model, start, backing, active))

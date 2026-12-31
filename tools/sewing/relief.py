"""Transfer refined contact solutions to a separate, locally relieved paper candidate.

Work in *coarse* material coordinates. Fine triangles contribute principal
stretch constraints on their parents. Both conditions and both stages are
considered. The resulting candidate is always a new, unapproved template.
It needs a fresh forward solve on every mesh level.
"""

import argparse
import gzip
import json
from pathlib import Path
import struct

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import coo_matrix, eye, kron, vstack
from scipy.sparse.linalg import factorized

from accept import read, write, compare, root
from block import decode, validate_export
from refine import fan_angles
from verify import index, norm, normal, require, xyz


def wedge_opening(block, desired, reach):
    """Spread paired re-entrant angles about the bisector with compact support.

    An excess angle produces a singular saddle at an ideal slit. Open it
    over a few millimetres, then apply the constrained inverse adjustment.
    No body label, seam names, vertex IDs or photo landmarks are consulted.
    """
    q = block["balanced"].reshape(-1, 2)
    w = block["paperToSewn"].astype(int)
    t = block["index"].reshape(-1, 3)
    angle, total = fan_angles(block, "balanced")
    edges = set(zip(t.ravel(), np.roll(t, -1, 1).ravel()))
    left = {b: a for a, b in edges if (b, a) not in edges}
    right = {a: b for b, a in left.items()}
    move = np.zeros_like(q)
    selected = []
    # Only open deep slits. Terminal darts, webs and junctions with
    # several convex rather than concave corners keep their positions.
    owner = np.full(len(q), -1)
    owner[t.ravel()] = np.repeat(block["panelPerFace"], 3)
    for v in sorted(left.keys()):
        beta = angle[v]
        if total[w[v]] <= 3 * np.pi or beta <= max(1.25 * np.pi, desired):
            continue
        selected.append(int(v))
        a, b = normal(q[left[v]] - q[v]), normal(q[right[v]] - q[v])
        e = normal(a + b)
        f = normal(b - a)
        p = q - q[v]
        r = norm(p)
        ids = np.flatnonzero((r > 1e-7) & (r < reach) & (owner == owner[v]))
        phi = np.arctan2(p[ids] @ f, -p[ids] @ e)
        distance = r[ids]
        theta = phi * (1 + (desired / beta - 1) * np.maximum(0, 1 - (distance / reach) ** 2))
        move[ids] += (
            (distance * np.sin(theta))[:, None] * f - (distance * np.cos(theta))[:, None] * e - p[ids]
        )
    return q + move, selected


def jacobian(q, t):
    d = q[t[:, 1:]] - q[t[:, :1]]
    det = np.linalg.det(d)
    require(det.max() < -1.0e-7, "reversed paper during revision")
    g = np.linalg.inv(d).transpose(0, 2, 1)
    g = np.concatenate([-g.sum(1, keepdims=True), g], 1)
    return g, -0.5 * det


def transfer(block, directories):
    """Compose all midpoint prolongations; demand the same parent and seam IDs."""
    p = eye(block["header"]["paperNodes"], format="csr")
    original = np.arange(block["header"]["faces"])
    parent = block
    for folder in directories:
        with np.load(folder / "correspondence.npz", allow_pickle=False) as c:
            edges = c["paperEdges"]
            original = original[c["parent"]]
        refined = decode(folder / "refined.zfsew")
        require(
            len(edges) + p.shape[0] == refined["header"]["paperNodes"], "incompatible parent level"
        )
        require(edges.min() >= 0 and edges.max() < p.shape[0], "parent edge")
        src = parent["balanced"].reshape(-1, 2)
        dst = refined["balanced"].reshape(-1, 2)
        # Current refinements retain exact dyadic midpoints in float64.
        # Rounding these to parent precision changes strains at narrow webs.
        expected = np.vstack((src, src[edges].mean(1)))
        if not refined["header"].get("balancedBits"):
            expected = expected.astype(np.float32)
        require(
            np.array_equal(dst, expected),
            "changed grade",
        )
        l = np.arange(len(edges)).repeat(2)
        m = coo_matrix((np.full(len(l), 0.5), (l, edges.ravel())), shape=(len(edges), p.shape[0]))
        p = vstack((p, m @ p), format="csr")
        parent = refined
    require(
        np.array_equal(block["panelPerFace"][original], parent["panelPerFace"]), "different panels"
    )
    return parent, p, original


def constraints(ids, g, size):
    col = ids[:, :, None].astype(int) * 2 + np.arange(2)
    row = np.arange(len(ids)).repeat(ids.shape[1] * 2)
    return coo_matrix((g.ravel(), (row, col.ravel())), shape=(len(ids), size * 2)).tocsr()


def stretch_rows(mesh, t, surfaces, limit, lift=None):
    """Linearise the required additional length in a principal direction."""
    inv = np.linalg.inv(mesh[t[:, 1:]] - mesh[t[:, :1]])
    for y in surfaces:
        F = inv @ y
        M = F @ F.transpose(0, 2, 1)
        hi = np.sqrt(
            0.5 * (M[:, 0, 0] + M[:, 1, 1] + np.hypot(M[:, 0, 0] - M[:, 1, 1], 2 * M[:, 0, 1]))
        )
        bad = np.flatnonzero(hi > limit + 1.0e-5)
        if not len(bad):
            continue
        G = inv[bad].transpose(0, 2, 1)
        G = np.concatenate([-G.sum(1, keepdims=True), G], 1)
        u = np.linalg.eigh(M[bad])[1][:, :, 1]
        g = np.einsum("ni,nji->nj", u, G)[:, :, None] * u[:, None, :]
        A = constraints(t[bad], g, len(mesh))
        yield (A @ lift if lift is not None else A), hi[bad] / limit - 1


class Inverse:
    def __init__(self, block, folders, reach):
        self.block = block
        self.t = t = block["index"].astype(int).reshape(-1, 3)
        self.q = q = block["balanced"].reshape(-1, 2)
        arcs = []
        for _, path in block["seams"]:
            p = path.astype(int).reshape(-1, 2)
            arcs.extend(np.stack([p[:-1], p[1:]], 2))
        self.arcs = np.array(arcs)
        # Sobolev regularisation limits changes of shape and spreads the
        # correction without a discontinuity at the refinement boundary.
        g, a = jacobian(q, t)
        K = coo_matrix(
            (
                (g @ g.transpose(0, 2, 1) * a[:, None, None]).ravel(),
                (t.repeat(3, axis=1).ravel(), np.tile(t, (1, 3)).ravel()),
            ),
            shape=(len(q), len(q)),
        ).tocsc()
        mass = np.bincount(t.ravel(), np.repeat(a / 3, 3))
        K.setdiag(K.diagonal() + mass / reach**2)
        self.solve = factorized(K)
        fine, self.P, original = transfer(block, folders)
        self.P2 = kron(self.P, eye(2), format="csr")
        keep = np.bincount(original)[original] > 1
        self.cut = fine["index"].reshape(-1, 3)[keep]
        samples = [read(folders[-1], key) for key in ("balanced", "free")]
        compare(*samples)
        self.surfaces = []
        for case in samples:
            validate_export(fine, case)
            require(not case["report"]["customBody"], "expected reference mandrel")
            for key in ("open", "closed"):
                faces = index(case["paper" if key == "open" else "closed"])[keep]
                y = xyz(case[key], "xyz")[faces]
                self.surfaces.append(y[:, 1:] - y[:, :1])

    def stretch(self, mesh, t, surfaces, limit, fine=True):
        return stretch_rows(mesh, t, surfaces, limit, self.P2 if fine else None)

    def feed(self, p, target):
        """Derivative of log(length A/length B) for every paired interval."""
        arcs = self.arcs
        v = p[arcs[:, :, 1]] - p[arcs[:, :, 0]]
        h = norm(v)
        y = np.log(h[:, 0]) - np.log(h[:, 1])
        ids = np.flatnonzero(abs(y) > np.log(target))
        if len(ids):
            k = (
                (v[ids] / h[ids, :, None] ** 2)
                * np.array([1, -1])[None, :, None]
                * np.sign(y[ids])[:, None, None]
            )
            grad = np.stack([k, -k], axis=2).reshape(-1, 4, 2)
            yield constraints(arcs[ids].reshape(-1, 4), grad, len(p)), abs(y[ids]) - np.log(target)

    def propose(self, p, target=1.38, iters=6, strength=2000):
        history = []
        rest = [self.q[self.t[:, 1:]] - self.q[self.t[:, :1]]]
        for _ in range(iters):
            rows = list(self.stretch(self.P @ p, self.cut, self.surfaces, target))
            rows.extend(self.stretch(p, self.t, rest, 1.4, False))
            rows.extend(self.feed(p, 1.095))
            if not rows:
                break
            matrices, residuals = zip(*rows)
            J = vstack(matrices).tocsr()
            r = np.concatenate(residuals)

            # Thin dual solve. For a more extensive revision use a
            # matrix-free inverse, not a dense V-by-V inverse.
            def apply(H):
                f = np.asarray(J.T @ H).reshape(-1, 2)
                return self.solve(f)

            active = np.unique(J.indices // 2)
            if len(active) < 320 and len(r) < 1024:
                cols = (2 * active[:, None] + np.arange(2)[None, :]).ravel()
                small = J[:, cols].toarray()
                W = np.zeros((len(p), len(active)))
                W[active, np.arange(len(active))] = 1
                gram = self.solve(W)[active]
                dual = small @ np.kron(gram, np.eye(2)) @ small.T + np.eye(len(r)) / strength

                def product(z):
                    return dual @ z
            else:

                def product(z):
                    return J @ apply(z).ravel() + z / strength

            def cost(z):
                w = product(z)
                return (w * 0.5 - r) @ z, w - r

            result = minimize(
                cost,
                np.zeros(len(r)),
                jac=True,
                bounds=[(0, None)] * len(r),
                method="L-BFGS-B",
                options={"ftol": 1e-12, "gtol": 1e-7},
            )
            require(result.success, "inverse iteration did not converge")
            d = apply(result.x)
            history.append(
                dict(active=len(r), maxViolation=float(r.max()), stepMm=float(norm(d).max()))
            )
            p = p + d * 0.85
            jacobian(p, self.t)
        return p, history


def save(source, q, target, template_id=None):
    """Change exclusively the balanced material coordinates and template ID."""
    buf = gzip.decompress(Path(source).read_bytes())
    offset = 12 + struct.unpack_from("<I", buf, 8)[0]
    h = json.loads(buf[12:offset])
    require(len(q) == h["paperNodes"], "wrong revision vertex count")
    h["id"] = template_id if template_id else h["id"] + "-relief"
    data = json.dumps(h, separators=(",", ":")).encode()
    data += b" " * (-len(data) % 4)
    out = bytearray(buf[:8]) + struct.pack("<I", len(data)) + data + buf[offset:]
    idx = 12 + len(data) + 16 * len(q)
    out[idx : idx + 8 * len(q)] = np.asarray(q, "<f4").tobytes()
    target.write_bytes(gzip.compress(bytes(out), compresslevel=9, mtime=0))


def generate(args):
    block = decode(args.block)
    problem = Inverse(block, args.levels, args.length)
    p, changes = wedge_opening(block, np.deg2rad(args.angle), args.radius)
    jacobian(p, problem.t)
    q, history = problem.propose(p, target=1 + args.plan)
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out / "candidate.zfsew"
    save(args.block, q, path)
    actual = decode(path)["balanced"].reshape(-1, 2)
    _, area = jacobian(actual, problem.t)
    _, old = jacobian(problem.q, problem.t)
    shift = norm(actual - problem.q)
    report = dict(
        openedCorners=changes,
        plan=args.plan,
        angle=args.angle,
        radiusMm=args.radius,
        smoothingLengthMm=args.length,
        history=history,
        medianChangeMm=float(np.median(shift)),
        maxChangeMm=float(shift.max()),
        areaDeltaMm2=float(area.sum() - old.sum()),
        digitalPass=None,
        productionReady=False,
    )
    write(args.out / "relief.json", report)
    print(path, "changed", len(changes), "corners, largest change", report["maxChangeMm"], "mm")
    return q


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("levels", nargs="+", type=Path, help="subdivision directories, coarse to fine")
    cli.add_argument("--block", type=Path, default=root / "public/cuts/ZF-Atlas-6.zfsew")
    cli.add_argument("--angle", type=float, default=270)
    cli.add_argument("--radius", type=float, default=7)
    cli.add_argument("--length", type=float, default=9)
    cli.add_argument("--plan", type=float, default=0.38)
    generate(cli.parse_args())

"""Refine the actual high-load patch without changing the net or mandrel.

The extra vertices are edge midpoints on both the 2D and 3D piecewise
linear surfaces. Grow a disk using paths on the *sewn* shell. Red/green
subdivision follows edges through the paired boundaries on both charts.
This file only makes a new solver input. No stress or displacements from
the original simulation are reused as a solution or an initial condition.
"""

import argparse
import gzip
import json
from pathlib import Path
import struct
import tempfile

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from block import decode, attached_position
from verify import Shell, build_native, norm, require, xyz, index, audit

root = Path(__file__).resolve().parents[2]


def edge_lengths(x, t):
    row = t.ravel()
    col = np.roll(t, -1, axis=1).ravel()
    graph = coo_matrix((norm(x[row] - x[col]), (row, col)), shape=(len(x), len(x))).tocsr()
    require(graph.nnz == len(row) and (graph != graph.T).nnz == 0, "not a closed manifold")
    return graph


def split(v, mids, xy):
    """Return oriented children, avoiding a long diagonal in a transition."""
    count = sum(i is not None for i in mids)
    if count == 0:
        return [v]
    if count == 3:
        a, b, c = v
        d, e, f = mids
        return [(a, d, f), (d, b, e), (f, e, c), (d, e, f)]
    for k in range(3):
        if mids[k] is not None and mids[(k + 2) % 3] is None:
            a, b, c = v[k:] + v[:k]
            d, e, _ = mids[k:] + mids[:k]
            if count == 1:
                return [(a, d, c), (d, b, c)]
            if norm(xy[a] - xy[e]) < norm(xy[d] - xy[c]):
                return [(a, d, e), (d, b, e), (a, e, c)]
            return [(a, d, c), (d, b, e), (d, e, c)]
    raise ValueError("missing transition")


def attach(block, body):
    return attached_position(block, body.x, body.t)


def fan_angles(block, field="referencePx"):
    """Accumulate the intrinsic paper angle at each sewn point."""
    t = block["index"].astype(int).reshape(-1, 3)
    w = block["paperToSewn"].astype(int)
    f = block[field].reshape(-1, 2)[t]
    a = np.roll(f, 1, axis=1) - f
    b = np.roll(f, -1, axis=1) - f
    dots = (a * b).sum(2) / (norm(a) * norm(b))
    angle = np.arccos(np.clip(dots, -1, 1))
    face = np.bincount(t.ravel(), angle.ravel(), minlength=len(w))
    return face, np.bincount(w, face)


def split_edges(block, solution, centre, radius):
    w = block["paperToSewn"].astype(int)
    t = block["index"].astype(int).reshape(-1, 3)
    stitched = w[t]
    d = dijkstra(
        edge_lengths(solution, stitched), indices=np.atleast_1d(centre), limit=radius, min_only=True
    )
    mask = np.min(d[stitched], axis=1) <= radius
    a = stitched[mask]
    return np.unique(np.sort(np.stack([a, np.roll(a, -1, axis=1)], 2).reshape(-1, 2), 1), axis=0)


def subdivide(block, body, solution, centre, radius):
    x = attach(block, body)
    w = block["paperToSewn"].astype(int)
    t = block["index"].astype(int).reshape(-1, 3)
    edges = split_edges(block, solution, centre, radius)
    selected = {tuple(row): len(x) + i for i, row in enumerate(edges)}
    # A seam edge has one midpoint on the 3D surface and two on paper.
    mids = {}
    next_w = list(w)
    for f in t:
        for i, j in zip(f, np.roll(f, -1)):
            k = tuple(sorted((i, j)))
            v = selected.get(tuple(sorted((w[i], w[j]))))
            if v is not None and k not in mids:
                mids[k] = len(next_w)
                next_w.append(v)
    ends = np.array(list(mids))
    out = {}
    for k in ("referencePx", "local", "balanced"):
        p = block[k].reshape(-1, 2)
        out[k] = np.vstack([p, p[ends].mean(1)])
    groups = []
    parents = []
    for i, v in enumerate(t.tolist()):
        ids = [mids.get(tuple(sorted((a, b)))) for a, b in zip(v, v[1:] + v[:1])]
        children = split(v, ids, out["balanced"])
        parents.extend([i] * len(children))
        groups.extend(children)
    require(max(len(next_w), len(x) + len(edges)) <= 65535, "refined mesh exceeds block index range")
    require(len(groups) == 2 * (len(x) + len(edges)) - 4, "refined shell topology changed")
    out.update(
        index=np.asarray(groups), panelPerFace=block["panelPerFace"][parents], paperToSewn=next_w
    )
    runs = []
    pairs = []
    for key, path in block["seams"]:
        chain = path.astype(int).reshape(-1, 2)
        dense = [chain[0]]
        for a, b in zip(chain, chain[1:]):
            u, v = [mids.get(tuple(sorted(pair))) for pair in zip(a, b)]
            require((u is None) == (v is None), "one-sided refinement")
            if u is not None:
                require(next_w[u] == next_w[v], "inconsistent welded midpoint")
                dense.append([u, v])
            dense.append(b)
        pairs.extend(dense)
        runs.append({"key": key, "count": len(dense)})
    added = x[edges].mean(1)
    fid, near, bary = body.nearest(added)
    out.update(
        offsetXYZ=np.vstack([block["offsetXYZ"].reshape(-1, 3), added - near]),
        triangleAndWeights=np.vstack(
            [block["triangleAndWeights"].reshape(-1, 3), np.c_[fid, bary[:, 1:]]]
        ),
    )
    header = dict(
        block["header"],
        id=block["header"]["id"] + "-refined",
        paperNodes=len(next_w),
        sewnNodes=len(x) + len(edges),
        faces=len(groups),
        runs=runs,
        # A dyadic split is exact in float64. Keeping it exact also
        # preserves the parent's virtual work on small material patches.
        balancedBits=64,
    )
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 4)
    buf = bytearray(b"ZFSEW2  ") + struct.pack("<I", len(raw)) + raw
    for k in ("referencePx", "local", "balanced", "offsetXYZ", "triangleAndWeights"):
        buf.extend(np.asarray(out[k], "<f8" if k == "balanced" else "<f4").tobytes())
    for arr in (out["index"], next_w, pairs):
        buf.extend(np.asarray(arr, "<u2").tobytes())
    panel = out["panelPerFace"]
    require(
        panel.min() >= 0 and panel.max() <= 255 and panel.max() < len(header["panels"]),
        "paper panel id",
    )
    buf.extend(np.asarray(panel, dtype="u1").tobytes())
    return gzip.compress(buf, compresslevel=9, mtime=0), np.array(parents), ends, edges


def validate(base, refined, body, parent, ends, edges):
    """Check the stored values after quantization, including every seam and child."""
    h, child = base["header"], refined["header"]
    for k in ("panels", "mmPerPixel", "topology"):
        require(h[k] == child[k], "changed field " + k)
    for k in ("offsetXYZ", "triangleAndWeights", "paperToSewn"):
        require(np.array_equal(base[k], refined[k][: len(base[k])]), "changed old node " + k)
    for pairs, n, nn in (
        (ends, h["paperNodes"], child["paperNodes"]),
        (edges, h["sewnNodes"], child["sewnNodes"]),
    ):
        require(
            np.issubdtype(pairs.dtype, np.integer) and pairs.shape == (nn - n, 2) and nn > n,
            "midpoint count",
        )
        require(
            pairs.min() >= 0 and pairs.max() < n and np.all(pairs[:, 0] < pairs[:, 1]),
            "invalid parent edge",
        )
        require(len(np.unique(pairs, axis=0)) == len(pairs), "duplicate midpoint")
    require(
        np.issubdtype(parent.dtype, np.integer)
        and parent.shape == (child["faces"],)
        and parent.min() >= 0
        and parent.max() < h["faces"],
        "parent map",
    )
    require(
        np.array_equal(refined["panelPerFace"], base["panelPerFace"][parent]),
        "changed child ownership",
    )
    m = refined["paperToSewn"][h["paperNodes"] :].astype(int) - h["sewnNodes"]
    require(np.array_equal(np.unique(m), np.arange(len(edges))), "unclaimed or duplicate weld")
    require(
        np.array_equal(np.sort(base["paperToSewn"][ends], axis=1), edges[m]), "wrong midpoint weld"
    )
    # The indices, not just the sum of child areas, must respect the parent.
    vertices = np.arange(h["paperNodes"])
    support = np.vstack([np.column_stack([vertices, vertices]), ends])
    ids = refined["index"].astype(int).reshape(-1, 3)
    require(len(np.unique(np.sort(ids, 1), axis=0)) == len(ids), "duplicate child triangle")
    tri = base["index"].reshape(-1, 3)[parent]
    require((support[ids][..., None] == tri[:, None, None, :]).any(-1).all(), "child outside parent")

    def area(x, t):
        f = x[np.asarray(t, dtype=int).reshape(-1, 3)]
        return -np.linalg.det(f[:, 1:] - f[:, :1]) / 2

    diffs = {}
    for name in ("referencePx", "local", "balanced"):
        initial = base[name].reshape(-1, 2)
        new = refined[name].reshape(-1, 2)
        expected = np.vstack([initial, initial[ends].mean(1)])
        stored = expected if name == "balanced" else expected.astype(np.float32)
        require(np.array_equal(new, stored), "non-linear paper refinement")
        old_area = area(initial, base["index"])
        child = area(new, refined["index"])
        err = np.abs(np.bincount(parent, child) - old_area)
        require(min(child) > 0 and max(err) < 0.01, "subdivision changed net area")
        diffs[name] = dict(
            maxDeviation=float(norm(new - expected).max()),
            areaDelta=float(child.sum() - old_area.sum()),
            maxAreaError=float(err.max()),
        )
    y = attach(base, body)
    q = attach(refined, body)
    diff = norm(q - np.vstack([y, y[edges].mean(1)]))
    require(diff.max() < 1e-4, "refinement changed registration")
    w = refined["paperToSewn"]
    require(len(refined["seams"]) == len(base["seams"]), "changed seam count")
    mid = {tuple(ab): h["paperNodes"] + i for i, ab in enumerate(ends)}
    for (old, u), (new, v) in zip(base["seams"], refined["seams"]):
        u = u.reshape(-1, 2)
        v = v.reshape(-1, 2)
        require(old == new and np.all(w[v[:, 0]] == w[v[:, 1]]), "moved seam")
        require(np.array_equal(v[v[:, 0] < base["header"]["paperNodes"]], u), "lost seam point")
        path = [u[0]]
        for a, b in zip(u, u[1:]):
            i, j = (mid.get(tuple(sorted(edge))) for edge in zip(a, b))
            require((i is None) == (j is None), "one-sided seam split")
            if i is not None:
                path.append([i, j])
            path.append(b)
        require(np.array_equal(v, np.asarray(path)), "wrong seam midpoint or order")
    return dict(
        rest=diffs,
        max3DChangeMm=float(diff.max()),
        faces=refined["header"]["faces"],
        addedWelded=len(edges),
        addedOnPaper=len(ends),
    )


def save_step(block, body, distance_mesh, centre, radius, out, method):
    require(np.isfinite(radius) and radius > 0, "nonpositive or nonfinite refinement radius")
    require(len(np.atleast_1d(centre)) > 0, "no seed vertices")
    buf, parents, ends, edges = subdivide(block, body, distance_mesh, centre, radius)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "refined.zfsew"
    path.write_bytes(buf)
    child = decode(path)
    report = validate(block, child, body, parents, ends, edges)
    report.update(centre=centre, radiusMm=radius, method=method, productionReady=False)
    (out / "refinement.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(out / "correspondence.npz", parent=parents, paperEdges=ends, sewnEdges=edges)
    return child, report


def main(args):
    block = decode(args.block)
    trial = json.loads(Path(args.prefix + ".trial.json").read_text())
    r = trial["report"]
    require(not r["customBody"] and r["mode"] == "balanced", "use the default balanced case")
    with tempfile.TemporaryDirectory() as tmp:
        lib = build_native(tmp)
        audit(trial, lib, args.prefix + ".glb", block)
        b = trial["contact"]
        body = Shell(lib, xyz(b, "bodyXYZ"), index(b, "bodyIndex"))
        centre = r["load"]["hotspot"]["node"]
        distance_mesh = xyz(trial["closed"], "xyz")
        if args.corners:
            distance_mesh = attach(block, body)
            centre = np.flatnonzero(fan_angles(block)[1] > np.deg2rad(480)).tolist()
            require(len(centre) > 0, "no excess-angle junctions")
        child, report = save_step(
            block,
            body,
            distance_mesh,
            centre,
            args.radius,
            args.out,
            "fan" if args.corners else "peak",
        )
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prefix")
    cli.add_argument("out", type=Path)
    cli.add_argument("--block", type=Path, default=root / "public/cuts/ZF-Atlas-6.zfsew")
    cli.add_argument("--radius", type=float, default=40)
    cli.add_argument(
        "--corners", action="store_true", help="all sewn reference fans over 480 degrees"
    )
    main(cli.parse_args())

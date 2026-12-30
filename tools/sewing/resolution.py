"""Paired mesh-resolution audit at a fixed material patch.

Use the same displacement test functions on successive meshes. Midpoints
inherit endpoint data. This is essential for comparing an *integrated*
normal load without moving the patch to a different new maximum. Report
signed and positive nodal contributions separately. No skin contact test.
"""

import argparse
from pathlib import Path
import tempfile

import numpy as np
from scipy.sparse.csgraph import dijkstra

from accept import compare, read, write, root
from block import decode, attached_position
from refine import edge_lengths, validate, fan_angles, split_edges, attach
from verify import (
    xyz,
    index,
    require,
    near,
    norm,
    dot,
    weights,
    Shell,
    build_native,
    audit,
    membrane_force,
    section_segments,
)


def force(q):
    paper = q["paper"]
    t = index(paper)
    uv = xyz2(paper["xy"])
    rest = uv[t[:, 1:]] - uv[t[:, :1]]
    T = index(q["closed"])

    def compute(x):
        gradient = np.linalg.solve(rest, x[T[:, 1:]] - x[T[:, :1]])
        nodal = membrane_force(rest, gradient, x, T, q["report"]["materialNPerM"])
        mass = weights(x, T)
        near(nodal.sum(0), np.zeros(3), "unbalanced membrane force", 1e-6)
        near(np.cross(x, nodal).sum(0), np.zeros(3), "unbalanced torque", 1e-4)
        return nodal, mass

    return compute


def xyz2(x):
    return np.asarray(x, float).reshape(-1, 2)


def interp(x, ends):
    return np.concatenate((x, x[ends].mean(axis=1)))


def observe(q, body):
    x = xyz(q["closed"], "xyz")
    require(not q["report"]["customBody"], "resolution study uses the default body")
    n = body.project(attached_position(q["contact"], body.x, body.t))[1]
    nodal, mass = force(q)(x)
    load = np.maximum(0, dot(nodal, n)) / mass
    near(load, q["closed"]["normalLoadKPaPerNode"], "resolution normal load", 0.001)
    return x, n, nodal, mass, load


def lift_to_parent(v, ends, old_n):
    q = v[:old_n].copy()
    for a in ends.T:
        np.add.at(q, a, v[old_n:] * 0.5)
    return q


def compare_patch(base, refined, body, ends, fields, centre):
    x, _, f, m, p = observe(base, body)
    y, _, g, h, q = observe(refined, body)
    # Verify that a pure piecewise-linear subdivision preserves the
    # virtual work and mass on every original degree of freedom. The
    # only allowed error here comes from the float32 midpoint coordinates.
    computed = force(refined)
    estimated = interp(x, ends)
    virtual, area = computed(estimated)
    projected = lift_to_parent(virtual, ends, len(x))
    mass = lift_to_parent(area, ends, len(x))
    err = float(np.max(norm(projected - f)))
    mass_err = float(np.max(abs(mass - m)))
    require(err < 0.25 and mass_err < 1e-6, "subdivision changed intrinsic forces")
    parts = {}
    for radius, (k, base_dir) in fields.items():
        # For each patch, sum FE reaction to the very same displacement
        # field and divide by the deformed area under the same scalar hat.
        fine_dir = interp(base_dir, ends)
        fine_k = interp(k, ends)

        def summarize(F, M, P, hat, direction):
            a = M @ hat
            return dict(
                areaMm2=float(a),
                signedKPa=float(np.sum(F * direction) / a),
                positiveKPa=float((M * hat) @ P / a),
            )

        parts[str(radius)] = dict(
            original=summarize(f, m, p, k, base_dir), refined=summarize(g, h, q, fine_k, fine_dir)
        )
    drift = norm(y - estimated)
    shifts = {}
    for k in ["open", "closed"]:
        a, b = (case["report"][k] for case in (base, refined))
        shifts[k] = dict(
            original=a["peak"],
            refined=b["peak"],
            originalOver=a["overCount"],
            refinedOver=b["overCount"],
            refinedAreaOver50=b["over50"],
        )
    placed = xyz(refined["contact"], "placedXYZ")
    delta = norm(placed - interp(xyz(base["contact"], "placedXYZ"), ends))
    require(delta.max() < 0.0002, "placement changed")
    peak = int(q.argmax())
    dist = dijkstra(edge_lengths(y, index(refined["closed"])), indices=centre)
    # Test material patches centred on every junction, even after the
    # largest reaction moves elsewhere. Report the two signs separately.
    junctions = {key[1:]: parts.pop(key) for key in list(parts) if key.startswith("@")}
    strips = {key[1:]: parts.pop(key) for key in list(parts) if key.startswith("#")}
    hotspots = {key[1:]: parts.pop(key) for key in list(parts) if key.startswith("!")}
    return dict(
        maxForceResidualMilliN=err,
        maxLumpedAreaResidualMm2=mass_err,
        maxPlacementResidualMm=float(delta.max()),
        solvedDriftMm=dict(
            median=float(np.median(drift)),
            p95=float(np.percentile(drift, 95)),
            max=float(drift.max()),
        ),
        location=centre,
        originalPeak=float(p.max()),
        refinedPeak=float(q.max()),
        originalAtCentre=float(p[centre]),
        refinedAtCentre=float(q[centre]),
        refinedPeakAt=peak,
        refinedPeakDistanceMm=float(dist[peak]),
        kernel=parts,
        stretch=shifts,
        referenceChangesBody=False,
        junctions10mm=junctions,
        coreStrips=strips,
        originalHotspots10mm=hotspots,
    )


def resolve(args):
    baseline = decode(args.block)
    block = decode(args.fine / "refined.zfsew")
    samples = {key: read(args.base, key) for key in ("balanced", "free")}
    res = {key: read(args.fine, key) for key in samples}
    old, new = compare(*samples.values()), compare(*res.values())
    first = read(args.original, "balanced") if args.original else samples["balanced"]
    b = first["contact"]
    centre = first["report"]["load"]["hotspot"]["node"]
    dist = dijkstra(edge_lengths(xyz(first["closed"], "xyz"), index(first["closed"])), indices=centre)
    pairs = {}
    with tempfile.TemporaryDirectory() as tmp:
        lib = build_native(tmp)
        body = Shell(lib, xyz(b, "bodyXYZ"), index(b, "bodyIndex"))
        normals = body.project(attached_position(b, body.x, body.t))[1]
        fields = {}
        for radius in (5, 10, 20):
            k = np.maximum(1 - (dist / radius) ** 2, 0) ** 2
            fields[str(radius)] = (k, k[:, None] * normals)
        ref = first["paper"]
        _, angles = fan_angles(
            {
                "referencePx": np.array(ref["referencePx"]),
                "paperToSewn": np.array(ref["paperToSewn"]),
                "index": index(ref),
            }
        )
        junctions = np.flatnonzero(angles > np.deg2rad(480))
        graph = edge_lengths(xyz(first["closed"], "xyz"), index(first["closed"]))
        # The highest material point in the contact-only solve may be
        # different. Transport a separate fixed patch around each coarse
        # peak. Retain the common reference kernel above for comparisons
        # between loads. Never select the best location on the fine mesh.
        free = read(args.original, "free") if args.original else samples["free"]
        compare(first, free)
        hotspots = {}
        for label, model in [("balanced", first), ("free", free)]:
            i = int(np.argmax(model["closed"]["normalLoadKPaPerNode"]))
            require(
                i == model["report"]["load"]["hotspot"]["node"], "wrong reference pressure location"
            )
            hotspots[label] = i
            own_graph = edge_lengths(xyz(model["closed"], "xyz"), index(model["closed"]))
            distance = dijkstra(own_graph, indices=i, limit=10)
            k = np.maximum(1 - (distance / 10) ** 2, 0) ** 2
            fields["!" + label] = (k, k[:, None] * normals)
        for node in junctions:
            distance = dijkstra(graph, indices=int(node), limit=10)
            k = np.maximum(1 - (distance / 10) ** 2, 0) ** 2
            fields["@" + str(node)] = (k, k[:, None] * normals)
        # Follow a fixed strip of actual material, including both sides
        # of its seams. The support starts at the vertices of cells cut
        # by each contour on the coarse standing solve and tapers over
        # 25 mm geodesically. Never mix the arms into a chest section.
        initial = xyz(first["closed"], "xyz")
        t = index(first["closed"])
        for row in first["report"]["rings"]:
            faces = section_segments(initial, t, xyz2(ref["xy"]), index(ref), row["level"])[0]
            source = np.unique(t[faces])
            distance = dijkstra(graph, indices=source, min_only=True, limit=25.0)
            k = np.maximum(1 - (distance / 25.0) ** 2, 0) ** 2
            fields["#" + row["key"]] = (k, k[:, None] * normals)
        for parent in args.via:
            with np.load(parent / "correspondence.npz", allow_pickle=False) as prior:
                previous = prior["sewnEdges"]
                fields = {
                    r: (interp(a, previous), interp(u, previous)) for r, (a, u) in fields.items()
                }
        require(len(fields["5"][0]) == baseline["header"]["sewnNodes"], "missing refinement level")
        with np.load(args.fine / "correspondence.npz", allow_pickle=False) as corr:
            ends = corr["sewnEdges"]
            new_edges = corr["paperEdges"]
            if getattr(args, "uniform", False):
                t0 = baseline["paperToSewn"][baseline["index"].reshape(-1, 3)].astype(int)
                all_edges = np.sort(
                    np.stack((t0, np.roll(t0, 1, axis=1)), axis=-1).reshape(-1, 2), axis=1
                )
                require(
                    np.array_equal(ends, np.unique(all_edges, axis=0)), "incomplete uniform edge set"
                )
                require(
                    np.all(np.bincount(corr["parent"], minlength=len(t0)) == 4),
                    "missing uniform child",
                )
            if getattr(args, "junctions", False):
                tolerance = np.deg2rad(480)
                sites = np.flatnonzero(fan_angles(baseline)[1] > tolerance)
                require(len(sites) and np.array_equal(sites, junctions), "junctions changed")
                expected = split_edges(baseline, attach(baseline, body), sites, 18)
                require(np.array_equal(expected, ends), "expected all junctions within 18 mm")
            test = validate(baseline, block, body, corr["parent"], new_edges, ends)
        for k in samples:
            before, after = samples[k], res[k]
            for name in ["bodyXYZ", "bodyIndex"]:
                require(b[name] == after["contact"][name], "body changed")
            require(before["measurementsCm"] == after["measurementsCm"], "inputs changed")
            for name in (
                "mode",
                "fabric",
                "materialNPerM",
                "lineNPerMPerMm",
                "backingKPaPerMm",
                "thresholds",
                "iterations",
            ):
                require(before["report"][name] == after["report"][name], "settings changed: " + name)
            for d, case, t in [(args.base, before, baseline), (args.fine, after, block)]:
                report = audit(case, lib, d / (k + ".glb"), t)
                if d == args.fine:
                    write(d / (k + ".verify.json"), report)
            patch = compare_patch(before, after, body, ends, fields, centre)
            patch["originalHotspotIds"] = hotspots
            lips = interp(xyz(before["open"], "initialXYZ"), new_edges)
            shift = norm(lips - xyz(after["open"], "initialXYZ"))
            patch["openingDifferenceMm"] = float(shift.max())
            if args.same_start:
                require(shift.max() < 0.0002, "opening geometry changed")
            pairs[k] = patch
            print(
                k,
                report["digitalPass"],
                "max force error mN",
                patch["maxForceResidualMilliN"],
                "peak",
                patch["originalPeak"],
                patch["refinedPeak"],
                "10mm",
                patch["kernel"]["10"],
            )
    write(
        args.fine / "resolution.json",
        dict(
            basePairPassed=old,
            refinedPairPassed=new,
            refinement=test,
            measurements=pairs,
            sameStart=all(t["openingDifferenceMm"] < 0.0002 for t in pairs.values()),
            pressureVerified=False,
            productionReady=False,
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("fine", type=Path)
    cli.add_argument("--block", type=Path, default=root / "public/cuts/ZF-Atlas-6.zfsew")
    cli.add_argument("--original", type=Path, help="initial problem defining material patch")
    cli.add_argument(
        "--same-start", action="store_true", help="require all new lips to be interpolated midpoints"
    )
    cli.add_argument("--uniform", action="store_true", help="require the midpoint of every edge")
    cli.add_argument(
        "--junctions", action="store_true", help="verify exact 480 degree / 18 mm coverage"
    )
    cli.add_argument(
        "--via", type=Path, action="append", default=[], help="earlier refinements in order"
    )
    resolve(cli.parse_args())

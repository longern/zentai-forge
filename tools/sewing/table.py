"""Offline double-precision gravity experiment on the verified two-disc fold.

Use after layout.py. Recheck a saved state with --audit-only.
For the free lay the front image annotations are opened only after the
geometric and force checks. A separate --arranged experiment includes
external guides from the photographed axis directions, with no motif
coordinates. It never overwrites or substitutes for the unheld test.
"""

import argparse
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import json
import tempfile

import numpy as np

from accept import write
from bed import MobileLay, MobileParameters, library
from bed_check import nonpenetration, oblique
from bed_solve import seed, run, measure, local_test
from layout import root, determinant, audit_layout, summarize
from silhouette import run as align, check as compare
import table_asset
from verify import norm, require, near, build_native, Shell, percentile

PARAMETERS = MobileParameters()


def chart(d, z):
    x = z[:, :2].copy()
    return {**d, "x": x, "J": determinant(x[d["T"]]) * d["s"] / (-determinant(d["U"]))}


def elastic(table, z):
    """Independent energy assembly using the two rest edge differences."""
    tri = table.t
    diff = z[tri[:, 1:]] - z[tri[:, :1]]
    u, v = (table.g[:, 1:].transpose(0, 2, 1) @ diff).transpose(1, 0, 2)
    work = 0.0
    kx, ky = table.law
    k = 0.08 * min(kx, ky)
    for direction, stiffness in ((u, kx), (v, ky), ((u + v) / 2**0.5, k), ((u - v) / 2**0.5, k)):
        e = norm(direction) - 1.0
        work += 0.5 * stiffness * table.area @ (np.where(e < 0, 0.035, 1.0) * e**2)
    work += 0.5 * 25.0 * ky / 290.0 * table.area @ (np.sum(u * v, 1) ** 2)
    N = np.cross(u, v)
    area = table.s * N[:, 2]
    require(np.min(area) > 0, "invalid projection")
    N /= norm(N)[:, None]
    a, b = table.hinges.T
    bending = 0.5 * table.k @ (norm(N[a] - N[b]) ** 2)
    guard = 0.5 * 750 * table.area @ (np.minimum(area - 0.28, 0.0) ** 2)
    guard -= 650 * table.area @ (np.minimum(area - 0.1, 0.0) ** 2 * np.log(area / 0.1))
    sigma = np.linalg.svd(np.stack([u, v], axis=1), compute_uv=False)
    strain = sigma[:, 0] - 1.0
    return dict(
        membrane=float(work), bending=float(bending), projectedOrientation=float(guard)
    ), dict(
        largestExtension=float(strain.max()),
        p95Extension=float(percentile(strain, table.area)),
        overHalf=float(table.area[strain > 0.50].sum() / table.area.sum()),
        compressedByHalf=float(table.area[sigma[:, 1] < 0.50].sum() / table.area.sum()),
    )


def balance(table, z):
    stats = measure(table, z)
    energy, gradient, terms = table.objective(z)
    independent, stretch = elastic(table, z)
    for k, v in independent.items():
        near(v, terms[k], "table " + k, 2.0e-5)
    gravity = table.area.sum() * table.config.gsm * table.config.gravity * 1.0e-6
    near(gravity, float(table.load.sum()), "table body weight", 1.0e-8)
    near(sum(terms.values()), energy, "table energy", 1.0e-5)
    near(gradient.sum(0), [0.0, 0.0, gravity - stats["tableN"] * 1000.0], "table net force", 2.0e-4)
    torque_gradient = gradient
    if table.fixture is not None:
        rig = table.fixture.diagnose(z)
        near(rig["energyMilliNmm"], terms["directionalGuide"], "unaccounted fixture")
        torque_gradient = gradient - table.fixture.energy(z)[1]
        stats["directionalGuide"] = rig
        stats["residualWithoutGuideVsWeight"] = float(
            np.linalg.norm(torque_gradient) / np.linalg.norm(table.load)
        )
    yaw = (z[:, 0] * torque_gradient[:, 1] - z[:, 1] * torque_gradient[:, 0]).sum()
    require(abs(yaw) < 0.002, "spurious table yaw torque")
    per_node = norm(gradient)
    stats.update(
        maxResidualNode=int(per_node.argmax()),
        yawMilliNmm=float(yaw),
        forceResidualL2MilliN=float(np.linalg.norm(gradient)),
        gravityL2MilliN=float(np.linalg.norm(table.load)),
        energyTerms={k: float(v) for k, v in terms.items()},
    )
    layer, g = table.contact(z, True)
    require(np.isfinite(layer), "infeasible contact")
    near(g.sum(0), np.zeros(3), "unbalanced layer contact", 1.0e-5)
    near(layer, terms["between"], "contact area pruning changed the potential", 1.0e-5)
    near(
        table.cover[4],
        0.5 * np.abs(determinant(z[table.t[table.s > 0], :2])).sum(),
        "intersection polygons do not cover the specimen",
        1.0e-4,
    )
    stats.update(
        engagedAreaMm2=float(table.cover[3]),
        projectedPairs=int(table.cover[6]),
        projectedAreaMm2=float(table.cover[4]),
        layerReactionN=float((table.cover[1] + table.cover[12]) * 0.001),
        radialReactionN=float(table.cover[12] * 0.001),
        radialEnergyMilliNmm=float(table.cover[9]),
        radialMinimumCapped=float(table.cover[10]),
    )
    # The ratio uses the garment weight alone, rather than the potentially
    # much larger internal reactions of the fold.
    stats["passed"] = bool(stats["relativeForceError"] <= 0.005 and stats["residualVsWeight"] <= 0.01)
    return stats, stretch


def geometry(trial, d, table, z, lib, glb=False):
    aligned = chart(d, z)
    stats = audit_layout(trial, aligned)
    gap = nonpenetration(
        z,
        table.t,
        table.s,
        table.thickness,
        table.config.ground,
        0.0 if glb else table.config.minimum_fraction,
    )
    require(Shell(lib, z, table.t).hits() == 0, "table triangles intersect")
    return dict(projected=stats, depth=gap, radial=oblique(table, z), selfIntersections=0)


def diagnose(trial, d, table, z, lib, asset, standing=None):
    require(
        z.shape == (len(table.mass), 3) and z.dtype == np.float64 and np.isfinite(z).all(),
        "invalid saved coordinates",
    )
    geometry_check = geometry(trial, d, table, z, lib)
    stats, stretch = balance(table, z)
    near(
        stats["gapFraction"],
        geometry_check["depth"]["minGapFraction"],
        "different gap computations",
        5.0e-7,
    )
    radial = geometry_check["radial"]
    require(
        min(radial["minimumFractionCapped"], stats["gapFraction"]) >= table.config.minimum_fraction,
        "insufficient layer clearance",
    )
    near(
        stats["radialEnergyMilliNmm"],
        radial["energyMilliNmm"],
        "different radial contributions",
        1.0e-5,
    )
    near(
        stats["radialMinimumCapped"],
        radial["minimumFractionCapped"],
        "different diagonal minima",
        1.0e-7,
    )
    packed, export = table_asset.verify(
        trial, d, z, asset, standing, arranged=table.fixture is not None
    )
    export["geometry"] = geometry(trial, d, table, packed, lib, True)
    require(
        export["geometry"]["radial"]["minimumFractionCapped"] >= table.config.minimum_fraction,
        "layer clearance lost in GLB export",
    )
    aligned = chart(d, z)
    stability = local_test(table, z)
    measured = summarize(trial, aligned, [], z)
    outline = json.loads((root / "outline.json").read_text())
    w, registration = align(aligned, measured["originalAxes"], measured["referenceAxes"], outline)
    pose = compare(measured, w, aligned)
    # Keep the five-axis and the outline projections separate. The
    # geometry queries use the true height field and the GLB is never warped.
    points = []
    for mark, registered in zip(measured["landmarks"], pose["landmarks"], strict=True):
        ray = mark["ray"]
        f = ray["face"]
        require(
            mark["name"] == registered["name"] and ray["visible"] == registered["visible"],
            "inconsistent height projection",
        )
        near(ray["positionMm"], ray["bary"] @ z[d["T"][f]], "incorrect table height", 1.0e-6)
        near(mark["paper"][1:], ray["bary"] @ d["R"][f], "incorrect source mark", 1.0e-6)
        points.append(
            {**registered, "ray": ray, "axisExpected": mark["expected"], "axisError": mark["error"]}
        )
    return dict(
        geometry=geometry_check,
        balance=stats,
        threeDimensionalStrain=stretch,
        asset=export,
        photo=dict(
            axes=measured["pose"],
            visible=measured["visible"],
            marks=points,
            alignedContour=pose["allPrimaryPx"],
            outline=registration["outlineToModelPx"],
            contourRegistration=registration,
            depthSource="relaxed3d",
        ),
        localTest=stability,
        passedConstrainedExperiment=bool(stats["passed"] and stability["passed"]),
        fixedFold=True,
        usedArtworkInRelaxation=False,
        guideStiffness=table.fixture.stiffness if table.fixture else 0.0,
        usesPhotoDirections=table.fixture is not None,
        physicalDrapeVerified=False,
        productionReady=False,
    )


def persist(path, z, proof):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, xyz=z, trace=np.array(json.dumps(proof, allow_nan=False)))
    tmp.replace(path)


def fingerprint(path):
    return sha256(path.read_bytes()).hexdigest()


def experiment(case, folder, lib, verify_lib, steps, replay, more, *, arranged=False):
    def file(suffix):
        return case.with_suffix("." + suffix)

    trial = json.loads(file("trial.json").read_text())
    with np.load(file("layer.npz"), allow_pickle=False) as f:
        d = dict(f)
    audit_layout(trial, d)
    report = trial["report"]
    require(
        not report["customBody"] and report["fabric"] == "CL02", "different table fabric or mandrel"
    )
    table = MobileLay(d, report["materialNPerM"], PARAMETERS, lib)
    controls = dict(
        parameters=asdict(PARAMETERS),
        inputs={k: fingerprint(file(k)) for k in ("layer.npz", "trial.json", "glb")},
        template=report["template"],
        mode=report["mode"],
    )
    label = "table"
    if arranged:
        from arrange import fixture, observed

        table.fixture = fixture(trial, d, table)
        controls["fixture"] = dict(
            directions=observed(), radiusMm=table.fixture.radius, stiffness=table.fixture.stiffness
        )
        label = "arranged"
    saved = file(label + ".npz")
    asset = file(label + ".glb")
    if replay or more:
        with np.load(saved, allow_pickle=False) as f:
            z = f["xyz"]
            proof = json.loads(str(f["trace"]))
        require(controls == proof["controls"], "stale trial, fold or material")
    else:
        z, warm = seed(table, d)
        proof = dict(controls=controls, initialization=warm, start=measure(table, z), iterations=[])
        persist(saved, z, proof)
    if not replay:
        write(file(label + ".json"), dict(status="incomplete", productionReady=False))

        def record(z, row, k):
            proof["iterations"].append(row)
            if k % 10 == 9:
                persist(saved, z, proof)

        z, _ = run(table, z, steps, record)
        persist(saved, z, proof)
        table_asset.encode(trial, d, z, file("glb"), asset, arranged=arranged)
    if arranged:
        require(
            observed() == json.loads((root / "front.json").read_text())["segments"],
            "changed pose observations",
        )
    evidence = diagnose(trial, d, table, z, verify_lib, asset, file("glb"))
    first = proof["start"]
    last = proof["iterations"]
    require(
        len(last) > 0 and np.all(np.diff([a["energyMilliNmm"] for a in [first, *last]]) <= 1.0e-8),
        "invalid energy history",
    )
    for a, b in zip([first, *last], last):
        near(a["energyMilliNmm"] - b["energyMilliNmm"], b["dropMilliNmm"], "energy decrease", 1.0e-6)
        require(
            b["step"] > 0 and b["gain"] > 0 and b["dropMilliNmm"] > 0 and b["calls"] > 0,
            "invalid step",
        )
    for k in (
        "energyMilliNmm",
        "residualVsWeight",
        "relativeForceError",
        "tableN",
        "gravityN",
        "peakHeightMm",
    ):
        near(last[-1][k], evidence["balance"][k], "table replay " + k, 1.0e-6)
    evidence.update(
        **controls,
        totalIterations=len(last),
        startingEnergy=first["energyMilliNmm"],
        coordinatesSHA256=fingerprint(saved),
        assetSHA256=fingerprint(asset),
    )
    write(file(label + ".json"), evidence)
    print(label, case, evidence["passedConstrainedExperiment"], evidence["photo"]["axes"], flush=True)
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path, nargs="+")
    parser.add_argument("--steps", type=int, default=1300)
    parser.add_argument(
        "--arranged", action="store_true", help="separate directionally supported pose"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit-only", action="store_true")
    mode.add_argument("--continue-solve", action="store_true")
    cli = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        lib = library(tmp)
        native = build_native(tmp)
        results = [
            experiment(
                case,
                tmp,
                lib,
                native,
                cli.steps,
                cli.audit_only,
                cli.continue_solve,
                arranged=cli.arranged,
            )
            for case in cli.cases
        ]
    if not all(q["passedConstrainedExperiment"] for q in results):
        raise SystemExit("Table equilibrium not verified. See the corresponding JSON records.")

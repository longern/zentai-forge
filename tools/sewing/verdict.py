"""Summarize a freshly verified check.sh folder. No release of production files.

This step cross-checks the output of the independent geometry audits, not
just the browser's success flags. It does not replace those audits. Run
check.sh WORK --audit-only on archived data before relying on a summary.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from accept import root, write, matrix, custom
from fork_audit import profile
from verify import near, require


def read(path):
    return json.loads(Path(path).read_text())


def artifact(folder, key, suffix):
    return read(folder / (key + "." + suffix + ".json"))


def force_balance(report, verified):
    checks = []
    for phase in ["open", "closed"]:
        samples = report[phase]["tests"]
        require(
            [x["toleranceMm"] for x in samples] == [0.00025, 0.001, 0.01],
            "missing support sensitivity",
        )
        x = samples[1]
        near(
            max(0.0, -x["minSlackMm"]),
            verified[phase]["planeError"],
            "different contact geometry",
            1.0e-8,
        )
        ratio = x["stationarityRelativeL2"]
        require(0 <= ratio <= 1.0 + 1.0e-8 and x["projectedSumN"] > 0, "invalid reaction")
        checks.append(
            dict(
                relativeResidual=ratio,
                planeErrorMm=verified[phase]["planeError"],
                projectedLoadBeyond3mm=x["supportedBeyondMm"]["3"],
                motionMaxMm=verified[phase]["movementMax"],
                travelMaxMm=verified[phase]["travelMax"],
                peakExtension=verified[phase]["peak"],
            )
        )
    return dict(open=checks[0], closed=checks[1])


def standing(work, folder, key, expected):
    verified = artifact(folder, key, "verify")
    s = artifact(folder, key, "summary")["report"]
    tag = str(folder.relative_to(work) / key)
    require(
        verified["format"] == "ZF-SEWN-3" and verified["separator"] == "normal",
        tag + " requires current screening record",
    )
    require(
        s["digitalPass"] == verified["digitalPass"] == expected["digitalPass"],
        tag + " inconsistent result",
    )
    path = verified["path"]
    opening = verified["opening"]
    if verified["digitalPass"]:
        require(
            opening
            and opening["passed"]
            and opening["gaps"]["reversingIntervals"] == 0
            and opening["openingGradient"] <= 0.5,
            tag + " parted lips",
        )
        require(path and path["passed"] and path["kind"] in ("direct", "staged"), tag + " path")
        require(len(path["segments"]) == (1 if path["kind"] == "direct" else 2), tag + " segments")
        for segment in path["segments"]:
            require(
                segment["passed"]
                and segment["invalidFaces"] == 0
                and segment["body"]["unresolved"] == segment["self"]["unresolved"] == 0,
                tag + " motion",
            )
    require(verified["blockMatched"] and verified["glbMaxDeltaMm"] < 0.0002, tag + " model")
    require(
        not s["customBody"] and s["fabric"] == "CL02" and s["mode"] == "balanced", tag + " settings"
    )
    require(s["backingKPaPerMm"] == (1.5 if key == "balanced" else 0), tag + " support")
    f = artifact(folder, key, "reaction")
    require(
        f["template"] == s["template"] and f["backing"] == s["backingKPaPerMm"], tag + " reaction"
    )
    require(len(s["rings"]) == 6 and len(expected["gauges"]) == 6, tag + " core")
    gauges = [r["local"][k] for r in s["rings"] for k in ("mm30", "mm60")]
    for r in s["rings"]:
        require(expected["gauges"][r["key"]] == r["local"], "gauge mismatch")
    core = [r["extension"] for r in s["rings"]]
    section = artifact(folder, key, "sections")
    bands = verified["bands"]
    rows = section["sections"]
    require(
        section["browserCompared"]
        and section["bodyContainedInAllHulls"]
        and len(rows) == 25
        and len(bands["rows"]) == 19
        and bands["passed"] == section["passed"]
        and bands["failed"] == section["failed"],
        tag + " incomplete section comparison",
    )
    for name, item in bands["rows"].items():
        for prop, value in item.items():
            near(value, rows[name][prop], tag + " different tape record")
    limbs = [row["extension"] for row in bands["rows"].values()]
    ankle = [rows["ankle-" + side] for side in ("L", "R")]
    return dict(
        tag=tag,
        intervals=verified["intervals"],
        faces=s["topology"]["faces"],
        passed=verified["digitalPass"],
        path=path,
        opening=opening,
        gapMm=verified["maxGapMm"],
        feed=verified["maxFeed"],
        coreRange=[min(core), max(core)],
        bandRange=[min(limbs), max(limbs)],
        bandPass=bands["passed"],
        bandFailures=bands["failed"],
        ankle=[
            {
                k: row[k]
                for k in (
                    "skinMm",
                    "wornMm",
                    "relaxedMm",
                    "extension",
                    "meanSupportExcessMm",
                    "maxHullBridgeMm",
                    "maxInPlaneGapMm",
                    "tensionNPerM",
                )
            }
            for row in ankle
        ],
        movingRange=[min(g["min"] for g in gauges), max(g["max"] for g in gauges)],
        loadPeakKPa=verified["loadPeakKPa"],
        loadP95KPa=verified["loadP95KPa"],
        **force_balance(f, verified),
    )


def route_lengths(folder, key):
    from math import dist

    c = artifact(folder, key, "seam-layers")
    trial = artifact(folder, key, "trial")
    paper = trial["paper"]
    weld = paper["paperToSewn"]
    xyz = trial["closed"]["xyz"]
    require(
        c["rollsDeg"] == [0, -15, 15]
        and c["measuredOnStandingSeams"]
        and not c["physicalVisibilityVerified"]
        and not c["productionReady"],
        "unknown layer comparison",
    )
    require(c["count"] == len(c["seams"]) == len(paper["seams"]), "incomplete route comparison")
    groups = [0.0, 0.0, 0.0]
    count = front = 0
    changes = []
    for raw, row in zip(paper["seams"], c["seams"], strict=True):
        ids = [3 * weld[i] for i in raw["pairedPaperIds"][::2]]
        require(len(ids) == row["intervals"] + 1 and raw["key"] == row["key"], "missing route")
        lengths = [dist(xyz[i : i + 3], xyz[j : j + 3]) for i, j in zip(ids, ids[1:])]
        byedge = [0.0] * len(lengths)
        g = [0.0, 0.0, 0.0]
        shown = last = 0.0
        for a in row["parts"]:
            near(a["fromMm"], last, "noncontiguous classification", 1.0e-6)
            size = a["toMm"] - a["fromMm"]
            last = a["toMm"]
            side = a["sides"]
            require(
                size > 0.0
                and len(side) == 3
                and set(side) <= {1, -1}
                and 0 <= a["edge"] < len(lengths),
                "invalid seam interval",
            )
            group = (0 if side[0] == 1 else 1) if len(set(side)) == 1 else 2
            require(a["group"] == group, "inconsistent wrist change")
            byedge[a["edge"]] += size
            if side[0] == 1:
                shown += size
            g[group] += size
            groups[group] += size
        if g[2] > 0.0:
            changes.append(row["key"])
        near(lengths, byedge, "wrong edge lengths", 1.0e-6)
        near(sum(lengths), row["lengthMm"], "wrong seam length", 1.0e-6)
        near(row["groupsMm"], g, "wrong split lengths", 1.0e-6)
        near(row["frontMm"], shown, "wrong front length", 1.0e-6)
        count += len(lengths)
        front += shown
    near(c["frontMm"], front, "front total", 1.0e-6)
    near(c["groupsMm"], groups, "visibility totals", 1.0e-6)
    near(c["totalMm"], sum(groups), "wrong total seam length", 1.0e-6)
    require(
        c["intervals"] == count
        and c["foldSplits"]["0"] == sum(r["pieces"] for r in c["seams"]) - count,
        "not all seam intervals included",
    )
    return dict(
        standingLengthMm=sum(groups),
        frontMm=front,
        groupsMm=groups,
        changedRoutes=changes,
        splits=c["foldSplits"],
        rollsDeg=c["rollsDeg"],
    )


def facing(folder, key):
    a = artifact(folder, key, "turn")
    v = artifact(folder, key, "visibility")
    s = artifact(folder, key, "sensitivity")
    photo = artifact(folder, key, "reverse")
    lines = artifact(folder, key, "lines")
    marks = artifact(folder, key, "joins")
    require(
        not a["exactPhotoMatch"] and not v["usedForFit"] and not lines["usedForFit"], "photo feedback"
    )
    require(not s["foldChanged"], "unexpected fold change")
    require([k["rollDeg"] for k in a["tests"]] == [0, -15, 15], "missing roll cases")
    require(set(v["tests"]) == {"0", "-15", "15"} and v["mode"] == key, "visibility coverage")
    require(
        len(lines["features"]) == 10 and marks["observedPairs"] == 9, "missing feature observations"
    )
    tests = a["tests"]
    require(photo["marks"] == 18 == tests[0]["primary"], "incomplete marks")
    require(photo["samePanel"] == tests[0]["reversePanel"], "reverse result mismatch")
    require(
        photo["stableDisc5px"] == sum(m["disc5px"] for m in tests[0]["landmarks"]),
        "photo disc result",
    )
    stable = []
    for group in zip(*(q["landmarks"] for q in tests), strict=True):
        for m in group:
            require(
                m["name"] == group[0]["name"] and m["toPanelBoundaryPx"] >= 0.0, "missing roll marker"
            )
            require(
                m["disc5px"]
                == (m["observedPanel"] == [m["panel"]] and m["toPanelBoundaryPx"] > 5.0 + 1.0e-7),
                "inconsistent photo neighbourhood",
            )
        if all(m["disc5px"] for m in group):
            stable.append(group[0]["name"])
    require(stable == a["discStableAtAllTurns"], "unstable reverse assignment")
    curves = [feature["photoAttribution"] for feature in lines["features"]]
    for x in curves:
        near(
            x["matching"] + x["shared"] + x["other"] + x["outside"],
            1.0,
            "incomplete line classification",
        )
        require(
            0 <= x["robust"] <= x["matching"] + 1.0e-7
            and x["discRadiusPx"] == 5
            and x["annotationLengthPx"] > 0,
            "unstable annotation length",
        )
    length = sum(x["annotationLengthPx"] for x in curves)
    proportions = {
        k: sum(x["annotationLengthPx"] * x[k] for x in curves) / length
        for k in ("robust", "matching", "shared", "other", "outside")
    }
    geometry = [q["geometry"] for q in tests] + [s["loose"]["geometry"]]
    require(all(g["crossings"] == g["reversed"] == 0 for g in geometry), "invalid layer overlay")
    worst = max(max(g["roundtrip"].values()) for g in geometry)
    require(worst < 1.0e-6, "material roundtrip")
    for item in v["tests"].values():
        require(len(item["panels"]) == 11 and len(item["patches"]) == 13, "missing side assignment")
        for patch in item["patches"]:
            for q in patch["samples"]:
                near(q["front"] + q["back"] + q["out"], 1.0, "lost window area")
    return dict(
        marks=photo["marks"],
        visible=tests[0]["visible"],
        assigned=photo["samePanel"],
        seamLevels=route_lengths(folder, key),
        stableDiscAllTurns=len(stable),
        photoLineFraction=proportions,
        observedLengthPx=length,
        minPanelMarginPx=min(m["toPanelBoundaryPx"] for item in tests for m in item["landmarks"]),
        reverseStable5px=photo["stableAt5px"],
        stableIncludingWristTurns=len(a["reverseStableAtAllTurns"]),
        visibilityChanges=a["changedVisibility"],
        maxRoundtripError=worst,
        segmentPx=tests[0]["segmentsPx"],
        outlinePx=tests[0]["outlinePx"],
        looserOutlinePx=s["loose"]["outlinePx"],
        pairedOffsetMaxMm=marks["maxArcOffsetMm"],
        readingRadiusPx=marks["maxRadiusForCoincidencePx"],
        pairedMarksAlsoUsedForFit=marks["usedForPairing"],
        exactPhotoMatch=False,
    )


def sensitivity(work, mesh, rows):
    record = read(work / "mesh/alignment.json")
    require(
        not record["registered"] and not record["usesClosestPoint"], "different material distance"
    )
    require(
        list(record["levels"]) == [s["sampling"] for s in mesh["levels"]], "mesh sensitivity levels"
    )
    result = {}
    ids = {}
    for idx, (name, level) in enumerate(record["levels"].items()):
        expected = rows[2 * idx : 2 * idx + 2]
        require(
            set(level) == ({"balanced", "free", "release"} if idx else {"release"}),
            "missing position test",
        )
        current = {}
        for k, z in level.items():
            require(
                z["intervals"] == expected[0]["intervals"] == expected[1]["intervals"]
                and z["paperDeltaMm"] < 0.0005,
                "different seam geometry",
            )
            require(
                len(z["lines"]) == len(set(r["key"] for r in z["lines"])) == 52
                and sum(r["intervals"] for r in z["lines"]) == z["intervals"],
                "incomplete material test",
            )
            a = z["all"]
            peak = max(z["lines"], key=lambda r: r["maxMm"])
            require(
                peak == z["largest"]
                and a["maxMm"] == peak["maxMm"]
                and 0 <= a["rmsMm"] <= a["maxMm"] + 1.0e-7
                and 0 <= a["medianMm"] <= a["p95Mm"] <= a["maxMm"],
                "invalid material displacement",
            )
            lengths = sum(r["lengthMm"] for r in z["lines"])
            near(lengths, a["lengthMm"], "wrong arclength")
            near(
                sum(r["lengthMm"] * r["rmsMm"] ** 2 for r in z["lines"]) / lengths,
                a["rmsMm"] ** 2,
                "inconsistent RMS",
            )
            near(
                sum(r["lengthMm"] * r["outside3mm"] for r in z["lines"]) / lengths,
                a["outside3mm"],
                "wrong arclength ratio",
            )
            current[k] = dict(**a, largest=peak["key"], pairedIds=peak["pairedPaperIds"])
        result[name] = current
        if idx:
            # The second local refinement has the previous local mesh as
            # parent. The uniform branch starts directly at the base mesh.
            parent = 1 if idx == 2 else 0
            folder = ["", "level1", "level2", "uniform"][idx]
            q = read(work / "mesh" / folder / "resolution.json")["measurements"]
            for n, key in enumerate(("balanced", "free")):
                u = q[key]
                centres = u["originalHotspotIds"]
                if not ids:
                    ids = centres
                require(centres == ids, "material patches have moved")
                for offset, side in [(parent, "original"), (idx, "refined")]:
                    prior = rows[2 * offset + n]
                    near(u[side + "Peak"], prior["loadPeakKPa"], "inconsistent nodal force", 0.0002)
                    areas = u["coreStrips"]
                    require(
                        len(areas) == 6 and all(r[side]["areaMm2"] > 0 for r in areas.values()),
                        "strip coverage",
                    )
                    reading = dict(
                        hotspot=centres[key],
                        fixed10mmKPa=u["originalHotspots10mm"][key][side]["positiveKPa"],
                        stripsKPa={ring: r[side]["positiveKPa"] for ring, r in areas.items()},
                    )
                    if "fixedMaterial" in prior:
                        require(reading == prior["fixedMaterial"], "inconsistent comparison patch")
                    prior["fixedMaterial"] = reading
    return result


def supported_lay(folder, key):
    """Geometry, support, and force evidence on the actual saved table GLB."""
    from math import dist
    from pose_bound import certify
    import numpy as np

    report = artifact(folder, key, "table")
    template = artifact(folder, key, "summary")["report"]
    require(
        report["mode"] == template["mode"]
        and report["template"] == template["template"]
        and report["fixedFold"]
        and report["guideStiffness"] == 0
        and not report["usesPhotoDirections"]
        and "directionalGuide" not in report["balance"]
        and "fixture" not in report
        and not report["usedArtworkInRelaxation"]
        and not report["physicalDrapeVerified"]
        and not report["productionReady"],
        "invalid table settings",
    )
    hashes = {
        **report["inputs"],
        "table.npz": report["coordinatesSHA256"],
        "table.glb": report["assetSHA256"],
    }
    require(
        set(hashes) == {"layer.npz", "trial.json", "glb", "table.npz", "table.glb"},
        "incomplete table inputs",
    )
    for suffix, h in hashes.items():
        require(
            sha256((folder / (key + "." + suffix)).read_bytes()).hexdigest() == h,
            "stale table " + suffix,
        )
    model = report["asset"]
    require(
        model["panels"] == 11 and model["seams"] == 52 and model["maxDeltaMm"] < 0.0002,
        "table export topology",
    )
    require(
        model["extraFoldNodesOnSeams"] == artifact(folder, key, "seam-layers")["foldSplits"]["0"],
        "incorrect table seam splits",
    )
    for g in (report["geometry"], model["geometry"]):
        layer = g["projected"]
        require(
            layer["crossings"] == layer["reversed"] == g["selfIntersections"] == 0
            and max(layer["roundtrip"].values()) < 1.0e-6,
            "unsafe table geometry",
        )
        require(
            g["depth"]["passed"]
            and g["depth"]["tableMinMm"] > 0
            and min(g["depth"]["minGapFraction"], g["radial"]["minimumFractionCapped"]) >= 0.25
            and g["radial"]["minimumAxisSlackMm"] >= -1.0e-7,
            "insufficient contact margin",
        )
    forces = report["balance"]
    require(
        forces["energyTerms"]["planarGuide"] == 0 and forces["gravityN"] > 0,
        "table support contains a fixed anchor",
    )
    near(
        forces["residualVsWeight"],
        forces["forceResidualL2MilliN"] / forces["gravityL2MilliN"],
        "table residual",
        1.0e-9,
    )
    near(
        forces["relativeForceError"],
        abs(1.0 - forces["tableN"] / forces["gravityN"]),
        "table reaction",
        1.0e-9,
    )
    test = report["localTest"]
    curved = (
        test["testedShift"] is not None
        and test["testedShift"] <= 1.0e-6
        and test["nextIncrementMaxMm"] < 0.05
    )
    equilibrium = forces["relativeForceError"] <= 0.005 and forces["residualVsWeight"] <= 0.01
    require(
        test["passed"] == curved
        and equilibrium == forces["passed"]
        and (curved and equilibrium) == report["passedConstrainedExperiment"],
        "table verdict",
    )
    photo = report["photo"]
    primary = [m for m in photo["marks"] if m["primary"]]
    require(
        len(primary) == 18
        and photo["depthSource"] == "relaxed3d"
        and sum(q["visible"] for q in primary) == photo["visible"],
        "missing height-aware photo rays",
    )
    for m in primary:
        near(dist(m["expected"], m["photo"]), m["error"], "table landmark", 1.0e-7)
        require(m["visible"] == m["ray"]["visible"], "table visibility")
    actual = np.percentile([m["error"] for m in primary], [50, 95, 100])
    near(
        actual,
        [photo["alignedContour"][k] for k in ("median", "p95", "max")],
        "table mark errors",
        1.0e-6,
    )
    rigs = artifact(folder, key, "pose-bound")
    direct = rigs["globalPose"]
    require(
        not direct["usedMarksForFit"]
        and not direct["usedOutlineForFit"]
        and rigs["usedMarksForBounds"]
        and not rigs["usedMarksForRelaxation"],
        "incorrect evidence separation",
    )
    M, t = np.asarray(direct["matrix"]), np.asarray(direct["translation"])
    scale = direct["scalePxPerMm"]
    require(scale > 0 and np.linalg.det(M) > 0, "reflected camera")
    near(M @ M.T, np.eye(2) * scale**2, "nonuniform camera", 1.0e-9)
    coords = np.array([m["ray"]["positionMm"][:2] for m in primary]) * [1, -1]
    targets = np.array([m["photo"] for m in primary])
    estimates = coords @ M + t
    near(estimates, [m["expected"] for m in direct["marks"]], "different similarity fit", 1.0e-7)
    near(
        np.linalg.norm(estimates - targets, axis=1),
        [m["error"] for m in direct["marks"]],
        "direct projection errors",
        1.0e-7,
    )
    groups = rigs["optimisticBounds"]
    require(
        set(groups) == {"all", "armL", "armR", "legL", "legR", "torso"}, "missing similarity tests"
    )
    for part, m in groups.items():
        ids = [i for i, p in enumerate(primary) if part == "all" or p["region"] == part]
        require(
            m["ids"] == ids and m["names"] == [primary[i]["name"] for i in ids], "wrong photo set"
        )
        limits = certify(coords[ids], targets[ids], np.asarray(m["estimate"]), np.asarray(m["dual"]))
        for k in ("lowerPx", "upperPx"):
            near(limits[k], m[k], "changed pose certificate", 1.0e-6)
        require(limits["upperPx"] - limits["lowerPx"] < 1.0e-4, "inconclusive bound")
    independent = max(g["lowerPx"] for k, g in groups.items() if k != "all")
    near(independent, rigs["independentPartLowerPx"], "incorrect independent lower bound", 1.0e-6)
    from camera import certify as check_camera

    camera = check_camera(primary, artifact(folder, key, "camera"))
    return dict(
        passed=curved and equilibrium,
        template=report["template"],
        balance=forces,
        localTest=test,
        camera=camera,
        directPx=direct["errorsPx"],
        globalSimilarityLowerPx=groups["all"]["lowerPx"],
        independentPartLowerPx=independent,
        directOutlinePx=direct["outlineToModelPx"],
        tableHeightMm=forces["peakHeightMm"],
        assetSHA256=report["assetSHA256"],
        glbMaxDeltaMm=model["maxDeltaMm"],
        visible=photo["visible"],
        axes=photo["axes"],
        contourMarksPx=photo["alignedContour"],
        outlinePx=photo["outline"],
        fixedFold=True,
        maximumExtension=report["threeDimensionalStrain"]["largestExtension"],
        selfIntersections=report["geometry"]["selfIntersections"],
        minVerticalRatio=report["geometry"]["depth"]["minGapFraction"],
        minObliqueRatioCapped=report["geometry"]["radial"]["minimumFractionCapped"],
    )


def certify_track(trial, chords):
    """Map the reported longest tape back through the original elements.

    No section traversal or face search from the reporting code is used.
    A sequence of 2D positions must give the same barycentrics on both
    paper versions, hit the specified stitch stations and close in 3D.
    """
    import numpy as np
    from verify import index, norm, xyz

    paper = trial["paper"]
    report = trial["report"]
    near(report["mmPerPixel"], chords["mmPerPixel"], "paper scale", 1.0e-8)
    xy = np.asarray(paper["xy"], float).reshape(-1, 2)
    ref = np.asarray(paper["referencePx"], float).reshape(-1, 2) * report["mmPerPixel"]
    edges = {a["key"]: np.array(a["pairedPaperIds"]).reshape(-1, 2) for a in paper["seams"]}
    ids = np.unique(np.vstack(list(edges.values())))
    near(norm(xy[ids] - ref[ids]).max(), chords["maximumRimMovementMm"], "maximum rim distance")
    tr = index(paper)
    surface = xyz(trial["closed"], "xyz")[index(trial["closed"])]
    panel = np.asarray(paper["panelPerFace"])
    observed = chords["sections"][chords["primaryIndex"]]
    strips = []
    faces = []
    lengths = np.zeros(2)
    for part in observed["paths"]:
        raw = np.asarray(part["rawTrackMm"])
        net = np.asarray(part["netTrackMm"])
        f = np.asarray(part["crossedFaces"])
        faces.extend(f.tolist())
        require(
            raw.shape == net.shape == (len(f) + 1, 2)
            and f.size > 0
            and f.min() >= 0
            and f.max() < len(tr),
            "invalid witness path",
        )
        require((panel[f] == paper["panels"].index(part["part"])).all(), "track on wrong panel")
        for idx, endpoint in ((0, part["start"]), (-1, part["end"])):
            t = endpoint["fraction"]
            j = endpoint["interval"]
            s = endpoint["side"]
            require(
                0 <= t <= 1 and 0 <= j < len(edges[endpoint["key"]]) - 1 and s in (0, 1),
                "missing tape address",
            )
            a, b = edges[endpoint["key"]][j : j + 2, s]
            require(
                [a, b] == endpoint["ends"] and a in tr[f[idx]] and b in tr[f[idx]], "wrong tape end"
            )
            near((1.0 - t) * xy[a] + t * xy[b], net[idx], "net tape end", 1.0e-6)
            near((1.0 - t) * ref[a] + t * ref[b], raw[idx], "original tape end", 1.0e-6)
        triangles = tr[f]
        matrix = np.concatenate([ref[triangles], np.ones((len(f), 3, 1))], axis=2)
        q = np.stack((raw[:-1], raw[1:]), axis=1)
        weights = np.concatenate([q, np.ones((len(f), 2, 1))], axis=2) @ np.linalg.inv(matrix)
        require(
            weights.min() >= -1.0e-7 and np.abs(weights).min(2).max() <= 1.0e-7,
            "not on triangle edges",
        )
        near(
            weights @ xy[triangles],
            np.stack((net[:-1], net[1:]), axis=1),
            "changed tape path",
            1.0e-6,
        )
        strips.append(weights @ surface[f])
        for i, (coords, length, chord) in enumerate(
            ((raw, "originalLengthMm", "chordMm"), (net, "paperLengthMm", "netChordMm"))
        ):
            size = norm(np.diff(coords, axis=0)).sum()
            lengths[i] += size
            near(size, part[length], "tape arc length")
            near(norm(coords[0] - coords[-1]), part[chord], "tape chord")
    require(len(set(faces)) == len(faces), "multiple traversal of the same element")
    seg = np.concatenate(strips)
    near(seg[:, 0], np.roll(seg[:, 1], 1, axis=0), "tape not closed", 1.0e-6)
    near((seg - observed["originMm"]) @ observed["normal"], 0.0, "tape is off plane", 1.0e-6)
    near(norm(seg[:, 1] - seg[:, 0]).sum(), observed["wornMm"], "tape worn length")
    near(lengths, [observed["rawMm"], observed["relaxedMm"]], "tape sum")
    return len(faces)


def check_versions(work, block, other):
    directory = work / "cases"
    base = directory / "base"
    suite = read(directory / "audit.json")
    reviews = read(base / "review.json")
    mesh = read(work / "mesh/study.json")
    fingerprint = sha256(block.read_bytes()).hexdigest()
    require(mesh["blockSHA256"] == fingerprint, "mesh results for another material file")
    require(
        set(suite["paired"]) == set(custom) | {"cl03", "twice", "balanced"}, "missing paired retest"
    )
    expected = {"base/" + k for k in matrix} | {"contact/" + k for k in custom}
    expected |= {
        folder + k
        for folder in ("adjusted/", "adjusted/contact/")
        for k in custom
        if suite["paired"][k]["revised"]
    }
    require(
        set(suite["trials"]) == expected and len(expected) == suite["checks"], "trial matrix coverage"
    )
    problems = []
    for tag in expected:
        r = suite["trials"][tag]
        if not r["digitalPass"]:
            problems.append(tag)
        else:
            require(
                r["path"]["passed"] and r["opening"]["passed"], "missing closure confirmation " + tag
            )
        require(r["blockMatched"] and r["glbMaxDeltaMm"] < 0.0002, "bad trial geometry " + tag)
    structural = reviews["candidates"]
    lineage = read(work / "lineage.json")
    other_id = sha256(other.read_bytes()).hexdigest()
    require(
        lineage["primary"]["candidateSHA256"] == fingerprint
        and lineage["alternative"]["candidateSHA256"] == other_id,
        "wrong calibration sources",
    )
    require(set(structural) == {"primary", "alternative"}, "missing comparison of heel constructions")
    for name, seams in (("primary", 52), ("alternative", 50)):
        branch = structural[name]
        origin = lineage[name]
        require(
            origin["sourceAddressesUnchanged"]
            and origin["panelCount"] == 11
            and origin["seams"] == seams
            and branch["template"] == origin["template"],
            "different paper graph",
        )
        require(branch["classifiedTips"] == 10 and all(branch["matchedTips"]), "unmatched finger")
        for r in branch["trials"].values():
            require(r["seams"] == seams and r["blockMatched"], "incomplete seam comparison")
            require(
                r["intervals"] + seams
                == origin["stations"]
                == origin["lockedStations"] + origin["insertedPairs"],
                "different seam station count",
            )
    arcs = {}
    for label, folder in (("primary", base), ("alternative", work / "second")):
        curves = artifact(folder, "reference", "arcs")
        raw = structural[label]["trials"]["reference"]
        require(
            curves["traceCoverage"] == 1
            and len(curves["panelPerimeterPx"]) == 11
            and len(curves["edges"]) == raw["intervals"]
            and len(curves["paths"]) == raw["seams"],
            "incomplete reference curve reconstruction",
        )
        near(curves["peakEdge"]["chordFeed"], raw["maxFeed"], "different paper boundary")
        arcs[label] = {
            k: curves[k] for k in ("peakEdge", "peakArc", "maxChordDeviationPx", "stationMaxErrorPx")
        }
    scales = read(work / "widths.json")
    require(
        scales["reportsChecked"] and len(scales["rings"]) == 6 and len(scales["observations"]) == 7,
        "incomplete affine sensitivity test",
    )
    for test in [*scales["observations"], scales["observedEnvelope"]]:
        near(test["relaxedErrorUpperMm"], test["relaxedErrorLowerMm"], "scale bounds", 2.0e-5)
        require(test["maxWeightedProjection"] <= 1.0e-8, "scale certificate")
    from loop_bound import assess as loop_assess

    belts = {}
    for label, folder in (("primary", base), ("alternative", work / "second")):
        loops = loop_assess(
            artifact(folder, "reference", "trial"), artifact(folder, "reference", "loop")
        )
        index = loops["limiting"]
        worst = loops["tests"][index]
        belts[label] = dict(
            minWidthCm=loops["minWidthCm"],
            limiting=index,
            certified=loops["numberCertified"],
            budgetMm=loops["comparisonOffsetMm"],
            minExcessMm=worst["minLengthExcessMm"],
            maxWidthWithBudgetCm=worst["maxWidthWithBudgetCm"],
            conflicts=loops["incompatible"],
            assumesConvexBeltForOffset=True,
            registrationFixed=True,
        )
    chart = artifact(base, "balanced", "map")
    from print_extent import audit_report

    extent = audit_report(
        artifact(base, "balanced", "trial"),
        artifact(base, "balanced", "extent"),
        root / "src/engine/regions.json",
    )
    main = structural["primary"]["trials"]["balanced"]
    lower = {}
    for mode in ("balanced", "free"):
        from chords import lower_bound

        chords = artifact(base, mode, "chords")
        sections = chords["sections"]
        require(
            chords["fixedPathsOnly"]
            and len(sections) > 25
            and sum(x["prescribed"] for x in sections) == 25,
            "missing chord tracks",
        )
        low = []
        for row in sections:
            values = [s["chordMm"] for s in row["paths"]]
            x = lower_bound(values, row["wornMm"] / (1 + row["minimumExtension"]))["radiusMm"]
            near(x, row["required"]["radiusMm"], "chord inequality")
            radius = lower_bound(values, row["relaxedMm"])["radiusMm"]
            near(radius, row["observed"]["radiusMm"], "chord inequality on observed lengths")
            require(radius <= chords["maximumRimMovementMm"] + 1.0e-5, "rim movement too small")
            if row["prescribed"]:
                low.append(x)
        k = chords["primaryIndex"]
        require(sections[k]["prescribed"], "profile not in screen")
        near(sections[k]["required"]["radiusMm"], max(low), "wrong largest bound")
        count = certify_track(artifact(base, mode, "trial"), chords)
        lower[mode] = dict(
            maximumRimMovementMm=chords["maximumRimMovementMm"],
            necessaryMm=max(low),
            section=sections[k]["name"],
            fixedPathsOnly=True,
            verifiedFaces=count,
        )
    require(
        chart["stations"] == main["seams"] + main["intervals"]
        and chart["edges"] == main["intervals"] == 1152
        and len(chart["panels"]) == 11,
        "missing seam addresses",
    )
    require(len(chart["seams"]) == 52 and chart["projectionMaxErrorMm"] < 1.0e-6, "mapping sample")
    sheet = chart["sheet"]
    require(
        len(sheet["registered"]) == 11
        and not sheet["rollWidthKnown"]
        and not sheet["seamAllowanceIncluded"],
        "sheet accounting",
    )
    for name, key in (("reference", "rawAreaMm2"), ("solved", "areaMm2")):
        s = sheet[name]
        require(
            len(s["pairs"]) == 55
            and 0.0 < s["fractionOfBounds"] <= 1.0
            and s["fixedLayoutMinIntervalMm"] > 0.0,
            "invalid sheet interval",
        )
        near(s["netAreaMm2"], sum(p[key] for p in chart["panels"]), "different paper area", 1.0e-5)
    packing = {}
    for name in ("balanced", "reference"):
        plan = artifact(base, name, "packing")
        require(
            not plan["changedShape"] and not plan["rotated"] and not plan["productionReady"],
            "changed the pattern to estimate footprint",
        )
        require(
            [a["widthMm"] for a in plan["widths"]] == [1500.0, 1600.0, 1800.0],
            "missing material widths",
        )
        for w in plan["widths"]:
            if w["feasible"]:
                require(
                    w["gapMm"] >= 22.0 - 1.0e-6
                    and w["borderMm"] >= 12.0 - 1.0e-6
                    and len(w["panelOffsetMm"]) == 11
                    and not any(w["contours"].values()),
                    "sheet spacing",
                )
        packing[name] = plan
    assignment = read(work / "roles.json")
    require(
        not assignment["usedArtwork"] and len(assignment["tests"]) == 4, "missing blind role tests"
    )
    inference = all(
        s["remaining"] == [dict(back="E", sole="B", thumb="D")] for s in assignment["tests"]
    )
    variants = read(work / "ambiguity.json")
    require(
        len(variants["options"]) == 8 and not variants["includesArtwork"],
        "incomplete seam alternatives",
    )
    plausible = [s["flags"] for s in variants["options"] if not s["bounds"][-1]["excluded"]]
    fork = {}
    for name in ("fork", "fork-other"):
        probe = read(work / (name + ".json"))
        require(
            probe["conditionalOnEndpointsAndOtherSeams"]
            and not probe["originalStitchPositionsVerified"]
            and not probe["productionReady"]
            and probe["counts"]["tried"] == 120
            and probe["maxFeed"] == 0.15
            and probe["counts"]["distinctAnchors"] == len(probe["solutions"]) > 0
            and probe["endpoints"]["diagnosticOnly"],
            "incomplete fork alternatives",
        )
        fork[name] = probe["counts"]
    profiles = {"base/" + k for k in ("reference", "balanced", "free")}
    for key in custom:
        revised = suite["paired"][key]["revised"]
        for prefix in ("adjusted/", "adjusted/contact/") if revised else ("base/", "contact/"):
            profiles.add(prefix + key)
    examples = {k: profile(artifact(directory, k, "trial")) for k in sorted(profiles)}
    paths = read(work / "gltf.json")
    detailed = read(work / "mesh/gltf.json")
    expected_models = {"cases/" + k + ".glb" for k in expected}
    expected_models |= {"cases/base/" + k + ".table.glb" for k in ("reference", "balanced")}
    wanted = {"balanced", "free", "local", "reference"}
    expected_models |= {"second/" + k + ".glb" for k in wanted}
    require(
        len(paths) == len(expected_models) and {x["path"] for x in paths} == expected_models,
        "check model set",
    )
    require(len(detailed) == 8 and len({x["path"] for x in detailed}) == 8, "missing fine models")
    require(
        all(row["numErrors"] == row["numWarnings"] == 0 for row in paths + detailed), "GLB format"
    )
    tamper = artifact(base, "balanced", "negative")
    require(len(tamper) >= 35 and all(r["rejected"] for r in tamper), "corruption not detected")
    gpu = read(work / "projection.json")
    require(gpu["count"] == 8000 and gpu["passed"] and gpu["maxMm"] <= 0.001, "GPU projection")
    levels = [base, work / "mesh/level1", work / "mesh/level2", work / "mesh/uniform"]
    require(
        [s["sampling"] for s in mesh["levels"]] == ["base", "junctions1", "junctions2", "uniform"],
        "not all mesh comparisons run",
    )
    rows = [
        standing(work, folder, k, a[k])
        for folder, a in zip(levels, mesh["levels"], strict=True)
        for k in ("balanced", "free")
    ]
    require(rows[-1]["faces"] == 4 * rows[0]["faces"], "incomplete uniform refinement")
    displacements = sensitivity(work, mesh, rows)
    max_res = max(s[k]["relativeResidual"] for s in rows for k in ("open", "closed"))
    local = [min(s["movingRange"][0] for s in rows), max(s["movingRange"][1] for s in rows)]
    photo = {k: facing(base, k) for k in ("reference", "balanced")}
    verified_poses = all(
        q["assigned"] == q["marks"] == q["stableIncludingWristTurns"] == q["stableDiscAllTurns"]
        for q in photo.values()
    )
    choice = reviews["staticChecksPassed"] and inference
    net = suite["balancedStaticScreen"] and all(v["passed"] for v in suite["paired"].values())
    grading = {}
    for name, spec in custom.items():
        label = ("adjusted/" if suite["paired"][name]["revised"] else "base/") + name
        target = suite["gradeTargets"][label]
        require(len(target["sections"]) == 25, "missing sizing targets " + label)
        maximum = max(abs(q["relaxedMm"] - q["targetMm"]) for q in target["sections"].values())
        require(
            target["passed"] and maximum <= 1.0 and maximum == target["maxErrorMm"],
            "invalid grade " + label,
        )
        grading[name] = maximum
    finer = mesh["standingAllLevels"] and all(s["passed"] for s in rows)
    gauges = local[0] >= 0.0 and local[1] <= 0.18
    bands = all(row["bandPass"] for row in rows)
    # An engineering check on the numerical discrete model. No direct
    # statement about the pressure on soft tissue follows from this bound.
    balance = max_res <= 0.01
    table = {k: supported_lay(base, k) for k in ("reference", "balanced")}
    checks = dict(
        bodyMatrix=net,
        refinedStanding=finer,
        bothHeelCandidates=bool(choice),
        neckAndLimbGauges=bands,
        gravityWithFixedFold=all(row["passed"] for row in table.values()),
        noLocalCoreShortening=gauges,
        firstOrderResidualBelowOnePercent=balance,
    )
    clearance = {}
    for folder in (base, work / "mesh/uniform"):
        for key in ("balanced", "free"):
            c = artifact(folder, key, "clearance")
            require(c["radiusMm"] == 3 and len(c["groups"]) == 14, "incomplete body clearance")
            for patch in [*c["groups"].values(), c["whole"]]:
                require(
                    0 <= patch["nearLower"] <= patch["nearUpper"] <= 1.0 + 1.0e-8
                    and patch["nearUpper"] - patch["nearLower"] <= 0.01000001
                    and 0 <= patch["maxUpperMm"] - patch["maxLowerMm"] <= 0.2000001,
                    "unresolved clearance",
                )
            clearance[folder.name + "/" + key] = c["whole"]
    return dict(
        template=structural["primary"]["template"],
        blockSHA256=fingerprint,
        lineage=lineage,
        checks=checks,
        passedBalancedStanding=bool(net and finer and gauges and bands and balance),
        passedInferredNet=suite["inferredNetStaticScreen"],
        checksInBodyMatrix=len(expected),
        gradeMaxMm=grading,
        glbCount=len(paths) + len(detailed) - 2,
        rejectedCorruptions=len(tamper),
        projector=gpu,
        initialOrControlFailures=sorted(problems),
        paired=suite["paired"],
        meshPairs=rows,
        seamDisplacement=displacements,
        worstRelativeResidual=max_res,
        movingExtensionRange=local,
        clearance=clearance,
        topology=dict(
            panelCount=11,
            stationPairs=chart["stations"],
            intervalPairs=chart["edges"],
            pathCount=len(chart["seams"]),
            classifiedFingers=structural["primary"]["classifiedTips"],
            candidateRolesConsistent=inference,
            plausibleWithFivePixelFreedom=plausible,
            forkPairingsWithFixedEndpoints=fork,
            registeredForkProfiles=examples,
            originalForkPositionConfirmed=False,
        ),
        chordSensitivity=arcs,
        fixedTrackScaleSensitivity=scales["observedEnvelope"],
        sheet=sheet,
        packing=packing,
        slidingBelts=belts,
        rimMovementBounds=lower,
        illustrationExtent=extent,
        cuttingLineVerified=False,
        frontPanelAttributionStable=verified_poses,
        photo=photo,
        table=table,
        exactPhotoMatch=False,
        hiddenSeamsConfirmed=False,
        pressureVerified=False,
        physicalDrapeVerified=False,
        productionReady=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--block", type=Path, default=root / "public/cuts/ZF-Atlas-6.zfsew")
    parser.add_argument(
        "--other-block",
        type=Path,
        default=Path(__file__).with_name("fixtures") / "ZF-Atlas-6-straight.zfsew",
    )
    parser.add_argument("--audit-only", action="store_true")
    cli = parser.parse_args()
    result = check_versions(cli.work, cli.block, cli.other_block)
    result["replayedFromCoordinates"] = cli.audit_only
    result["projectorExercisedInThisRun"] = not cli.audit_only
    write(cli.work / "verdict.json", result)
    print(
        "Balanced standing",
        result["passedBalancedStanding"],
        "inferred net",
        result["passedInferredNet"],
    )
    print("Stable panel identification", result["frontPanelAttributionStable"], "no print release")
    if not all(result["checks"].values()):
        raise SystemExit("Inspect verdict.json for failed checks.")

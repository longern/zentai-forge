"""Recheck two candidate seam graphs against the same mandrel and photo.

Each candidate directory must contain balanced, free, reference and local
trial/GLB files from benchmark.py. Put the solved balanced.layer.npz and
reference.layer.npz beside them, or use --solve-layers. Appearance is
reported separately, never approved from a single photograph.
"""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from accept import compare, read, write, root
from block import decode
from layout import summarize
from photo import paper_checks, registration
from reverse import invert
import silhouette
from verify import audit, build_native, require

here = Path(__file__).resolve().parent


def sensitivity(meta):
    """Change only photo axes. A numerical stress test, not a confidence interval.

    Translate each end of a given axis by 5 px (cardinal displacements),
    independently. Compare the point predictions for all pairs of endpoint
    perturbations, including no perturbation. Never feed them back to the mesh.
    """
    moves = np.array([[0, 0], [5, 0], [-5, 0], [0, 5], [0, -5]])
    result = {}
    for k, v in meta["originalAxes"].items():
        marks = [m for m in meta["landmarks"] if m["primary"] and m["region"] == k]
        x = np.array([m["flat"] for m in marks])
        target = np.array([m["photo"] for m in marks])
        errors = []
        for a in moves:
            for b in moves:
                m, t = registration(np.asarray(v), np.array(meta["referenceAxes"][k]) + [a, b])
                errors.append(np.linalg.norm(x @ m + t - target, axis=1))
        for m, row in zip(marks, np.array(errors).T):
            require(abs(row[0] - m["error"]) < 1e-7, "unperturbed prediction changed")
            result[m["name"]] = [float(row.min()), float(row.max())]
    return result


def projection(case, prefix, *, regenerate=False):
    filename = str(prefix)
    with np.load(filename + ".layer.npz", allow_pickle=False) as d:
        # Evaluate directly from the solved geometry, never read precomputed
        # scores. No need to trust an optimizer success flag.
        meta = summarize(case, d, [])
        if regenerate:
            # Downstream checks consume layer.json. Reconstruct it from
            # coordinates so stale landmarks cannot influence the replay.
            write(Path(filename + ".layer.json"), meta)
        shape = json.loads((here / "outline.json").read_text())
        z, fit = silhouette.run(d, meta["originalAxes"], meta["referenceAxes"], shape)
        posed = silhouette.check(meta, z, d)
        inverse = invert(case, d, z, posed)
        write(Path(filename + ".reverse.json"), inverse)
    require(meta["count"] == posed["count"] == 18, "incomplete photo landmarks")
    require(fit["crossings"] == 0 and fit["reversed"] == 0, "invalid silhouette")
    limits = sensitivity(meta)
    title = [
        "marker",
        "role",
        "panel",
        "source_x",
        "source_y",
        "parent_face",
        "w0",
        "w1",
        "w2",
        "photo_x",
        "photo_y",
        "pred_x",
        "pred_y",
        "visible",
        "error_px",
        "distance_visible_band_px",
        "outline_x",
        "outline_y",
        "outline_error_px",
        "axis_min_px",
        "axis_max_px",
    ]
    with open(filename + ".landmarks.csv", "w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(title)
        for v, p in zip(meta["landmarks"], posed["landmarks"]):
            ray = v["ray"]
            require(v["name"] == p["name"], "mark order")
            writer.writerow(
                [
                    v["name"],
                    "primary" if v["primary"] else "other",
                    *v["paper"],
                    ray["sourceFace"],
                    *ray["sourceBary"],
                    *v["photo"],
                    *v["expected"],
                    ray["visible"],
                    v["error"],
                    v.get("distanceToVisibleBand"),
                    *p["expected"],
                    p["error"],
                    *limits.get(v["name"], ("", "")),
                ]
            )
    return dict(
        geometry=meta["geometry"],
        visiblePrimary=meta["visible"],
        marks=meta["count"],
        segmentPx=meta["pose"],
        visibleSegmentPx=meta["visiblePose"],
        outlinePx=posed["allPrimaryPx"],
        axisSensitivity5px=limits,
        bands={
            q["name"]: q["distanceToVisibleBand"]
            for q in meta["landmarks"]
            if "distanceToVisibleBand" in q
        },
        silhouette=fit,
        reverse={k: v for k, v in inverse.items() if k != "landmarks"},
        productionReady=False,
        physicalDrape=False,
    )


def examine(folder, block, lib, solve):
    template = decode(block)
    if solve:
        subprocess.run(
            [sys.executable, here / "layout.py", folder / "balanced", folder / "reference"],
            check=True,
        )
    standard = read(folder, "balanced")
    sections = standard["measurementsCm"]
    require(not standard["report"]["customBody"], "requires the reference mandrel")
    require(standard["report"]["mode"] == "balanced", "unexpected baseline")
    checks = paper_checks(standard)
    records = {}
    for key in ("balanced", "free", "local", "reference"):
        print("Recheck", folder, key, flush=True)
        case = standard if key == "balanced" else read(folder, key)
        require(
            case["measurementsCm"] == sections and case["contact"] == standard["contact"],
            "different mandrel",
        )
        r = case["report"]
        require(
            r["fabric"] == "CL02" and r["lineNPerMPerMm"] == 180 and r["iterations"] == 1024,
            "comparison settings",
        )
        require(r["mode"] == ("balanced" if key == "free" else key), "comparison mode")
        require(r["backingKPaPerMm"] == (0 if key == "free" else 1.5), "comparison backing")
        checked = audit(case, lib, folder / (key + ".glb"), template, sections)
        write(folder / (key + ".verify.json"), checked)
        records[key] = checked
        if key in ("reference", "balanced"):
            checked["photo"] = projection(case, folder / key, regenerate=not solve)
        if key == "free":
            passed = compare(standard, case)
    tips = checks["tipNearestMatch"]
    require(len(tips) == 10, "finger count")
    return dict(
        template=template["header"]["id"],
        trials=records,
        pairedStanding=passed,
        classifiedTips=sum(tips),
        matchedTips=tips,
        tipDistanceMm=checks["seamEndToTipMm"],
        toFabricMm=[x["gapMm"] for x in checks["tipProjections"]],
        rawNetPassed=records["reference"]["digitalPass"],
        appearanceVerified=False,
        productionReady=False,
    ), standard


def main(args):
    result = {}
    with TemporaryDirectory() as tmp:
        lib = build_native(tmp)
        first, body = examine(args.directory, args.block, lib, args.solve_layers)
        result["primary"] = first
        if args.other:
            require(args.other_block is not None, "missing second block")
            alternate, m = examine(args.other, args.other_block, lib, args.solve_layers)
            require(alternate["template"] != first["template"], "same block in both branches")
            require(body["measurementsCm"] == m["measurementsCm"], "measurements differ")
            for k in ("bodyXYZ", "bodyIndex"):
                require(body["contact"][k] == m["contact"][k], "candidate mandrel changed")
            result["alternative"] = alternate
    # Deliberately separate positional checks from image reconstruction.
    checks = [v["pairedStanding"] and v["classifiedTips"] == 10 for v in result.values()]
    records = dict(
        candidates=result,
        productionReady=False,
        appearanceVerified=False,
        staticChecksPassed=all(checks),
    )
    write(args.directory / "review.json", records)
    for k, r in result.items():
        print(k, "paired", r["pairedStanding"], "tips", r["classifiedTips"], "raw", r["rawNetPassed"])
        for name in ("reference", "balanced"):
            photo = r["trials"][name]["photo"]
            print(name, photo["visiblePrimary"], photo["segmentPx"], photo["outlinePx"])
    return records


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--block", type=Path, default=root / "public/cuts/ZF-Atlas-6.zfsew")
    cli.add_argument("--other", type=Path)
    cli.add_argument("--other-block", type=Path)
    cli.add_argument("--solve-layers", action="store_true")
    if not main(cli.parse_args())["staticChecksPassed"]:
        raise SystemExit(1)

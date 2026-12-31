"""Reproducible two-condition digital screening. Never releases a print job.

Run with a directory for work files and the local browser flags accepted
by benchmark.py. --audit-only rechecks exported coordinates without WebGPU.
"""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from block import decode

from verify import audit, build_native, near, norm, require


root = Path(__file__).resolve().parents[2]
matrix = json.loads(Path(__file__).with_name("cases.json").read_text())
custom = {k: v for k, v in matrix.items() if v.get("inputs")}


def read(folder, name, kind="trial"):
    return json.loads((folder / (name + "." + kind + ".json")).read_text())


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def full_run(args, folder, options, stage="standard", seed=None):
    if args.audit_only or not options:
        return
    from benchmark import benchmark

    folder.mkdir(exist_ok=True, parents=True)
    cfg = folder / "config.json"
    write(cfg, options)
    benchmark(
        argparse.Namespace(
            out=folder,
            config=cfg,
            block=args.block,
            chromium=args.chromium,
            swiftshader=args.swiftshader,
            retest=seed if stage == "contact" else None,
            revise=seed if stage == "revision" else None,
        )
    )


def compare(a, b):
    require(a["measurementsCm"] == b["measurementsCm"], "inconsistent measurements")
    require(a["contact"] == b["contact"], "inconsistent registration")
    for k in ("template", "mode", "fabric", "lineNPerMPerMm", "bendingRigidityMicroNm", "thresholds", "adjustment"):
        require(a["report"].get(k) == b["report"].get(k), "inconsistent pair: " + k)
    require(
        a["report"]["backingKPaPerMm"] == 1.5 and b["report"]["backingKPaPerMm"] == 0,
        "boundary conditions",
    )
    require(a["paper"] == b["paper"], "retest paper changed")
    require(a["open"]["initialXYZ"] == b["open"]["initialXYZ"], "different initial lips")
    return bool(a["report"]["digitalPass"] and b["report"]["digitalPass"])


def check_change(before, after):
    """A revision may move material vertices, never a model vertex or a seam address."""
    require(before["contact"] == after["contact"], "revision changed registration")
    for k, v in before["paper"].items():
        if k != "xy":
            require(v == after["paper"][k], "revision changed " + k)
    a = after["report"]["adjustment"]
    q = norm((np.array(before["paper"]["xy"]) - after["paper"]["xy"]).reshape(-1, 2))
    near([np.sort(q)[len(q) // 2], q.max()], [a["medianMm"], a["maxMm"]], "revision displacement")
    require(
        0 < len(a["rounds"]) <= 6 and a["rounds"][-1].get("supported") is True, "revision history"
    )


def grade_audit(case, baseline):
    """Check the 25 initial targets on the exported contact registration.

    Use a second implementation of the oblique frames and the two sets
    of plane/triangle intersections. Rest and placed lengths come from
    each trial itself. These are pre-sewing targets, not the final fit.
    """
    from sections import measure
    from verify import xyz, near

    placed = xyz(case["contact"], "placedXYZ")
    records = measure(case, brief=True, additional_pose=placed)["rows"]
    if baseline is None:
        return records
    require(set(records) == set(baseline) and len(records) == 19, "missing grading planes")
    supplied = {
        q["key"] + ("-" + q["side"] if q["side"] else ""): q for q in case["report"]["initialBands"]
    }
    require(set(supplied) == set(records), "missing inspected section")
    result = {}
    for key, v in records.items():
        target = v["wornMm"] / (1.0 + baseline[key]["extension"])
        q = supplied[key]
        near(
            [baseline[key]["wornMm"], baseline[key]["relaxedMm"], target],
            [q["originalWorn"], q["original"], q["target"]],
            "different reference gauge " + key,
            0.01,
        )
        result[key] = dict(placedMm=v["wornMm"], relaxedMm=v["relaxedMm"], targetMm=target)
    # verify.audit has checked each horizontal contour length, the
    # change in mandrel circumference and the corresponding target.
    for row in case["report"]["initialRings"]:
        result[row["key"]] = dict(
            placedMm=row["worn"], relaxedMm=row["relaxed"], targetMm=row["target"]
        )
    require(len(result) == 25, "wrong grading target count")
    for row in result.values():
        row["errorMm"] = abs(row["relaxedMm"] - row["targetMm"])
    error = max(q["errorMm"] for q in result.values())
    return dict(sections=result, maxErrorMm=error, passed=error <= 1.0)


def suite(args):
    folder = args.directory
    first = folder / "base"
    contact = folder / "contact"
    tuned = folder / "adjusted"
    full_run(args, first, matrix)
    retest = {k: dict(v, support=dict(line=180, backing=0)) for k, v in custom.items()}
    full_run(args, contact, retest, "contact", first)
    retry = {k: v for k, v in custom.items() if not compare(read(first, k), read(contact, k))}
    full_run(args, tuned, retry, "revision", contact)
    trials = {}
    block = decode(args.block)
    baseline = read(first, "balanced")
    ref_bands = grade_audit(baseline, None)
    grade_targets = {}
    with tempfile.TemporaryDirectory() as tmp:
        lib = build_native(tmp)
        for sub, group in [
            (first, matrix),
            (contact, retest),
            (tuned, retry),
            (tuned / "contact", retry),
        ]:
            for key, options in group.items():
                name = str((sub / key).relative_to(folder))
                print("Audit", name, flush=True)
                case = read(sub, key)
                require(
                    case["format"] == "ZF-SEWN-3", name + " requires the complete screening record"
                )
                require(
                    case["report"].get("separator") == "normal",
                    name + " requires normal-facing contact",
                )
                r = case["report"]
                require(all("local" in item for item in r["rings"]), name + " missing local gauges")
                summary = read(sub, key, "summary")
                require(
                    summary["report"] == r and summary["measurementsCm"] == case["measurementsCm"],
                    name + " summary",
                )
                require(summary["requestedCm"] == options.get("inputs", {}), name + " inputs")
                require(
                    r["fabric"] == options.get("fabric", "CL02")
                    and r["mode"] == options.get("mode", "balanced"),
                    name + " configuration",
                )
                support = dict(options.get("support", dict(line=180, backing=1.5)))
                if sub == tuned / "contact":
                    support["backing"] = 0
                require(
                    r["backingKPaPerMm"] == support["backing"]
                    and r["lineNPerMPerMm"] == support["line"],
                    name + " supports",
                )
                require(r.get("bendingRigidityMicroNm") == 12.0, name + " bending rigidity")
                require(r["iterations"] == options.get("iterations", 1024), name + " iteration count")
                require(r["customBody"] == bool(options.get("inputs")), name + " custom mandrel")
                if not r["customBody"]:
                    require(
                        case["contact"] == baseline["contact"]
                        and case["measurementsCm"] == baseline["measurementsCm"],
                        name + " default mandrel",
                    )
                checked = audit(case, lib, sub / (key + ".glb"), block, baseline["measurementsCm"])
                if r["customBody"] and sub in (first, tuned):
                    grade_targets[name] = grade_audit(case, ref_bands)
                write(sub / (key + ".verify.json"), checked)
                trials[name] = dict(
                    checked,
                    reason=r["failures"],
                    mode=r["mode"],
                    fabric=r["fabric"],
                    inputs=summary["requestedCm"],
                    ringExtension=[a["extension"] for a in r["rings"]],
                )
    pairs = {}
    for k in custom:
        a, b = (tuned, tuned / "contact") if k in retry else (first, contact)
        if k in retry:
            check_change(read(first, k), read(tuned, k))
        grading = grade_targets[("adjusted/" if k in retry else "base/") + k]
        pairs[k] = dict(
            revised=k in retry, passed=compare(read(a, k), read(b, k)) and grading["passed"]
        )
    for k, free in [("balanced", "free"), ("cl03", "softFree"), ("twice", "freeTwice")]:
        pairs[k] = dict(revised=False, passed=compare(read(first, k), read(first, free)))
    base = baseline
    for k in ("weak", "quarter", "halfBacking", "halfLine", "cl03", "twice"):
        d = read(first, k)
        require(
            d["paper"] == base["paper"] and d["contact"] == base["contact"],
            "sensitivity changed paper: " + k,
        )
    sensitivity = all(
        v["digitalPass"]
        for k, v in trials.items()
        if k.startswith("base/") and not v["inputs"] and v["mode"] == "balanced"
    )
    result = dict(
        checks=len(trials),
        gradeTargets=grade_targets,
        paired=pairs,
        trials=trials,
        balancedStaticScreen=all(v["passed"] for v in pairs.values()) and sensitivity,
        inferredNetStaticScreen=trials["base/reference"]["digitalPass"],
        appearanceVerified=False,
        productionReady=False,
    )
    write(folder / "audit.json", result)
    print(
        "Verified",
        len(trials),
        "trials, including failed diagnostics. Balanced standing only:",
        result["balancedStaticScreen"],
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--block", type=Path, default=root / "public/cuts/ZF-Atlas-6.zfsew")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--chromium")
    parser.add_argument("--swiftshader", action="store_true")
    if not suite(parser.parse_args())["balancedStaticScreen"]:
        raise SystemExit(1)

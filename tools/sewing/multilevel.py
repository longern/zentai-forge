"""Run and independently remeasure the standing trial at three resolutions.

The default block and each subdivision use identical template fit, two
boundary conditions and a linear prolongation of the same opening. A failed
physical screen is a valid study result. Use --expect-pass to also fail the
command when this digital screen does not pass.
"""

from argparse import ArgumentParser, Namespace
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

from accept import read, root, write
from resolution import resolve
from verify import require

src = Path(__file__).resolve().parent
keys = ("balanced", "free")


def run_pair(output, block, args, parents=None):
    from benchmark import benchmark

    benchmark(
        Namespace(
            out=output,
            block=block,
            chromium=args.chromium,
            swiftshader=args.swiftshader,
            config=src / "refined.json",
            refinement=parents,
            revise=None,
            retest=None,
        )
    )


def describe(folder, name):
    report = read(folder, name, "summary")["report"]
    t = report["topology"]
    return dict(
        faces=t["faces"],
        panels=t["panels"],
        seams=t["seams"],
        template=report["template"],
        digitalPass=report["digitalPass"],
        failures=report["failures"],
        corePass=report["corePass"],
        openPeak=report["open"]["peak"],
        closedPeak=report["closed"]["peak"],
        maxGapMm=report["seams"]["gapMax"],
        maxFeed=report["seams"]["maxFeed"],
        rings={r["key"]: r["extension"] for r in report["rings"]},
        gauges={r["key"]: r["local"] for r in report["rings"] if "local" in r},
        open=report["open"],
        closed=report["closed"],
        load=report["load"],
    )


def study(args):
    work = args.out
    work.mkdir(exist_ok=True, parents=True)
    block = args.block
    levels = [args.coarse or work / "level0", work / "level1", work / "level2"]
    uniform = getattr(args, "uniform", False)
    if uniform:
        levels.append(work / "uniform")
    templates = [block] + [d / "refined.zfsew" for d in levels[1:]]
    if not args.audit_only:
        if not args.model:
            raise SystemExit("Specify --model with the output of prepare.mjs.")
        subprocess.run(
            [
                sys.executable,
                src / "sweep.py",
                block,
                work,
                "--model",
                args.model,
                *(["--uniform"] if uniform else []),
            ],
            check=True,
        )
        if not args.coarse:
            run_pair(levels[0], block, args)
        for i in (1, 2):
            run_pair(levels[i], templates[i], args, [block, *levels[1 : i + 1]])
        if uniform:
            run_pair(levels[3], templates[3], args, [block, levels[3]])
    files = [d / (key + ".glb") for d in levels for key in keys]
    with (work / "gltf.json").open("w") as f:
        subprocess.run(["node", src / "validate-glb.mjs", *files], stdout=f, check=True)
    reports = []
    for i, folder in enumerate(levels):
        for name in keys:
            sample = read(folder, name)
            summary = read(folder, name, "summary")
            for field in ("report", "measurementsCm"):
                require(sample[field] == summary[field], "summary mismatch: " + field)
            r = sample["report"]
            require(
                not r["customBody"]
                and r["mode"] == "balanced"
                and r["fabric"] == "CL02"
                and r["iterations"] == 1024
                and r["lineNPerMPerMm"] == 180,
                "wrong benchmark conditions",
            )
        row = {name: describe(folder, name) for name in keys}
        row["sampling"] = ["base", "junctions1", "junctions2", "uniform"][i]
        if i:
            parent = 0 if i == 3 else i - 1
            resolve(
                Namespace(
                    base=levels[parent],
                    fine=folder,
                    block=templates[parent],
                    original=levels[0],
                    via=levels[1 : parent + 1],
                    same_start=True,
                    junctions=i != 3,
                    uniform=i == 3,
                )
            )
            res = json.loads((folder / "resolution.json").read_text())
            row["registrationErrorMm"] = res["refinement"]["max3DChangeMm"]
            row["junctionCount"] = len(res["measurements"]["balanced"]["junctions10mm"])
            row["maxOpeningDeviationMm"] = max(
                a["openingDifferenceMm"] for a in res["measurements"].values()
            )
            row["maxVirtualForceResidualMilliN"] = max(
                a["maxForceResidualMilliN"] for a in res["measurements"].values()
            )
        row["pairPassed"] = all(row[k]["digitalPass"] for k in keys)
        reports.append(row)
    result = dict(
        blockSHA256=sha256(block.read_bytes()).hexdigest(),
        levels=reports,
        standingAllLevels=all(row["pairPassed"] for row in reports),
        pressureVerified=False,
        photoConfirmed=False,
        productionReady=False,
    )
    write(work / "study.json", result)
    print("Paired standing screen by level:", [row["pairPassed"] for row in reports])
    if args.expect_pass and not result["standingAllLevels"]:
        raise SystemExit("One or more standing checks failed. See study.json.")
    return result


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--block", type=Path, default=root / "public/cuts/ZF-Atlas-6.zfsew")
    cli.add_argument("--model", type=Path)
    cli.add_argument(
        "--uniform", action="store_true", help="include a separate full 1-to-4 subdivision"
    )
    cli.add_argument(
        "--coarse", type=Path, help="optional existing full-resolution base pair, e.g. cases/base"
    )
    cli.add_argument("--chromium")
    cli.add_argument("--swiftshader", action="store_true")
    cli.add_argument(
        "--audit-only", action="store_true", help="recompute from exported coordinates, no GPU"
    )
    cli.add_argument("--expect-pass", action="store_true")
    study(cli.parse_args())

"""Replay one graded cut on meshes prepared by multilevel.py.

Keep the customer's net, body and initial geometry identical up to f32
export rounding. Recompute all forces and constraints on the child mesh.
The supplied source is a benchmark prefix, not the neutral mesh.
"""

from argparse import ArgumentParser, Namespace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from accept import compare, read, root, write
from block import decode
from refine import validate
from resolution import interp, xyz2
from verify import Shell, audit, build_native, index, norm, require, xyz


def areas(flat, faces):
    points = flat[np.asarray(faces).reshape(-1, 3)]
    return -np.linalg.det(points[:, 1:] - points[:, :1]) / 2


def subdivide(block, fine, mapping, neutral, paper, rest, opening):
    edges, seams = mapping["paperEdges"], mapping["sewnEdges"]
    parent = mapping["parent"]
    validate(block, fine, neutral, parent, edges, seams)
    result = interp(paper, edges)
    old = areas(paper, block["index"])
    new = areas(result, fine["index"])
    require(
        min(new) > 0 and np.max(abs(np.bincount(parent, new) - old)) < 1e-7,
        "subdivision changed the graded material",
    )
    return result, interp(rest, seams), interp(opening, edges)


def unchanged(ideal, current, count):
    # Midpoints of packed values and packed midpoints differ by up to
    # one ULP per axis. The parent's vertices must be bit-identical.
    require(np.array_equal(current[:count], ideal[:count]), "changed original vertex")
    limit = norm(np.spacing(np.max(abs(ideal), axis=0).astype(np.float32)))
    error = norm(ideal - current)
    require(np.max(error) <= limit, "changed child vertex")
    return float(np.max(error))


def solve(args, folder, stages, request, paper):
    from benchmark import benchmark

    folder.mkdir(exist_ok=True, parents=True)
    config = folder / "config.json"
    write(
        config,
        {
            key: {
                "full": True,
                "inputs": request,
                "fixed": paper.ravel().tolist(),
                "support": {"line": 180, "backing": value},
            }
            for key, value in (("free", 0), ("balanced", 1.5))
        },
    )
    benchmark(
        Namespace(
            out=folder,
            config=config,
            chromium=args.chromium,
            swiftshader=args.swiftshader,
            block=stages[-1] / "refined.zfsew",
            refinement=[args.block, *stages],
            revise=None,
            retest=None,
        )
    )


def study(args, lib):
    prefix = args.source
    require(
        args.out.resolve()
        not in {args.mesh.resolve(), args.base.resolve(), prefix.parent.resolve()},
        "use a separate output folder",
    )
    header = read(prefix.parent, prefix.name, "summary")
    start = read(prefix.parent, prefix.name)
    cfg = start["report"]
    require(
        header["report"] == cfg
        and header["measurementsCm"] == start["measurementsCm"]
        and header["requestedCm"]
        and cfg["customBody"]
        and cfg["mode"] == "balanced"
        and cfg["fabric"] == "CL02"
        and cfg["lineNPerMPerMm"] == 180
        and cfg["iterations"] == 1024,
        "expected a graded CL02 trial with its input measurements",
    )
    seed = read(args.base, "free")
    require(not seed["report"]["customBody"], "expected a neutral registration")
    neutral = Shell(lib, xyz(seed["contact"], "bodyXYZ"), index(seed["contact"], "bodyIndex"))
    baseline = decode(args.block)
    template_cm = seed["measurementsCm"]
    audit(seed, lib, args.base / "free.glb", baseline)
    parent = audit(start, lib, Path(str(prefix) + ".glb"), baseline, template_cm)
    paper = xyz2(start["paper"]["xy"])
    rest = xyz(start["contact"], "placedXYZ")
    lips = xyz(start["open"], "initialXYZ")
    result = {
        "blockSHA256": sha256(args.block.read_bytes()).hexdigest(),
        "netSHA256": sha256(paper.astype("<f8").tobytes()).hexdigest(),
        "parentPass": parent["digitalPass"],
        "levels": {},
        "productionReady": False,
    }
    args.out.mkdir(exist_ok=True, parents=True)
    status = args.out / "study.json"
    write(status, {"complete": False, "productionReady": False})
    for key in args.levels:
        levels = ["level1", "level2"] if key == "level2" else [key]
        stages = [args.mesh / name for name in levels]
        block = baseline
        flat, reference, opening = paper, rest, lips
        for d in stages:
            fine = decode(d / "refined.zfsew")
            with np.load(d / "correspondence.npz", allow_pickle=False) as data:
                flat, reference, opening = subdivide(
                    block, fine, data, neutral, flat, reference, opening
                )
            block = fine
        group = args.out / key
        require(group.resolve() != stages[-1].resolve(), "use a separate output folder")
        if not args.audit_only:
            solve(args, group, stages, header["requestedCm"], flat)
        supported, free = samples = [read(group, k) for k in ("balanced", "free")]
        row = {"passed": compare(supported, free), "faces": block["header"]["faces"]}
        for name, sample in zip(("balanced", "free"), samples, strict=True):
            summary = read(group, name, "summary")
            r = sample["report"]
            require(
                r == summary["report"]
                and summary["requestedCm"] == header["requestedCm"]
                and sample["measurementsCm"]
                == summary["measurementsCm"]
                == start["measurementsCm"],
                "changed measurements or report",
            )
            for k in ("bodyXYZ", "bodyIndex"):
                require(start["contact"][k] == sample["contact"][k], "changed body surface")
            for k in (
                "mode",
                "fabric",
                "materialNPerM",
                "iterations",
                "thresholds",
                "lineNPerMPerMm",
                "bendingRigidityMicroNm",
            ):
                require(r[k] == cfg[k], "changed setting " + k)
            require(
                r.get("fixedPaper")
                and len(r["history"]) == 1
                and np.array_equal(flat.ravel(), sample["paper"]["xy"]),
                "paper was regraded",
            )
            placed = unchanged(reference, xyz(sample["contact"], "placedXYZ"), len(rest))
            initial = unchanged(opening, xyz(sample["open"], "initialXYZ"), len(lips))
            check = audit(sample, lib, group / (name + ".glb"), block, template_cm)
            write(group / (name + ".verify.json"), check)
            row[name] = {
                "initialDriftMm": initial,
                "referenceDriftMm": placed,
                "openPeak": check["open"]["peak"],
                "closedPeak": check["closed"]["peak"],
                "maxGapMm": check["maxGapMm"],
                "digitalPass": check["digitalPass"],
                "failures": r["failures"],
            }
        result["levels"][key] = row
        print(key, row, flush=True)
    result.update(
        complete=True,
        passed=parent["digitalPass"] and all(v["passed"] for v in result["levels"].values()),
    )
    write(status, result)
    if args.expect_pass and not result["passed"]:
        raise SystemExit("A standing check failed. See study.json.")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument(
        "--source",
        type=Path,
        required=True,
        help="path prefix of a complete graded benchmark export",
    )
    cli.add_argument(
        "--base", type=Path, required=True, help="neutral benchmark, containing free.trial.json"
    )
    cli.add_argument("--mesh", type=Path, required=True, help="multilevel.py output folder")
    cli.add_argument("--block", type=Path, default=root / "public/cuts/ZF-Atlas-6.zfsew")
    cli.add_argument(
        "--levels",
        nargs="+",
        choices=["level1", "level2", "uniform"],
        default=["level1", "level2", "uniform"],
    )
    cli.add_argument("--chromium")
    cli.add_argument("--swiftshader", action="store_true")
    cli.add_argument("--audit-only", action="store_true")
    cli.add_argument("--expect-pass", action="store_true")
    args = cli.parse_args()
    with TemporaryDirectory() as work:
        study(args, build_native(work))

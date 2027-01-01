"""Measure a sewn transfer without using texture colours or the PNG proof.

Accept full trial JSONs from benchmark.py. The Node program computes the
piecewise affine addresses. A separate native BVH supplies the geometrically
closest points to the four material samples inside each cloth face.
"""

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CUTS = HERE.parents[2] / "public" / "cuts"
sys.path.insert(0, str(HERE.parent))
from verify import Shell, build_native, norm, require


SITES = [[1 / 3] * 3, [0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.1, 0.1, 0.8]]


def describe(y):
    a, b, c, d = np.percentile(y, [50, 95, 99, 100])
    return dict(median=a, p95=b, p99=c, max=d)


def paper_faces(case):
    p = case["paper"]
    t = np.asarray(p["index"]).reshape(-1, 3)
    xy = np.asarray(p["xy"]).reshape(-1, 2)
    return xy[t]


def ride(net, ids, case):
    """Transport the original paper samples onto another mechanical solve.

    No design reference, nearest point or transfer coordinates enter this
    step. Check the complete sheets, then solve at the original millimetres.
    """
    paper, closed = case["paper"], case["closed"]
    dst = paper_faces(case)
    t = np.asarray(paper["index"]).reshape(-1, 3)
    h = np.asarray(closed["index"]).reshape(-1, 3)
    require(np.array_equal(np.asarray(paper["paperToSewn"])[t], h), "wrong weld")
    count = len(net)
    # refine.split emits corners A/B/C, then the central triangle.
    if len(dst) == count:
        faces = np.broadcast_to(np.arange(count)[:, None], (count, len(SITES)))
        expected = net
        labels = ids
    elif len(dst) == 4 * count:
        faces = 4 * np.arange(count)[:, None] + [3, 0, 1, 2]
        ab = 0.5 * (net + np.roll(net, -1, axis=1))
        corners = np.concatenate((net, ab), axis=1)
        children = [[0, 3, 5], [3, 1, 4], [5, 4, 2], [3, 4, 5]]
        expected = corners[:, children].reshape(dst.shape)
        labels = np.repeat(ids, 4)
    else:
        raise ValueError("only identical or uniformly subdivided nets can be compared")
    require(np.array_equal(paper["panelPerFace"], labels), "changed panels")
    # Use the trial's exact paper, never the display GLB or rounded texels.
    require(np.array_equal(expected, dst), "changed paper")
    target = np.asarray(SITES) @ net
    q = dst[faces]
    mat = q[:, :, 1:] - q[:, :, :1]
    w = ((target - q[:, :, 0])[:, :, None] @ np.linalg.inv(mat))[:, :, 0]
    weights = np.concatenate((1 - w.sum(-1, keepdims=True), w), axis=-1)
    require(weights.min() > 0, "original station changed child")
    xyz = np.asarray(closed["xyz"]).reshape(-1, 3)
    result = np.einsum("ijk,ijkl->ijl", weights, xyz[h[faces]])
    return result.reshape(-1, 3)


def replay(file, src, shell, cloth, mapped, ids):
    other = json.loads(file.read_text())
    require(other["report"]["digitalPass"], "failed second trial")
    for field in ["format", "units"]:
        require(other[field] == src[field], "different record format")
    for field in ["bodyIndex", "bodyXYZ"]:
        require(other["contact"][field] == src["contact"][field], "different wearer")
    for field in ["materialNPerM", "bendingRigidityMicroNm", "lineNPerMPerMm", "fabric"]:
        require(other["report"].get(field) == src["report"].get(field), "different fabric")
    panels = src["paper"]["panels"]
    require(panels == other["paper"]["panels"], "changed panel list")
    pos = ride(paper_faces(src), np.asarray(src["paper"]["panelPerFace"]), other)
    _, nearest, _ = shell.nearest(pos)
    d = {
        "materialShiftMm": norm(pos - cloth),
        "closestOffsetMm": norm(nearest - mapped),
        "distanceToDesignMm": norm(pos - mapped),
        "bodyGapMm": norm(pos - nearest),
    }
    return dict(
        file=file.name,
        faces=len(other["closed"]["index"]) // 3,
        backingKPaPerMm=other["report"]["backingKPaPerMm"],
        all={k: describe(v) for k, v in d.items()},
        panels={
            key: {k: describe(v[ids == i]) for k, v in d.items()} for i, key in enumerate(panels)
        },
    )


def measure(folder, lib, args, trial):
    subprocess.run(
        [
            "node",
            "--experimental-strip-types",
            HERE / "sample.mjs",
            folder,
            args.block,
            args.map,
            trial,
            *([args.design] if args.design else []),
        ],
        check=True,
    )
    info = json.loads((folder / "registration.json").read_text())
    source = json.loads(trial.read_text())
    body = source["contact"]
    x = np.array(body["bodyXYZ"]).reshape(-1, 3)
    t = np.array(body["bodyIndex"]).reshape(-1, 3)
    y = np.array(source["closed"]["xyz"]).reshape(-1, 3)
    h = np.array(source["closed"]["index"]).reshape(-1, 3)
    panels = np.array(source["paper"]["panels"])
    ids = np.repeat(source["paper"]["panelPerFace"], len(SITES))
    # Sample the cloth, not the design probes used by the file proof.
    cloth = (np.asarray(SITES) @ y[h]).reshape(-1, 3)
    mapped = np.fromfile(folder / "samples.bin", float).reshape(-1, 3)
    require(mapped.shape == cloth.shape and np.isfinite(mapped).all(), "incomplete registration")
    shell = Shell(lib, x, t)
    _, nearest, _ = shell.nearest(cloth)
    _, on_body, _ = shell.nearest(mapped)
    require(norm(on_body - mapped).max() < 1.0e-6, "mapped point off design")
    a, b, c = y[h].transpose(1, 0, 2)
    n = np.cross(b - a, c - a)
    n = np.repeat(n / norm(n)[:, None], len(SITES), axis=0)
    delta = mapped - nearest
    # Displacement in the local cloth tangent plane. A diagnostic only,
    # particularly where two fingers are almost equally close.
    along = norm(delta - (delta * n).sum(1)[:, None] * n)
    gap = norm(nearest - cloth)
    offset = norm(delta)
    distance = norm(mapped - cloth)
    require((distance + 1.0e-6 >= gap).all(), "invalid closest point")
    records = dict(
        closestOffsetMm=offset,
        tangentOffsetMm=along,
        bodyGapMm=gap,
        distanceToDesignMm=distance,
        extraDistanceMm=distance - gap,
    )

    def stats(index):
        return {k: describe(v[index]) for k, v in records.items()}

    worst = []
    for i in np.argsort(-offset)[:10]:
        worst.append(
            dict(
                face=int(i // len(SITES)),
                panel=str(panels[ids[i]]),
                xyzMm=cloth[i].tolist(),
                mappedMm=mapped[i].tolist(),
                nearestMm=nearest[i].tolist(),
                **{k: v[i] for k, v in records.items()},
            )
        )
    return dict(
        trial=trial.name,
        **info,
        stations=len(cloth),
        all=stats(slice(None)),
        panels={name: stats(ids == i) for i, name in enumerate(panels)},
        largestOffsets=worst,
        replay=[replay(file, source, shell, cloth, mapped, ids) for file in args.wear],
        productionReady=False,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path, nargs="+")
    parser.add_argument("--block", type=Path, default=CUTS / "ZF-Atlas-6.zfsew")
    parser.add_argument("--map", type=Path, default=CUTS / "ZF-Atlas-6.zfmap")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--design", type=Path, help="Measure any closed solid-colour boundaries on a matching GLB without changing the fit")
    parser.add_argument(
        "--wear",
        action="append",
        default=[],
        type=Path,
        help="Repeat the same print on a second solve of this paper without registering again",
    )
    args = parser.parse_args()
    if args.wear and len(args.trials) != 1:
        parser.error("--wear requires one original trial")
    reports = []
    with tempfile.TemporaryDirectory() as work:
        folder = Path(work)
        (folder / "sites.json").write_text(json.dumps(SITES))
        lib = build_native(folder, motion=False)
        for path in args.trials:
            info = measure(folder, lib, args, path)
            print(
                path,
                info["segments"],
                "continuous subintervals",
                info["all"]["closestOffsetMm"],
                flush=True,
            )
            reports.append(info)
    args.out.write_text(json.dumps(reports, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()

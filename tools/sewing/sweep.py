"""Create a nested sequence of conforming meshes at all high-angle junctions.

Only the original traced material metric and the registered shell determine
which edges are split. A relief pass must therefore face the same test as
its parent. This step uses no prior stress or selected problem IDs.
"""

import argparse
from pathlib import Path
import tempfile

import numpy as np

from block import decode
from refine import attach, fan_angles, save_step
from verify import Shell, build_native, require


def uniform(block, body, path):
    """Split every triangle into four, including every stitch interval."""
    y = attach(block, body)
    # Bound the path length from any vertex by the total edge length.
    t = block["paperToSewn"][block["index"].reshape(-1, 3)]
    radius = float(np.linalg.norm(y[t] - y[np.roll(t, 1, axis=1)], axis=2).sum() + 1.0)
    child, report = save_step(block, body, y, [0], radius, path, "uniform")
    require(report["faces"] == 4 * block["header"]["faces"], "incomplete uniform subdivision")
    for (_, old), (_, new) in zip(block["seams"], child["seams"]):
        require(len(new) == 2 * len(old) - 2, "incomplete interval subdivision")
    print(
        path,
        report["faces"],
        "faces, all edges split, registration error",
        report["max3DChangeMm"],
        "mm",
        flush=True,
    )


def sweep(source, body, out, radius=18.0, angle=480.0, levels=2, include_uniform=False):
    block = decode(source)
    require(
        (levels > 0 or (include_uniform and levels == 0)) and 360 < angle < 720,
        "invalid sweep settings",
    )
    if include_uniform:
        uniform(block, body, out / "uniform")
    last = None
    for level in range(1, levels + 1):
        # Old vertex numbers are retained. No new midpoint of a regular edge
        # should itself introduce an excess angle.
        centres = np.flatnonzero(fan_angles(block)[1] > np.deg2rad(angle)).tolist()
        require(last is None or centres == last, "subdivision changed the set of junctions")
        last = centres
        path = out / f"level{level}"
        block, report = save_step(block, body, attach(block, body), centres, radius, path, "fan")
        print(
            path,
            len(centres),
            "junctions",
            report["faces"],
            "faces, registration error",
            report["max3DChangeMm"],
            "mm",
            flush=True,
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("block", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--model", type=Path, required=True, help="output from prepare.mjs")
    cli.add_argument("--radius", type=float, default=18.0)
    cli.add_argument("--angle", type=float, default=480.0)
    cli.add_argument("--levels", type=int, default=2)
    cli.add_argument(
        "--uniform", action="store_true", help="also refine the entire garment independently"
    )
    args = cli.parse_args()
    xyz = np.fromfile(args.model / "default.body", "<f4").reshape(-1, 3).astype(float) * 1000
    triangles = np.fromfile(args.model / "tri.raw", "<u4").reshape(-1, 3).astype(int)
    with tempfile.TemporaryDirectory() as tmp:
        sweep(
            args.block,
            Shell(build_native(tmp), xyz, triangles),
            args.out,
            args.radius,
            args.angle,
            args.levels,
            args.uniform,
        )

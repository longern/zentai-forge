"""Measure the finger room on an independent standing export, without artwork."""

import argparse
import json
from pathlib import Path

import numpy as np

from accept import root, write
from fit_digits import tip_distances
from sections import chamber
from verify import index, near, norm, normal, require, section_segments, xyz


def frame(cap, tip):
    """Fit the axis to the distal part of one digit, excluding neighbouring digits."""
    centre = cap.mean(0)
    _, values, axes = np.linalg.svd(cap - centre, full_matrices=False)
    require(
        len(values) == 3 and values[0] > 1.1 * values[1] and values[2] > 0, "ambiguous finger axis"
    )
    sign = np.sign(axes[0] @ (tip - centre))
    require(sign != 0, "ambiguous direction")
    axis = axes[0] * sign
    origin = centre + axis * np.max((cap - centre) @ axis)
    u = axes[1]
    return origin, np.column_stack((u, axis, normal(np.cross(u, axis))))


def section(body, skin, cloth, surface, net, cut, depth):
    """Select the unique closed loop around the same axis on both surfaces."""
    require(depth > 0, "invalid distance from tip")
    _, b, _ = section_segments(body, skin, body, skin, -depth, through=[0, 0])
    faces, w, r = section_segments(cloth, surface, net, cut, -depth, through=[0, 0])
    near(w[:, 1], np.roll(w[:, 0], -1, axis=0), "open cloth contour", 1e-6)
    near(b[:, 1], np.roll(b[:, 0], -1, axis=0), "open body contour", 1e-6)
    # Neighbouring segments on the paper can be on different pieces.
    # Check the local address of BOTH endpoints before adding each length.
    a = net[cut[faces]]
    c = cloth[surface[faces]]
    gradient = np.linalg.solve(a[:, 1:] - a[:, :1], c[:, 1:] - c[:, :1])
    near((r - a[:, :1]) @ gradient + c[:, :1], w, "incorrect section address", 1e-6)

    def length(z):
        return float(norm(z[:, 1] - z[:, 0]).sum())

    body_mm, paper_mm, worn_mm = length(b), length(r), length(w)
    require(min(body_mm, paper_mm, worn_mm) > 0, "empty finger section")
    h = chamber(b[:, 0][:, [0, 2]], w[:, 0][:, [0, 2]])
    return dict(
        depthMm=depth,
        bodyMm=body_mm,
        paperMm=paper_mm,
        wornMm=worn_mm,
        extension=worn_mm / paper_mm - 1,
        meanHullGapMm=h["meanSupportExcessMm"],
        maxInPlaneGapMm=h["maxInPlaneGapMm"],
        bodyHullInside=h["bodyHullInside"],
    )


def measure(trial, depths=(10, 20)):
    points = xyz(trial["contact"], "bodyXYZ")
    skin = index(trial["contact"], "bodyIndex")
    cloth = xyz(trial["closed"], "xyz")
    surface = index(trial["closed"])
    flat = index(trial["paper"])
    net = np.asarray(trial["paper"]["xy"]).reshape(-1, 2)
    require(
        np.array_equal(np.array(trial["paper"]["paperToSewn"])[flat], surface), "wrong paper weld"
    )
    labels = json.loads((root / "src/engine/fingertips.json").read_text())
    tips = [k["vertex"] for k in labels]
    report = []
    for label, i, d in zip(labels, tips, tip_distances(points, skin, tips), strict=True):
        # A fixed 47 mm neighbourhood fits a direction for the two
        # inspection planes. Never infer the size from the artwork.
        origin, R = frame(points[d < 47.0], points[i])
        x, y = (points - origin) @ R, (cloth - origin) @ R
        rows = [section(x, skin, y, surface, net, flat, v) for v in depths]
        report.append(dict(side=label["side"], finger=label["finger"], rows=rows))
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trials", nargs="+", type=Path)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    rows = []
    for path in args.trials:
        trial = json.loads(path.read_bytes())
        rows.append(
            dict(
                file=str(path),
                digitalPass=trial["report"]["digitalPass"],
                digits=measure(trial),
                productionReady=False,
            )
        )
        print(path, len(rows[-1]["digits"]), "digit sections measured")
    write(args.out, rows)

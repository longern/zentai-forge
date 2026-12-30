"""Trace local stretch and in-plane force along actual circumferential cuts.

This does not convert stress into skin pressure. It deliberately excludes
the backing springs, collision reactions, numerical compression stiffness
and fold barrier. Moving arcs use actual deformed length and include the
wrap-around interval. Long arcs reveal what a whole-ring mean can hide.
"""

from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np

from accept import write
from verify import index, membrane_stress, near, norm, percentile, require, section_segments, xyz


def moving_arcs(length, rest, tension, width):
    """Exact min/max of a sliding arc, including windows spanning the seam."""
    perimeter = length.sum()
    require(0 < width < perimeter and length.min() > 0 and rest.min() > 0, "invalid arc dimensions")
    s = np.r_[0.0, np.tile(length, 2).cumsum()]
    # Every integral is piecewise linear between starts and ends of cells.
    # The min/max length ratio has the same candidates as the integral of
    # relaxed length per unit worn length.
    knots = s[: len(length)]
    starts = np.unique(np.r_[knots, (knots - width) % perimeter])

    def integrate(values):
        primitive = np.r_[0.0, np.tile(values, 2).cumsum()]
        return np.interp(starts + width, s, primitive) - np.interp(starts, s, primitive)

    extension = width / integrate(rest) - 1
    line = integrate(tension * length) / width
    return dict(
        minExtension=float(extension.min()),
        maxExtension=float(extension.max()),
        minTensionNPerM=float(line.min()),
        maxTensionNPerM=float(line.max()),
        lowAtMm=float(starts[extension.argmin()]),
        highAtMm=float(starts[extension.argmax()]),
    )


def tension(gradient, direction, stiffness):
    # First Piola stress and deformation are stored transposed. J is the
    # deformed-to-reference area ratio. Test the spatial membrane stress
    # along the tangent of the actual (possibly noncircular) 3D cut.
    first = membrane_stress(gradient, stiffness)
    ratio = norm(np.cross(gradient[:, 0], gradient[:, 1]))
    require(np.min(ratio) > 1e-9, "collapsed ring face")
    spatial = first.transpose(0, 2, 1) @ gradient / ratio[:, None, None]
    near(spatial, spatial.transpose(0, 2, 1), "asymmetric membrane stress")
    return np.einsum("ni,nij,nj->n", direction, spatial, direction)


def analyse(trial):
    p = trial["paper"]
    report = trial["report"]
    x = xyz(trial["closed"], "xyz")
    t = index(trial["closed"])
    q = np.array(p["xy"], float).reshape(-1, 2)
    flat = index(p)
    result = {}
    for row in report["rings"]:
        face, ends, uv = section_segments(x, t, q, flat, row["level"])
        near(ends[:, 1], np.roll(ends[:, 0], -1, axis=0), "discontinuous ring", 1e-7)
        seg = ends[:, 1] - ends[:, 0]
        a = norm(seg)
        r = norm(uv[:, 1] - uv[:, 0])
        mask = a > 1.0e-7
        keep = face[mask]
        a, r = a[mask], r[mask]
        require(min(r) > 0, "collapsed paper interval")
        frac = a / r - 1
        direction = seg[mask] / a[:, None]
        y = x[t[keep]]
        v = q[flat[keep]]
        gradient = np.linalg.solve(v[:, 1:] - v[:, :1], y[:, 1:] - y[:, :1])
        near(
            np.einsum("ni,nij->nj", uv[mask, 1] - uv[mask, 0], gradient),
            seg[mask],
            "wrong ring direction",
        )
        line = tension(gradient, direction, report["materialNPerM"])
        mean = a.sum() / r.sum() - 1
        near(mean, row["extension"], "section mismatch", 1.0e-5)
        near(np.average(frac, weights=r), mean, "weighted strain mismatch")
        windows = {}
        for width in (30, 60):
            win = moving_arcs(a, r, line, width)
            if "local" in row:
                shown = row["local"]["mm" + str(width)]
                near(
                    [win["minExtension"], win["maxExtension"]],
                    [shown["min"], shown["max"]],
                    "local gauge differs from browser",
                )
            for part in ("low", "high"):
                d = win[part + "AtMm"]
                mid = (d + 0.5 * width) % a.sum()
                arcs = np.r_[0.0, a.cumsum()]
                k = min(len(a) - 1, np.searchsorted(arcs, mid, side="right") - 1)
                pos = ends[mask][k, 0] + (mid - arcs[k]) * direction[k]
                win[part + "CenterXYZmm"] = pos.tolist()
                win[part + "Face"] = int(keep[k])
                win[part + "Panel"] = p["panels"][p["panelPerFace"][keep[k]]]
            windows[str(width)] = win
        result[row["key"]] = dict(
            levelMm=row["level"],
            segments=len(a),
            wornMm=float(a.sum()),
            relaxedMm=float(r.sum()),
            extension=float(mean),
            minExtension=float(frac.min()),
            p05Extension=percentile(frac, r, 0.05),
            p95Extension=percentile(frac, r),
            maxExtension=float(frac.max()),
            shorterBy1PctWornMm=float(a[frac < -0.01].sum()),
            meanTensionNPerM=float(np.average(line, weights=a)),
            p05TensionNPerM=percentile(line, a, 0.05),
            p95TensionNPerM=percentile(line, a),
            windows=windows,
        )
    return dict(
        template=report["template"],
        backing=report["backingKPaPerMm"],
        material=report["fabric"],
        rings=result,
        pressureVerified=False,
        productionReady=False,
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("prefixes", type=Path, nargs="+")
    args = cli.parse_args()
    for pre in args.prefixes:
        table = analyse(json.loads(Path(str(pre) + ".trial.json").read_text()))
        write(Path(str(pre) + ".rings.json"), table)
        print(pre)
        for key, row in table["rings"].items():
            pair = row["windows"]["30"]
            print(
                key,
                f"{row['extension']:.1%}",
                "30mm",
                f"{pair['minExtension']:.1%}",
                f"{pair['maxExtension']:.1%}",
                "shorter",
                round(row["shorterBy1PctWornMm"], 2),
                "mm",
                "tension",
                round(row["meanTensionNPerM"], 2),
                "N/m",
            )

"""Hand-roll sensitivity of the two-sided fold. Never choose a turn by colour.

Solve the whole layout at each fixed test angle, before consulting any marks.
Reconstruct front/back labels and marker addresses independently on replay.
Angles probe sensitivity, without estimating a real pose distribution.
"""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from accept import write
from layout import cut, run, summarize, root
from reverse import invert
import silhouette
from verify import norm, require


def fold_segments(d, owners):
    """Return both paper addresses for every common front/back boundary edge."""
    t = d["T"]
    loop = d["b"]
    n = int(t.max()) + 1
    keys = np.sort(np.stack([loop, np.roll(loop, -1)], axis=1), axis=1)
    query = np.sort(np.stack([t, np.roll(t, -1, axis=1)], axis=2), axis=2)
    ids = np.isin(query[:, :, 0] * n + query[:, :, 1], keys[:, 0] * n + keys[:, 1])
    q, j = np.nonzero(ids)
    require(len(q) == 2 * len(loop), "incomplete fold")
    paths = d["R"][q[:, None], np.column_stack([j, (j + 1) % 3])]
    panels = owners[d["parents"][q]]
    require(np.all(norm(paths[:, 0] - paths[:, 1]) > 0), "empty fold segment")
    return {name: paths[panels == name] for name in np.unique(panels)}


def nearest(p, segments):
    base = segments[:, 0]
    v = segments[:, 1] - base
    t = ((p - base) * v).sum(1) / (v * v).sum(1)
    q = base + v * np.clip(t, 0.0, 1.0)[:, None]
    d = norm(q - p)
    i = d.argmin()
    return float(d[i]), q[i].tolist()


def evaluate(trial, d, roll):
    # Require the same prescribed front/back split, even in audit-only mode.
    diagnostics = {}
    *_, side, loop, ref = cut(trial, 10.0, roll=roll, diagnostics=diagnostics)
    for key, x in dict(s=side, b=loop, **ref).items():
        if np.issubdtype(x.dtype, np.floating):
            require(x.shape == d[key].shape and np.max(abs(x - d[key])) < 1e-6, "wrong roll: " + key)
        else:
            require(np.array_equal(x, d[key]), "wrong roll: " + key)
    meta = summarize(trial, d, [])
    outline = json.loads((root / "outline.json").read_text())
    z, fit = silhouette.run(d, meta["originalAxes"], meta["referenceAxes"], outline)
    require(fit["crossings"] == fit["reversed"] == 0, "invalid image alignment")
    marks = silhouette.check(meta, z, d)
    inverse = invert(trial, d, z, marks)
    p = trial["paper"]
    owner = np.asarray(p["panels"])[p["panelPerFace"]]
    folds = fold_segments(d, owner)
    records = []
    for source, posed, address in zip(
        meta["landmarks"], marks["landmarks"], inverse["landmarks"], strict=True
    ):
        if not source["primary"]:
            continue
        require(source["name"] == address["name"] == posed["name"], "mismatched marks")
        name = source["paper"][0]
        point = source["paper"][1:]
        margin, near = nearest(point, folds[name]) if name in folds else (None, None)
        ray = source["ray"]
        require(posed["visible"] == bool(d["s"][ray["face"]] > 0), "wrong depth")
        records.append(
            dict(
                name=source["name"],
                panel=name,
                visible=posed["visible"],
                sourcePx=point,
                sourceFace=ray["sourceFace"],
                sourceBary=ray["sourceBary"],
                foldDistancePx=margin,
                closestFoldPx=near,
                observedPx=source["photo"],
                predictedPx=posed["expected"],
                projectedErrorPx=posed["error"],
                observedPanel=address["observedPanels"],
                toPanelBoundaryPx=address["toPanelBoundaryPx"],
                disc5px=address["disc5px"],
                boundaryType=address["boundaryType"],
                boundaryPx=address["boundaryPx"],
                sameAtAll5=address["sameAtAll5"],
                bandDistancePx=posed.get("distanceToVisibleBand"),
            )
        )
    return dict(
        rollDeg=roll,
        forearms=diagnostics,
        geometry=meta["geometry"],
        primary=marks["count"],
        visible=marks["visible"],
        segmentsPx=meta["pose"],
        outlinePx=marks["allPrimaryPx"],
        reversePanel=inverse["samePanel"],
        reverseStable5px=inverse["stableAt5px"],
        landmarks=records,
    )


def observations(prefix, library=None):
    trial = json.loads(Path(str(prefix) + ".trial.json").read_text())
    trials = []
    for roll, tag in ((0, ""), (-15, ".turn-minus"), (15, ".turn-plus")):
        path = Path(str(prefix) + tag + ".layer.npz")
        if roll and library is not None:
            d, _ = run(trial, library, roll=roll)
            np.savez_compressed(path, **d)
        else:
            with np.load(path, allow_pickle=False) as f:
                d = dict(f)
        report = evaluate(trial, d, roll)
        print(
            prefix, roll, report["visible"], report["reversePanel"], report["outlinePx"], flush=True
        )
        trials.append(report)
    stable = []
    changed = []
    discs = []
    for marks in zip(*(row["landmarks"] for row in trials), strict=True):
        initial = marks[0]
        require(
            all(
                x["name"] == initial["name"]
                and x["panel"] == initial["panel"]
                and x["sourcePx"] == initial["sourcePx"]
                for x in marks
            ),
            "source address changed",
        )
        if all(x["sameAtAll5"] for x in marks):
            stable.append(initial["name"])
        if all(x["disc5px"] for x in marks):
            discs.append(initial["name"])
        if len(set(x["visible"] for x in marks)) > 1:
            changed.append(initial["name"])
    result = dict(
        tests=trials,
        reverseStableAtAllTurns=stable,
        discStableAtAllTurns=discs,
        changedVisibility=changed,
        source="fixed pose alternatives, no internal artwork used for guidance",
        physicalDrape=False,
        exactPhotoMatch=False,
        productionReady=False,
    )
    write(Path(str(prefix) + ".turn.json"), result)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prefix", type=Path, nargs="+")
    cli.add_argument("--audit-only", action="store_true")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as work:
        library = None
        if not args.audit_only:
            library = Path(work) / "layout.so"
            subprocess.run(
                ["g++", "-O3", "-std=c++17", "-fPIC", "-shared", root / "layout.cpp", "-o", library],
                check=True,
            )
        for prefix in args.prefix:
            observations(prefix, library)

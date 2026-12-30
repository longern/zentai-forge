"""Independently repeat the two-layer comparison with a weaker pose prior.

Keep the original result alongside this sensitivity run. Never select the
best result per feature. The same silhouette registration and annotations
are applied to both after all coordinates have been fixed.
"""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from accept import write
from layout import root, run, summarize, audit_layout
from lines import measure
from reverse import invert
import silhouette
from verify import norm, require


def check(prefix, library=None):
    def file(suffix):
        return Path(str(prefix) + suffix)

    case = json.loads(file(".trial.json").read_text())
    with np.load(file(".layer.npz"), allow_pickle=False) as f:
        primary = dict(f)
    audit_layout(case, primary)
    if library:
        other, history = run(case, library, release=primary)
        np.savez_compressed(file(".loose.layer.npz"), **other)
    else:
        with np.load(file(".loose.layer.npz"), allow_pickle=False) as f:
            other = dict(f)
        history = json.loads(file(".loose.layer.json").read_text())["history"]
    for key in ("b", "s", "parents", "T", "M", "R", "U"):
        require(np.array_equal(primary[key], other[key]), "incompatible release: " + key)
    # Recalculate both measurements, including the baseline.
    outline = json.loads((root / "outline.json").read_text())
    marks = json.loads((root / "feature-lines.json").read_text())
    result = {}
    for label, d in (("guided", primary), ("loose", other)):
        meta = summarize(case, d, [] if label == "guided" else history)
        z, fit = silhouette.run(d, meta["originalAxes"], meta["referenceAxes"], outline)
        posed = silhouette.check(meta, z, d)
        posed.update(alignment=fit, physicalDrape=False, productionReady=False)
        require(fit["crossings"] == fit["reversed"] == 0, "invalid posed image")
        reverse = invert(case, d, z, posed)
        strokes = measure(case, d, z, meta, marks)
        if label == "loose":
            if library:
                np.save(file(".loose.posed.npy"), z)
            else:
                require(
                    norm(np.load(file(".loose.posed.npy"), allow_pickle=False) - z).max() < 1e-5,
                    "released image changed",
                )
            write(file(".loose.layer.json"), meta)
            write(file(".loose.posed.json"), posed)
            write(file(".loose.reverse.json"), reverse)
            write(file(".loose.lines.json"), strokes)
        result[label] = dict(
            geometry=meta["geometry"],
            primary=meta["count"],
            visible=meta["visible"],
            segmentPx=meta["pose"],
            outlinePx=posed["allPrimaryPx"],
            alignment=fit,
            linesPx={
                x["key"]: (x["outlineFit"]["photoToVisible"]["medianPx"] if x["outlineFit"] else None)
                for x in strokes["features"]
            },
            sleeveStations=strokes["sleeveStations"],
        )
    delta = norm(other["x"] - primary["x"])
    result.update(
        foldChanged=False,
        unregisteredShiftMm=dict(median=float(np.median(delta)), max=float(delta.max())),
        exactPhotoMatch=False,
        physicalDrape=False,
        productionReady=False,
    )
    write(file(".sensitivity.json"), result)
    print(
        prefix,
        *[
            (k, result[k]["segmentPx"]["median"], result[k]["outlinePx"]["median"])
            for k in ("guided", "loose")
        ],
        flush=True,
    )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prefix", type=Path, nargs="+")
    cli.add_argument("--audit-only", action="store_true")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        lib = None
        if not args.audit_only:
            lib = Path(tmp) / "layout.so"
            subprocess.run(
                ["g++", "-std=c++17", "-O3", "-shared", "-fPIC", root / "layout.cpp", "-o", lib],
                check=True,
            )
        for item in args.prefix:
            check(item, lib)

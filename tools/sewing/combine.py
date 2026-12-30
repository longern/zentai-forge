"""Combine independent corrections of the same immutable draft pattern.

Inputs can contain only net material coordinates and an ID change. Summing
the corrections does not imply independent loads. Forward solves on the
combined mesh must still be performed from scratch.
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from calibration import Paper
from verify import norm, require


def combine(draft, changes, out, name=None):
    original = Paper(draft)
    known = {original.source.resolve()}
    paths = []
    amendments = []
    for entry in changes:
        candidate = Paper(entry)
        original.check_correspondence(candidate)
        require(candidate.source.resolve() not in known, "repeated material change")
        known.add(candidate.source.resolve())
        paths.append(hashlib.sha256(candidate.source.read_bytes()).hexdigest())
        amendments.append(candidate.xy - original.xy)
    require(len(set(paths)) == len(paths) >= 2, "need different independent proposals")
    require((Path(out) / "candidate.zfsew").resolve() not in known, "must keep source patterns")
    offsets = np.stack(amendments)
    overlap = np.sort(norm(offsets), axis=0)[-2]
    return original.store(
        out,
        original.xy + offsets.sum(0),
        dict(
            method="combined",
            sources=paths,
            maxOverlapMm=float(overlap.max()),
            overlapsOverOneMm=int((overlap > 1).sum()),
        ),
        name or original.block["header"]["id"] + "-combined",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("draft", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("changes", type=Path, nargs="+")
    cli.add_argument("--name")
    args = cli.parse_args()
    combine(args.draft, args.changes, args.out, args.name)

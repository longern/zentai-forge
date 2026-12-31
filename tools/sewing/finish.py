"""Name an unapproved calibration candidate without touching its paper geometry."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from accept import write
from calibration import Paper
from lineage import digest
from relief import save, jacobian
from verify import require, norm, planar_audit


def hashfile(path):
    return sha256(path.read_bytes()).hexdigest()


def finalize(seed, source, target, branch, *, registration=None):
    require(target.resolve() not in {seed.resolve(), source.resolve()}, "use a separate output file")
    before = Paper(seed)
    candidate = Paper(source)
    before.check_correspondence(candidate)
    original = before.block["header"]["id"]
    require(
        original == ("ZF-Atlas-6" if branch == "primary" else "ZF-Atlas-6-straight"),
        "wrong draft for this branch",
    )
    _, area = jacobian(candidate.xy, candidate.tri)
    links = candidate.links
    owners = np.full(len(candidate.xy), -1)
    owners[candidate.tri.ravel()] = np.repeat(candidate.block["panelPerFace"], 3)
    require(owners.min() >= 0, "unowned paper node")
    rims = planar_audit(links.reshape(-1, 2), candidate.xy, owners)
    require(not any(rims.values()), "invalid contour")
    widths = norm(candidate.xy[links[:, :, 1]] - candidate.xy[links[:, :, 0]])
    mismatch = float((widths.max(1) / widths.min(1) - 1).max())
    require(mismatch <= 0.15, "unbalanced seam lengths")
    recorded = registration or json.loads(
        (Path(__file__).parent / "fixtures" / "drafts.json").read_text()
    )[branch]
    save(source, candidate.xy, target, original)
    test = Paper(target)
    candidate.check_correspondence(test)
    fixed = digest(test.block)
    require(
        np.array_equal(candidate.xy, test.xy)
        and test.block["header"]["id"] == original
        and fixed == digest(before.block),
        "calibration output changed on storage",
    )
    proof = dict(
        branch=branch,
        id=original,
        seedSHA256=hashfile(seed),
        finalSHA256=hashfile(target),
        candidateSHA256=hashfile(source),
        candidateId=candidate.block["header"]["id"],
        registeredDraftMatchesReference=fixed == recorded["immutable"],
        archivedSeedIdentical=hashfile(seed) == recorded["draftSHA256"],
        areaMm2=float(area.sum()),
        maxFeed=mismatch,
        immutable=fixed,
        planar=rims,
        digitalPass=None,
        productionReady=False,
    )
    write(target.with_suffix(".provenance.json"), proof)
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=Path)
    parser.add_argument("trial", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--branch", choices=("primary", "alternative"), required=True)
    args = parser.parse_args()
    row = finalize(args.seed, args.trial, args.out, args.branch)
    print("Proposed", row["id"], row["finalSHA256"], "not approved")

"""Offline registration and localized grading of the Atlas standing block.

The initial body attachments may change only during registration. Subsequent
elastic trials and inverse steps share that registration. Nothing here runs
on a customer's body or uses an artwork as an input.
"""

import json
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory

from accept import write
from calibration import Paper
from finish import finalize, hashfile
from lineage import digest, route_key, routed_draft
from routing.design import wrap
from routing.ease import balance_junctions, ease_seams
from routing.heel import ease_heels
from routing.polish import balance_webs, optimize
from routing.seat import finish_foot, seat
from routing.traction import relieve_feet
from verify import build_native, require


def record(original, registered, source, target):
    parent, draft = (digest(Paper(f).block) for f in (original, registered))
    movable = {"triangleAndWeights", "offsetXYZ"}
    require(
        {k for k in parent if parent[k] != draft[k]} == movable,
        "unexpected changes during anatomical registration",
    )
    catalog = json.loads((Path(__file__).parent / "fixtures" / "drafts.json").read_text())
    branches = [k for k in ("primary", "alternative") if parent == catalog[k]["immutable"]]
    require(len(branches) == 1, "unexpected parent registration")
    branch = branches[0]
    proof = finalize(registered, source, target, branch, registration=routed_draft(catalog, branch))
    require(proof["immutable"] == draft, "registration changed after the elastic trials")
    proof.update(
        parentSHA256=hashfile(original),
        archivedParentIdentical=hashfile(original) == catalog[route_key(branch)]["parentSHA256"],
        parentRegistration={k: parent[k] for k in sorted(movable)},
        stage="side-placement",
        referenceAndPairsRetained=True,
    )
    write(target.with_suffix(".provenance.json"), proof)


def main():
    parser = ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser(
        "register", help="move the initial cloth over the same body, preserving all chart addresses"
    )
    init.add_argument("parent", type=Path)
    init.add_argument("model", type=Path)
    init.add_argument("out", type=Path)
    init.add_argument("--verbose", action="store_true")
    step = sub.add_parser("grade", help="update the sheet from four solved states")
    step.add_argument("block", type=Path)
    step.add_argument("pair", type=Path)
    step.add_argument("out", type=Path)
    step.add_argument("--contact", action="store_true")
    refine = sub.add_parser("webs", help="fit the parent net to stresses at the finger webs")
    refine.add_argument("block", type=Path)
    refine.add_argument("level", type=Path, help="First junction refinement and trial pair")
    refine.add_argument("out", type=Path)
    heels = sub.add_parser("heels", help="distribute curvature at the two heel darts")
    for name in ("block", "pair", "webs", "out"):
        heels.add_argument(name, type=Path)
    ease = sub.add_parser("ease", help="balance feed over complete seams and individual intervals")
    for name in ("block", "pair", "junctions", "uniform", "out"):
        ease.add_argument(name, type=Path)
    junctions = sub.add_parser("junctions", help="relieve high tension across both nested meshes")
    for name in ("block", "first", "second", "out"):
        junctions.add_argument(name, type=Path)
    traction = sub.add_parser(
        "traction", help="reduce ankle and forefoot concentration on both standing trials"
    )
    for name in ("block", "pair", "out"):
        traction.add_argument(name, type=Path)
    turn = sub.add_parser("seat", help="refit unsupported turns on both lips of the seam")
    for name in ("block", "pair", "out"):
        turn.add_argument(name, type=Path)
    feed = sub.add_parser("feed", help="balance the two lips after the foot has seated")
    for name in ("block", "pair", "out"):
        feed.add_argument(name, type=Path)
    final = sub.add_parser("record", help="lock the new registration and verify provenance")
    for name in ("parent", "registered", "candidate", "output"):
        final.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.command == "register":
        with TemporaryDirectory() as directory:
            wrap(
                args.parent,
                args.model,
                args.out,
                build_native(directory, motion=False),
                args.verbose,
            )
    elif args.command == "grade":
        optimize(args.block, args.pair, args.out, contact=args.contact)
    elif args.command == "webs":
        balance_webs(args.block, args.level, args.out)
    elif args.command == "heels":
        ease_heels(args.block, args.pair, args.webs, args.out)
    elif args.command == "ease":
        ease_seams(args.block, args.pair, (args.junctions, args.uniform), args.out)
    elif args.command == "junctions":
        balance_junctions(args.block, args.first, args.second, args.out)
    elif args.command == "traction":
        relieve_feet(args.block, args.pair, args.out)
    elif args.command == "seat":
        seat(args.block, args.pair, args.out)
    elif args.command == "feed":
        finish_foot(args.block, args.pair, args.out)
    elif args.command == "record":
        record(args.parent, args.registered, args.candidate, args.output)


if __name__ == "__main__":
    main()

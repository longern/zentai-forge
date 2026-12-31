"""Verify remeshing and grade provenance against the pre-registration paper.

Read the locked graph from the curve/length solver. Infer new material
midpoints using only the exported chart connectivity and the original
triangle edges. Do not consume the remesher's parent map or 3D distances.
"""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from accept import write
from block import decode
from verify import require


def digest(block):
    """Only balanced xy and the revision name can change after registration."""
    short = {k: v for k, v in block["header"].items() if k != "id"}
    fixed = {
        "header": sha256(
            json.dumps(short, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
    }
    for key in (
        "referencePx",
        "local",
        "triangleAndWeights",
        "offsetXYZ",
        "index",
        "paperToSewn",
        "panelPerFace",
    ):
        a = block[key]
        fixed[key] = sha256(a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes()).hexdigest()
    fixed["stations"] = sha256(
        b"".join(a.astype("<u2").tobytes() for _, a in block["seams"])
    ).hexdigest()
    return fixed


def edges(t):
    sides = np.stack((t, np.roll(t, -1, axis=1)), axis=-1).reshape(-1, 2)
    return [tuple(v) for v in np.sort(sides, axis=-1)]


def inspect(original, block):
    x = original["paper"]
    n = len(x)
    weld = original["weld"]
    nw = int(weld.max() + 1)
    child = block["referencePx"].reshape(-1, 2)
    cw = block["paperToSewn"]
    old = original["faces"]
    new = block["index"].astype(int).reshape(-1, 3)
    require(np.array_equal(weld[old], original["tri"]), "inconsistent locked mesh")
    require(
        np.array_equal(cw[:n], weld) and np.array_equal(child[:n], x.astype("<f4")),
        "original material addresses changed",
    )
    require(len(cw) == len(child) and (cw[n:] >= nw).all(), "midpoint welded to an original vertex")
    require(
        new.min() >= 0 and np.array_equal(np.unique(new), np.arange(len(cw))),
        "unused or missing material vertex",
    )
    candidates = defaultdict(set)
    for a, b in edges(new):
        if a < n <= b:
            candidates[b].add(a)
    originals = set(edges(old))
    parents = {}
    mid = {}
    twin = {}
    for node in range(n, len(cw)):
        # Each midpoint is adjacent to both original edge ends. Require
        # exactly one edge with this midpoint after storage quantization.
        opts = [
            (a, b)
            for a in candidates[node]
            for b in candidates[node]
            if a < b
            and (a, b) in originals
            and np.array_equal(child[node], (0.5 * (x[a] + x[b])).astype("<f4"))
        ]
        require(len(opts) == 1 and opts[0] not in mid, "ambiguous or missing original edge")
        a, b = parents[node] = opts[0]
        mid[a, b] = node
        pair = tuple(sorted((weld[a], weld[b])))
        require(twin.setdefault(pair, cw[node]) == cw[node], "inconsistent midpoint on opposite lip")
    require(
        len(set(twin.values())) == len(twin)
        and sorted(twin.values()) == list(range(nw, block["header"]["sewnNodes"])),
        "welded midpoint IDs changed",
    )
    # Integer barycentric coordinates have denominator two. Check that
    # every child lies in its unique original element with positive area
    # and that the oriented exterior edges match the parent's split edges.
    lookup = {tuple(sorted(t)): i for i, t in enumerate(old.tolist())}
    require(len(lookup) == len(old), "repeated parent")
    pieces = defaultdict(list)
    for i, tri in enumerate(new.tolist()):
        key = tuple(sorted({j for a in tri for j in parents.get(a, (a,))}))
        require(key in lookup, "child crosses original material edge")
        j = lookup[key]
        require(block["panelPerFace"][i] == original["panel"][j], "panel assignment changed")
        pieces[j].append(i)
    require(len(pieces) == len(old), "uncovered original triangle")
    # Use twice the barycentric coordinates for all pieces at once.
    book = np.zeros((len(new), 3, 2), dtype=np.int64)
    for j, ids in pieces.items():
        tri = old[j].tolist()
        sides = list(zip(tri, tri[1:] + tri[:1]))
        required = 1 + sum(tuple(sorted(edge)) in mid for edge in sides)
        require(len(ids) == required, "incorrect subdivision count")
        if required == 1:
            require(
                new[ids[0]].tolist() in [tri[s:] + tri[:s] for s in (0, 1, 2)],
                "original face orientation",
            )
            continue
        bary = {v: k for k, v in enumerate(tri)}
        for i in ids:
            for pos, a in enumerate(new[i]):
                for u in parents.get(a, (a, a)):
                    if bary[u]:
                        book[i, pos, bary[u] - 1] += 1
        # Compare oriented chains as multisets. Each interior edge must
        # occur once in each direction.
        exterior = []
        for u, v in sides:
            c = mid.get(tuple(sorted((u, v))))
            exterior.extend([(u, c), (c, v)] if c is not None else [(u, v)])
        edgeset = [(u, v) for row in new[ids] for u, v in zip(row, np.roll(row, -1))]
        require(len(set(edgeset)) == len(edgeset), "repeated oriented child edge")
        rim = [e for e in edgeset if e[::-1] not in edgeset]
        require(sorted(exterior) == sorted(rim), "children have the wrong rim")
        u, v = (book[ids, 1:] - book[ids, :1]).transpose(1, 0, 2)
        signed = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        require((signed > 0).all() and signed.sum() == 4, "triangle partition")

    require(list(original["titles"]) == [k for k, _ in block["seams"]], "seam identifiers changed")
    inserted = 0
    for i, (name, row) in enumerate(block["seams"]):
        path = original["pairs"][original["ids"] == i]
        expected = [path[0]]
        for start, end in zip(path, path[1:]):
            q = [mid.get(tuple(sorted(pair))) for pair in zip(start, end)]
            require((q[0] is None) == (q[1] is None), "unpaired seam subdivision")
            if q[0] is not None:
                expected.append(q)
                inserted += 1
            expected.append(end)
        require(np.array_equal(row.reshape(-1, 2), expected), "needle pairing changed " + name)
    nold = len(original["pairs"])
    require(len(mid) == len(twin) + inserted, "wrong split count on seams")
    return dict(
        panelCount=len(np.unique(original["panel"])),
        seams=len(block["seams"]),
        lockedStations=nold,
        insertedPairs=inserted,
        stations=nold + inserted,
        originalFaces=len(old),
        finalFaces=len(new),
        facePartitions=sum(len(part) > 1 for part in pieces.values()),
        addedPaperVertices=len(mid),
        addedSurfaceVertices=len(twin),
        sourceAddressesUnchanged=True,
    )


def route_key(branch):
    return {"primary": "routed", "alternative": "routedAlternative"}[branch]


def routed_draft(branches, branch="primary"):
    """Authorize exactly the two updated attachment arrays, pinning both.

    All paper data, station IDs, panel IDs and connectivity must still match
    the original pre-fit registration. The alternate heel uses its own draft.
    """
    new = branches[route_key(branch)]
    require(set(new["binding"]) == {"offsetXYZ", "triangleAndWeights"}, "unexpected draft edit")
    return dict(
        draftSHA256=new["draftSHA256"],
        immutable={**branches[branch]["immutable"], **new["binding"]},
    )


def verify_branch(source, candidate, signature):
    block = decode(candidate)
    expected = signature["immutable"]
    current = digest(block)
    require(
        current == expected,
        "changed immutable draft fields: "
        + ", ".join(k for k in expected if expected[k] != current.get(k)),
    )
    with np.load(Path(source) / "locked.npz", allow_pickle=False) as original:
        topology = inspect(original, block)
    return dict(
        **topology,
        immutable=current,
        draftSHA256=signature["draftSHA256"],
        candidateSHA256=sha256(Path(candidate).read_bytes()).hexdigest(),
        template=block["header"]["id"],
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("main", type=Path)
    parser.add_argument("alternative", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--drafts", type=Path, default=Path(__file__).with_name("fixtures") / "drafts.json"
    )
    parser.add_argument("--first", type=Path, default=Path("primary-source"))
    parser.add_argument("--second", type=Path, default=Path("alternate-source"))
    cmd = parser.parse_args()
    branches = json.loads(cmd.drafts.read_text())
    a = verify_branch(cmd.first, cmd.main, routed_draft(branches))
    b = verify_branch(cmd.second, cmd.alternative, routed_draft(branches, "alternative"))
    write(cmd.out, dict(primary=a, alternative=b))
    print("Pre-registration material stations retained", a["lockedStations"], b["lockedStations"])

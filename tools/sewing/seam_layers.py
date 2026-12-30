"""Track each sewn edge through material fold cuts, including roll alternatives.

Intervals are in arclength on the *same* standing triangle edges. Front
indicates the chosen disc, not evidence of a visible stitch in the photo.
The algorithm does not use any internal print annotation or pixel.
"""

from argparse import ArgumentParser
from pathlib import Path
import csv
import json
import numpy as np

from accept import write
from layout import audit_layout
from verify import near, norm, require


def split(trial, d):
    """Recover a two-sided, oriented chain for every unsplit needle interval.

    Infer ancestry independently of the GLB line-strip writer. An edge of a
    child lies on an original side iff the same component of both barycentric
    coordinates is zero. Do not use coordinates rounded to image pixels.
    """
    p = trial["paper"]
    w = np.asarray(p["paperToSewn"])
    paper = np.asarray(p["index"]).reshape(-1, 3)
    old = w[paper]
    xyz = np.asarray(trial["closed"]["xyz"]).reshape(-1, 3)
    targets = {}
    for route in p["seams"]:
        ids = np.asarray(route["pairedPaperIds"]).reshape(-1, 2)
        require(np.array_equal(w[ids[:, 0]], w[ids[:, 1]]), "unpaired needle stations")
        for k, pair in enumerate(zip(ids, ids[1:])):
            for lip, (a, b) in enumerate(zip(*pair)):
                key = (min(a, b), max(a, b))
                require(key not in targets, "edge sewn twice")
                targets[key] = (route["key"], k, lip, a, b)
    frags = {}
    m = d["M"]
    nodes = d["T"]
    mapping = d["parents"]
    require(
        np.array_equal(old, np.asarray(trial["closed"]["index"]).reshape(-1, 3)),
        "different welded topology",
    )
    for corner in range(3):
        at = (corner + 1) % 3
        mask = (abs(m[:, corner, :]) < 1.0e-11) & (abs(m[:, at, :]) < 1.0e-11)
        faces, excluded = np.nonzero(mask)
        for face, skip in zip(faces, excluded):
            parent = mapping[face]
            u = (skip + 1) % 3
            v = (skip + 2) % 3
            a, b = paper[parent, u], paper[parent, v]
            route = targets.get((min(a, b), max(a, b)))
            if route is None:
                continue
            name, index, lip, left, right = route
            end = v if b == right else u
            q, r = corner, at
            if m[face, q, end] > m[face, r, end]:
                q, r = r, q
            i, j = nodes[face, q], nodes[face, r]
            low, high = m[face, [q, r], end]
            require(-1.0e-9 <= low < high <= 1.0 + 1.0e-9, "invalid child parameter")
            ev = old[parent]
            a3, b3 = xyz[w[left]], xyz[w[right]]
            near(
                m[face, [q, r]] @ xyz[ev],
                a3 + np.array([low, high])[:, None] * (b3 - a3),
                "wrong split point",
                1.0e-7,
            )
            f = frags.setdefault((name, index), [[], []])
            f[lip].append(
                (
                    float(low),
                    float(high),
                    int(d["s"][face]),
                    int(i),
                    int(j),
                    [int(face), int(q), int(r)],
                )
            )
    require(len(frags) * 2 == len(targets), "incomplete seam boundary")
    count = 0
    chains = {}
    for key, rows in frags.items():
        left, right = map(sorted, rows)
        require(len(left) == len(right) and len(left) > 0, "missing side of split seam")
        t = 0.0
        chain = []
        for a, b in zip(left, right):
            near(a[:2], b[:2], "different lip parameters", 1.0e-9)
            near(a[0], t, "hole in the needle chain", 1.0e-9)
            require(a[2:5] == b[2:5] and a[2] in (-1, 1), "nonconforming side at fold")
            require(
                a[5][0] != b[5][0] and (a[5][2] - a[5][1] - b[5][2] + b[5][1]) % 3 != 0,
                "equal orientation of incident faces",
            )
            t = a[1]
            chain.append((*a, b[5]))
        near(t, 1.0, "incomplete edge coverage", 1.0e-9)
        count += len(chain) - 1
        chains[key] = chain
    return chains, count


def classify(trial, states):
    require(0 in states, "missing default lay")
    rows = {}
    splits = {}
    for angle, d in states.items():
        rows[angle], splits[angle] = split(trial, d)
    p = trial["paper"]
    w = np.asarray(p["paperToSewn"])
    labels = p["panels"]
    owners = np.asarray(p["panelPerFace"])[states[0]["parents"]]
    xyz = np.asarray(trial["closed"]["xyz"]).reshape(-1, 3)
    counts = np.zeros(3)
    routes = []

    def part(c, t):
        choices = [s for s in c if s[0] <= t <= s[1]]
        require(len(choices) == 1, "unclear side at midpoint")
        return choices[0]

    for route in p["seams"]:
        name = route["key"]
        pairs = np.asarray(route["pairedPaperIds"]).reshape(-1, 2)
        line = xyz[w[pairs[:, 0]]]
        lengths = norm(np.diff(line, axis=0))
        require(np.all(lengths > 1.0e-9), "zero-length standing edge")
        totals = np.zeros(3)
        front = 0.0
        runs = []
        pos = 0.0
        n = 0
        lips = None
        for k, length in enumerate(lengths):
            pieces = {a: v[name, k] for a, v in rows.items()}
            n += len(pieces[0])
            stops = np.unique(
                np.clip([0.0, 1.0] + [r[1] for c in pieces.values() for r in c], 0.0, 1.0)
            )
            for u, v in zip(stops, stops[1:]):
                if v - u < 1.0e-10:
                    continue
                mid = (u + v) * 0.5
                seg = part(pieces[0], mid)
                lo, hi, s, i, j, first, second = seg
                panels = [labels[owners[first[0]]], labels[owners[second[0]]]]
                if lips is None:
                    lips = panels
                require(lips == panels, "mixed panels on a named seam")
                signs = [part(c, mid)[2] for c in pieces.values()]
                group = (0 if s == 1 else 1) if all(h == s for h in signs) else 2
                dur = float((v - u) * length)
                totals[group] += dur
                if s == 1:
                    front += dur
                a, b = (u - lo) / (hi - lo), (v - lo) / (hi - lo)
                x = states[0]["x"][[i, j]]
                for raw, t in zip((u, v), (a, b)):
                    for f, l, r in (first, second):
                        bary = np.zeros(3)
                        bary[l] = 1.0 - t
                        bary[r] = t
                        near(
                            bary @ states[0]["x"][states[0]["T"][f]],
                            x[0] + t * (x[1] - x[0]),
                            "different flat seam point",
                            1.0e-7,
                        )
                        tri = states[0]["parents"][f]
                        face = w[np.asarray(p["index"][3 * tri : 3 * tri + 3])]
                        near(
                            bary @ states[0]["M"][f] @ xyz[face],
                            line[k] + raw * (line[k + 1] - line[k]),
                            "different standing seam point",
                            1.0e-7,
                        )
                runs.append(
                    dict(
                        edge=k,
                        fromMm=float(pos + u * length),
                        toMm=float(pos + v * length),
                        lipFaces=[first, second],
                        local=[float(a), float(b)],
                        sides=signs,
                        group=group,
                    )
                )
            pos += length
        near(totals.sum(), pos, "incorrect total layer length", 1.0e-6)
        counts += totals
        routes.append(
            dict(
                key=name,
                name=route["name"],
                lips=lips,
                intervals=len(lengths),
                pieces=n,
                lengthMm=float(pos),
                frontMm=front,
                groupsMm=totals.tolist(),
                parts=runs,
            )
        )
    return dict(
        rollsDeg=list(states),
        foldSplits=splits,
        seams=routes,
        count=len(routes),
        intervals=sum(q["intervals"] for q in routes),
        groupsMm=counts.tolist(),
        groupNames=["front", "rear", "dependsOnRoll"],
        totalMm=float(counts.sum()),
        frontMm=sum(q["frontMm"] for q in routes),
        measuredOnStandingSeams=True,
        physicalVisibilityVerified=False,
        productionReady=False,
    )


def load_states(prefix, d, required=False):
    states = {0: d}
    for angle, label in ((-15, "turn-minus"), (15, "turn-plus")):
        path = Path(str(prefix) + "." + label + ".layer.npz")
        if required or path.exists():
            with np.load(path, allow_pickle=False) as layer:
                states[angle] = dict(layer)
    require(len(states) in (1, 3), "paired wrist trials required")
    return states


def report(prefix):
    trial = json.loads(Path(str(prefix) + ".trial.json").read_text())
    with np.load(str(prefix) + ".layer.npz", allow_pickle=False) as f:
        states = load_states(prefix, dict(f), True)
    for d in states.values():
        audit_layout(trial, d)
    result = classify(trial, states)
    write(Path(str(prefix) + ".seam-layers.json"), result)
    with Path(str(prefix) + ".seam-layers.csv").open("w", encoding="utf-8-sig", newline="") as output:
        csvout = csv.writer(output)
        csvout.writerow(
            [
                "seam",
                "name",
                "lipA",
                "lipB",
                "interval",
                "fromMm",
                "toMm",
                "base",
                "minus15",
                "plus15",
                "classification",
            ]
        )
        for r in result["seams"]:
            for part in r["parts"]:
                csvout.writerow(
                    [
                        r["key"],
                        r["name"],
                        *r["lips"],
                        part["edge"],
                        part["fromMm"],
                        part["toMm"],
                        *part["sides"],
                        result["groupNames"][part["group"]],
                    ]
                )
    print(prefix, result["count"], result["intervals"], result["foldSplits"], result["groupsMm"])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("cases", type=Path, nargs="+")
    for case in cli.parse_args().cases:
        report(case)

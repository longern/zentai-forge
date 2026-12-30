"""Create a self-contained, bidirectional viewer from an audited trial.

The three views use the very same split triangles. No textures or photos are
needed at runtime. Artwork marks are reserved for quantitative evaluation.
"""

import argparse
import base64
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from block import decode
from layout import summarize
from reverse import invert
from silhouette import check, run
from visibility import by_material, double_area
from seam_layers import classify, load_states
from layout import audit_layout
from verify import audit, build_native, require

here = Path(__file__).resolve().parent
assets = here / "inspector"
repo = here.parents[1]


def pack(values, dtype):
    return base64.b64encode(np.asarray(values, dtype).tobytes()).decode()


def borders(t):
    """All boundary circuits including slits. No simplification or welding."""
    edges = set()
    for triangle in t.tolist():
        for i, j in zip(triangle, triangle[1:] + triangle[:1]):
            if (j, i) in edges:
                edges.remove((j, i))
            else:
                require((i, j) not in edges, "duplicated directed edge")
                edges.add((i, j))
    graph = defaultdict(list)
    for i, j in sorted(edges):
        graph[i].append(j)
    loops = []
    while graph:
        start = u = next(iter(graph))
        loop = [u]
        while True:
            j = graph[u].pop()
            if not graph[u]:
                del graph[u]
            if j == start:
                break
            loop.append(j)
            u = j
        loops.append(loop)
    return loops


def prepare(trial, d, table=None):
    if table is not None:
        from table import chart

        d = chart(d, table)
    layer = summarize(trial, d, [], table)
    outline = json.loads((here / "outline.json").read_text())
    projected, quality = run(d, layer["originalAxes"], layer["referenceAxes"], outline)
    posed = check(layer, projected, d)
    reverse = invert(trial, d, projected, posed)
    p = trial["paper"]
    x = np.asarray(trial["closed"]["xyz"]).reshape(-1, 3)
    w = np.asarray(p["paperToSewn"])
    t = np.asarray(p["index"]).reshape(-1, 3)
    ids = w[t]
    owners = np.asarray(p["panelPerFace"])
    labels = p["panels"]
    tri = d["T"]
    q = d["parents"]
    o = owners[q]
    side = d["s"]
    material = by_material(p, d)
    areas = double_area(d["U"])

    def traced(mask):
        return [borders(material[mask & (o == k)]) for k in range(len(labels))]

    # A split vertex shared across a sewing line always has exactly one
    # welded XYZ but may have different paper addresses on either side.
    corner = d["M"] @ x[ids[q]]
    sewn = np.empty((len(projected), 3))
    sewn[tri] = corner
    require(np.max(abs(sewn[tri] - corner)) < 1e-7, "inconsistent sewn position")
    if table is not None:
        x = sewn = table
        ids = tri
    normals = np.zeros_like(x)
    v = x[ids]
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    for a in ids.T:
        np.add.at(normals, a, n)
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    # Use the original welded surface for rendering, independent split IDs
    # for picking. Edge bit j always means the edge opposite corner j.
    lines = {}
    require(len(p["seams"]) < 128, "too many seam identifiers for inspector")
    if table is None:
        runs = [w[s["pairedPaperIds"][::2]] for s in p["seams"]]
    else:
        from table_asset import split_paths

        runs = [s["vertices"] for s in split_paths(trial, d)[0]]
    for ident, a in enumerate(runs, 1):
        for e in zip(a, a[1:]):
            key = tuple(sorted(e))
            require(key not in lines, "duplicate seam")
            lines[key] = ident
    refs = np.array(
        [[lines.get(tuple(sorted((row[j - 2], row[j - 1]))), 0) for j in range(3)] for row in ids]
    )
    require(np.count_nonzero(refs) == 2 * len(lines), "missing seam")
    edge = refs @ np.array([1, 128, 128**2])
    points = []
    for obs, pred, test in zip(layer["landmarks"], posed["landmarks"], reverse["landmarks"]):
        if obs["primary"]:
            ray = obs["ray"]
            points.append(
                dict(
                    name=obs["name"],
                    paper=obs["paper"],
                    observed=obs["photo"],
                    guessed=pred["expected"],
                    error=pred["error"],
                    visible=ray["visible"],
                    face=ray["face"],
                    weights=ray["bary"],
                    stable=test["sameAtAll5"],
                    same=test["matchesPanel"],
                )
            )
    r = trial["report"]
    require(
        len(labels) <= 16 and {k[0] for k in labels} <= set("ABCDEM"), "unsupported panel palette"
    )
    return dict(
        labels=labels,
        template=r["template"],
        mode=r["mode"],
        fabric=r["fabric"],
        bounds=[x.min(0).tolist(), x.max(0).tolist()],
        backing=r["backingKPaPerMm"],
        scale=r["mmPerPixel"],
        passed=r["digitalPass"],
        marks=points,
        outline=outline["paths"],
        median=posed["allPrimaryPx"]["median"],
        matches=reverse["samePanel"],
        visible=posed["visible"],
        shape=quality["outlineToModelPx"]["median"],
        paper=[borders(t[owners == k]) for k in range(len(labels))],
        forward=traced(side > 0),
        reverse=traced(side < 0),
        forwardArea=[
            float(areas[(side > 0) & (o == k)].sum() / areas[o == k].sum())
            for k in range(len(labels))
        ],
        front=[borders(tri[(side > 0) & (o == k)]) for k in range(len(labels))],
        back=[borders(tri[(side < 0) & (o == k)]) for k in range(len(labels))],
        raw=pack(p["referencePx"], "<f4"),
        net=pack(p["xy"], "<f8"),
        surface=pack(sewn, "<f8"),
        scene=pack(np.c_[x, np.ones(len(x)), normals, np.zeros(len(x))], "<f4"),
        render=pack(np.c_[ids, (owners if table is None else o) + 256 * edge], "<u4"),
        tags=pack(o, "u1"),
        uv=pack(t, "<u4"),
        parent=pack(q, "<u4"),
        coords=pack(projected, "<f8"),
        tri=pack(tri, "<u4"),
        weights=pack(d["M"][:, :, 1:], "<f8"),
        side=pack(side, "i1"),
    )


def table_state(prefix, trial, d):
    from table import fingerprint
    from table_asset import verify

    def file(suffix):
        return Path(prefix + "." + suffix)

    record = json.loads(file("table.json").read_text())
    require(
        record["passedConstrainedExperiment"]
        and record["fixedFold"]
        and not record["productionReady"]
        and not record["usedArtworkInRelaxation"],
        "table experiment unverified",
    )
    for k in ("layer.npz", "trial.json", "glb"):
        require(record["inputs"][k] == fingerprint(file(k)), "table state uses a different " + k)
    require(
        record["coordinatesSHA256"] == fingerprint(file("table.npz"))
        and record["assetSHA256"] == fingerprint(file("table.glb")),
        "stale table file",
    )
    with np.load(file("table.npz"), allow_pickle=False) as saved:
        xyz = saved["xyz"]
    verify(trial, d, xyz, file("table.glb"), file("glb"))
    chart = prepare(trial, d, xyz)
    require(
        abs(chart["median"] - record["photo"]["alignedContour"]["median"]) < 1.0e-6,
        "different table projection",
    )
    return {
        k: chart[k]
        for k in (
            "bounds",
            "marks",
            "median",
            "matches",
            "visible",
            "shape",
            "surface",
            "scene",
            "render",
            "coords",
        )
    }


def export(prefix, block, output, with_table=False):
    case = json.loads(Path(prefix + ".trial.json").read_text())
    with TemporaryDirectory() as tmp:
        stats = audit(case, build_native(tmp), prefix + ".glb", decode(block))
    with np.load(prefix + ".layer.npz", allow_pickle=False) as d:
        data = prepare(case, d)
        states = load_states(prefix, dict(d))
        if with_table:
            data["table"] = table_state(prefix, case, dict(d))
    for angle, d in states.items():
        if angle:
            audit_layout(case, d)
    data["routes"] = classify(case, states)
    doc = (assets / "template.html").read_text()
    for key, fn in [("CSS", "style.css"), ("JS", "viewer.js"), ("WGSL", "view.wgsl")]:
        doc = doc.replace("<!--" + key + "-->", (assets / fn).read_text())
    # Keep redistribution notices with the embedded model.
    notice = "\n".join(
        (repo / s).read_text()
        for s in ("LICENSE", "public/licenses/NOTICE.txt", "public/licenses/GNM.txt")
    )
    doc = doc.replace("<!--LICENSE-->", notice.replace("</", "<\\/"))
    content = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False).replace(
        "<", "\\u003c"
    )
    doc = doc.replace("<!--DATA-->", content)
    output.write_text(doc)
    print(
        output,
        "triangles",
        len(case["closed"]["index"]) // 3,
        "matching panels",
        data["matches"],
        "single condition",
        stats["digitalPass"],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prefix")
    cli.add_argument("--block", type=Path, default=repo / "public/cuts/ZF-Atlas-6.zfsew")
    cli.add_argument("--out", type=Path)
    cli.add_argument(
        "--include-table", action="store_true", help="include a verified gravity experiment"
    )
    args = cli.parse_args()
    export(
        args.prefix, args.block, args.out or Path(args.prefix + ".inspect.html"), args.include_table
    )

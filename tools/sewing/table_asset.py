"""Build a geometry-only GLB for the table experiment using the same eleven
material swatches as its audited standing companion. Extra vertices split
edges at the prescribed fold. No texture or photograph is embedded.
"""

import json
from pathlib import Path
import struct

import numpy as np

from verify import norm, normal, require, near


def sections(path):
    raw = Path(path).read_bytes()
    magic, version, total, size, ident = struct.unpack_from("<4sIIII", raw)
    require((magic, version, total, ident) == (b"glTF", 2, len(raw), 0x4E4F534A), "invalid GLB")
    n, idb = struct.unpack_from("<II", raw, 20 + size)
    data = raw[28 + size :]
    require(len(data) == n and idb == 0x004E4942, "missing binary chunk")
    return json.loads(raw[20 : 20 + size]), data


def split_paths(trial, d):
    paper = trial["paper"]
    old = np.asarray(trial["closed"]["index"]).reshape(-1, 3)
    new = d["T"]
    parent = old[d["parents"]]
    base = np.asarray(paper["paperToSewn"])
    inserted = {}
    last = int(old.max())
    for i in range(3):
        branch = np.flatnonzero(new[:, i] > last)
        for f in branch:
            weight = d["M"][f, i]
            keep = np.flatnonzero(weight > 1.0e-11)
            require(len(keep) == 2, "expected a vertex splitting one original edge")
            a, b = map(int, parent[f, keep])
            key = tuple(sorted((a, b)))
            node = int(new[f, i])
            require(inserted.setdefault(key, node) == node, "nonconforming fold split")
    edges = {
        tuple(sorted(pair))
        for pair in np.stack((new, np.roll(new, 1, axis=1)), axis=-1).reshape(-1, 2)
    }
    paths = []
    count = 0
    for route in paper["seams"]:
        pairs = base[np.asarray(route["pairedPaperIds"]).reshape(-1, 2)]
        require(np.array_equal(pairs[:, 0], pairs[:, 1]), "unwelded edge")
        line = pairs[:, 0].tolist()
        points = [line[0]]
        for a, b in zip(line, line[1:]):
            k = tuple(sorted((a, b)))
            if k in inserted:
                points.append(inserted[k])
                count += 1
            points.append(b)
        require(
            all(tuple(sorted(pair)) in edges for pair in zip(points, points[1:])),
            "missing seam segment",
        )
        paths.append(dict(key=route["key"], name=route["name"], vertices=points))
    return paths, count


def topology(trial, d, z):
    tri = d["T"]
    tags = np.asarray(trial["paper"]["panelPerFace"])[d["parents"]]
    count = len(trial["paper"]["panels"])
    require(len(z) < 65536 and len(np.unique(tags)) == count, "invalid material ranges")
    x = z[tri]
    faces = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    g = np.zeros_like(z)
    for i in tri.T:
        np.add.at(g, i, faces)
    require(norm(g).min() > 1.0e-9, "ill-defined table vertex normal")
    parts = [np.ascontiguousarray(tri[tags == i].ravel(), dtype="<u2") for i in range(count)]
    paths, extra = split_paths(trial, d)
    return (
        [np.asarray(z / 1000.0, dtype="<f4"), np.asarray(normal(g), dtype="<f4"), *parts],
        paths,
        extra,
    )


def description(release, arranged):
    require(not (release and arranged), "mixed trial settings")
    if release:
        return "ZF-RELEASE-1", "释放定位后的站姿"
    if arranged:
        return "ZF-ARRANGED-1", "外力控制方向的平铺"
    return "ZF-TABLE-1", "自由支撑平铺"


def encode(trial, d, z, standing, out, *, release=False, arranged=False):
    old, _ = sections(standing)
    chunks, paths, _ = topology(trial, d, z)
    names = trial["paper"]["panels"]
    require(
        len(old["materials"]) == len(names)
        and all(v["name"].startswith(k + " ") for k, v in zip(names, old["materials"])),
        "wrong swatches",
    )
    views = []
    access = []
    buf = bytearray()
    for i, a in enumerate(chunks):
        views.append(
            dict(buffer=0, byteOffset=len(buf), byteLength=a.nbytes, target=34962 if i < 2 else 34963)
        )
        buf.extend(a.tobytes())
        buf.extend(bytes((-len(buf)) % 4))
        access.append(
            dict(
                bufferView=i,
                componentType=5126 if i < 2 else 5123,
                count=len(a),
                type="VEC3" if i < 2 else "SCALAR",
            )
        )
    access[0].update(min=chunks[0].min(0).tolist(), max=chunks[0].max(0).tolist())
    primitives = [
        dict(attributes=dict(POSITION=0, NORMAL=1), material=i, indices=i + 2)
        for i in range(len(names))
    ]
    r = trial["report"]
    kind, title = description(release, arranged)
    doc = dict(
        asset=old["asset"],
        scene=0,
        scenes=[dict(nodes=[0])],
        nodes=[dict(mesh=0, name=title)],
        meshes=[dict(primitives=primitives)],
        materials=old["materials"],
        accessors=access,
        bufferViews=views,
        buffers=[dict(byteLength=len(buf))],
        extras=dict(
            format=kind,
            units="m",
            axis="height along +Y" if release else "height along +Z",
            template=r["template"],
            mode=r["mode"],
            sourceFabric=r["fabric"],
            seams=paths,
            fold=d["b"].tolist(),
            fixedFold=not release,
            productionReady=False,
        ),
    )
    data = json.dumps(doc, separators=(",", ":"), allow_nan=False, ensure_ascii=False).encode()
    data += b" " * ((-len(data)) % 4)
    header = struct.pack("<4sIIII", b"glTF", 2, 28 + len(data) + len(buf), len(data), 0x4E4F534A)
    Path(out).write_bytes(header + data + struct.pack("<II", len(buf), 0x004E4942) + buf)


def verify(trial, d, z, path, standing=None, *, release=False, arranged=False):
    doc, buf = sections(path)
    extras = doc["extras"]
    kind, title = description(release, arranged)
    require(
        extras["format"] == kind
        and doc["nodes"] == [dict(mesh=0, name=title)]
        and extras["productionReady"] is False
        and extras["mode"] == trial["report"]["mode"]
        and extras["fold"] == d["b"].tolist()
        and extras["sourceFabric"] == trial["report"]["fabric"]
        and extras["template"] == trial["report"]["template"]
        and extras["fixedFold"] is (not release)
        and extras["axis"] == ("height along +Y" if release else "height along +Z")
        and extras["units"] == "m",
        "wrong table asset",
    )
    if release:
        require(
            not extras["fold"]
            and np.array_equal(d["T"], np.asarray(trial["closed"]["index"]).reshape(-1, 3))
            and np.array_equal(d["parents"], np.arange(len(d["T"]))),
            "release retopologized shell",
        )
    if standing is not None:
        reference, _ = sections(standing)
        require(doc["materials"] == reference["materials"], "changed patch colors")
    chunks, paths, inserted = topology(trial, d, z)
    require(extras["seams"] == paths, "table seam path mismatch")
    require(
        doc["scene"] == 0
        and doc["scenes"] == [dict(nodes=[0])]
        and doc["buffers"] == [dict(byteLength=len(buf))]
        and len(doc["bufferViews"]) == len(chunks)
        and len(doc["meshes"]) == 1
        and len(doc["nodes"]) == 1
        and set(doc["nodes"][0]) == {"mesh", "name"}
        and doc["nodes"][0]["mesh"] == 0,
        "unexpected node transform",
    )
    primitives = doc["meshes"][0]["primitives"]
    require(
        len(primitives) == len(chunks) - 2 and len(doc["accessors"]) == len(chunks),
        "unexpected draw calls",
    )
    for i, p in enumerate(primitives):
        require(
            p == dict(attributes=dict(POSITION=0, NORMAL=1), material=i, indices=i + 2),
            "incorrect patch",
        )
    for i, q in enumerate(chunks):
        a = doc["accessors"][i]
        v = doc["bufferViews"][a["bufferView"]]
        start = v["byteOffset"]
        require(
            v["buffer"] == 0
            and v["byteLength"] == q.nbytes
            and a["count"] == len(q)
            and a["type"] == ("VEC3" if i < 2 else "SCALAR")
            and a["componentType"] == (5126 if i < 2 else 5123)
            and not a.get("normalized", False)
            and "sparse" not in a
            and a.get("byteOffset", 0) == 0
            and "byteStride" not in v
            and buf[start : start + q.nbytes] == q.tobytes(),
            "different table mesh",
        )
    where = doc["bufferViews"][doc["accessors"][0]["bufferView"]]
    packed = (
        np.frombuffer(buf, dtype="<f4", count=z.size, offset=where["byteOffset"])
        .reshape(z.shape)
        .astype(float)
        * 1000.0
    )
    err = float(norm(packed - z).max())
    require(err < 0.0002, "excessive GLB rounding")
    near(norm(chunks[1]), 1.0, "rounded table normals", 1.0e-6)
    return packed, dict(
        maxDeltaMm=err, seams=len(paths), extraFoldNodesOnSeams=inserted, panels=len(primitives)
    )

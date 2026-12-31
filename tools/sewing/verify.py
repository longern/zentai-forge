"""Independent numerical check of a ZF-SEWN JSON and optional review GLB.

Usage: python3 tools/sewing/verify.py trial.json [trial.glb [block.zfsew]]
Requires NumPy and a C++17 compiler. Does not import the browser code,
registration files, or a precompiled native module.
"""

import ctypes as C
import heapq
import json
import struct
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
from block import attached_position, binding_distance, decode, validate_export


def require(value, detail):
    if not value:
        raise ValueError(detail)


def near(measured, advertised, detail, tol=2e-5):
    if not np.allclose(measured, advertised, rtol=2e-7, atol=tol):
        raise ValueError(f"{detail}: error {np.max(np.abs(np.subtract(measured, advertised)))}")


def norm(v):
    return np.linalg.norm(v, axis=-1)


def dot(u, v):
    return (u * v).sum(-1)


def normal(v):
    return v / norm(v)[..., None]


def xyz(group, k):
    return np.array(group[k], float).reshape(-1, 3)


def index(group, k="index"):
    a = np.asarray(group[k])
    require(a.dtype.kind in "iu" and a.min() >= 0 and a.max() < 2**31, k + " integers")
    return a.astype(np.int32).reshape(-1, 3)


def area(v):
    return 0.5 * np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])


def weights(x, t):
    return np.bincount(t.ravel(), np.repeat(norm(area(x[t])) / 3, 3), minlength=len(x))


def percentile(values, mass, q=0.95):
    order = np.argsort(values)
    return float(values[order[np.searchsorted(mass[order].cumsum(), q * mass.sum())]])


def membrane_stress(gradient, stiffness):
    """Differentiate the tensile and shear energy with respect to F.

    Here the sheet is Y-down. Swapping the two bias fibres has no effect on
    energy. Work in double precision, without reading the GPU cell buffers.
    """
    kx, ky = stiffness
    bias = 0.08 * min(kx, ky)
    axes = np.array([[1, 0], [0, 1], [1, 1], [1, -1]], float)
    axes /= norm(axes)[:, None]
    fibres = axes @ gradient
    k = np.array([kx, ky, bias, bias])
    traction = fibres * (k * np.maximum(0, 1 - 1 / np.maximum(norm(fibres), 1e-6)))[..., None]
    stress = axes.T @ traction
    shear = 25 * ky / 290 * dot(*gradient.transpose(1, 0, 2))
    stress += shear[:, None, None] * gradient[:, ::-1]
    return stress


def membrane_force(d, gradient, x, tri, stiffness):
    """Differentiate stored energy with respect to the two edge vectors."""
    stress = membrane_stress(gradient, stiffness)
    forces = (
        np.linalg.solve(d.transpose(0, 2, 1), stress) * (abs(np.linalg.det(d)) / 2)[:, None, None]
    )
    nodal = np.zeros_like(x)
    np.add.at(nodal, tri[:, 0], -forces.sum(1))
    for j in (0, 1):
        np.add.at(nodal, tri[:, j + 1], forces[:, j])
    return nodal


def membrane_load(d, gradient, x, tri, normals, stiffness):
    nodal = membrane_force(d, gradient, x, tri, stiffness)
    share = weights(x, tri)
    return np.maximum(0, dot(nodal, normals)) / share, share


def edges(t):
    return Counter(zip(t.ravel().tolist(), np.roll(t, -1, axis=1).ravel().tolist()))


def manifold(t, n, closed):
    """Check connected vertex fans, not just Euler counts.

    A pinched point can join disjoint closed fans despite reversed edge pairs.
    For every vertex require a single directed cycle or a single open chain.
    """
    fans = [{} for _ in range(n)]
    require(t.min() >= 0 and t.max() < n, "mesh index")
    for a, b, c in t.tolist():
        for i, j, k in ((a, b, c), (b, c, a), (c, a, b)):
            require(j not in fans[i] and i != j, "repeated directed edge")
            fans[i][j] = k
    for link in fans:
        require(len(link) > 0 and len(set(link.values())) == len(link), "empty or branched fan")
        ends = link.keys() - link.values()
        require(len(ends) <= int(not closed), "split fan")
        at = next(iter(ends)) if ends else next(iter(link))
        start = at
        count = 0
        while at in link:
            count += 1
            at = link[at]
            if at == start:
                break
        require(count == len(link), "pinched vertex")
    unused = set(range(n))
    components = 0
    while unused:
        queue = [unused.pop()]
        components += 1
        while queue:
            d = fans[queue.pop()]
            for u in d.keys() | d.values():
                if u in unused:
                    unused.remove(u)
                    queue.append(u)
    return components


def check_peak(meta, x, tri, pressure, mass):
    """Independently traverse the deformed shell around its peak."""
    node = meta["node"]
    require(0 <= node < len(x), "invalid load hotspot")
    near(pressure[node], pressure.max(), "load hotspot", 0.001)
    near(mass[node], meta["areaMm2"], "hotspot mass", 0.001)
    near(x[node], meta["positionMm"], "hotspot position", 0.0002)
    graph = [set() for _ in x]
    for a, b, c in tri.tolist():
        graph[a].add(b)
        graph[b].add(c)
        graph[c].add(a)
    queue = [(0.0, node)]
    seen = {}
    while queue:
        d, i = heapq.heappop(queue)
        if d > 10:
            break
        if i in seen:
            continue
        seen[i] = d
        for j in graph[i]:
            if j not in seen:
                heapq.heappush(queue, (d + float(norm(x[i] - x[j])), j))
    require([p["radiusMm"] for p in meta["patches"]] == [5, 10], "hotspot radii")
    for p in meta["patches"]:
        ids = [i for i, d in seen.items() if d <= p["radiusMm"]]
        require(len(ids) == p["nodes"], "hotspot nodes")
        avg = float(np.average(pressure[ids], weights=mass[ids]))
        near(mass[ids].sum(), p["areaMm2"], "patch mass", 0.001)
        near(avg, p["meanKPa"], "patch load", 0.001)
    return avg


def planar_audit(rim, sheet, owners):
    # In 2D, intersect bounding boxes and then test both pairs of half planes.
    ids = np.array(list(rim))
    a, b = sheet[ids].transpose(1, 0, 2)
    lo = np.minimum(a, b)
    hi = np.maximum(a, b)
    idx = np.arange(len(ids))
    rings = owners[ids[:, 0]]
    within = across = 0
    orient = lambda x, y, z: (y[0] - x[0]) * (z[1] - x[1]) - (y[1] - x[1]) * (z[0] - x[0])
    for i in idx:
        possible = (
            (idx > i)
            & (hi[:, 0] >= lo[i, 0])
            & (lo[:, 0] <= hi[i, 0])
            & (hi[:, 1] >= lo[i, 1])
            & (lo[:, 1] <= hi[i, 1])
        )
        for j in idx[possible]:
            if not set(ids[i]).isdisjoint(ids[j]):
                continue
            if (
                orient(a[i], b[i], a[j]) * orient(a[i], b[i], b[j]) > 0
                or orient(a[j], b[j], a[i]) * orient(a[j], b[j], b[i]) > 0
            ):
                continue
            if rings[i] == rings[j]:
                within += 1
            else:
                across += 1
    if not within and not across:
        for piece in set(rings):
            x, y = a[np.nonzero(rings == piece)[0][0]]
            cut = (rings != piece) & ((a[:, 1] > y) != (b[:, 1] > y))
            p, q = a[cut], b[cut]
            xs = p[:, 0] + (y - p[:, 1]) * (q[:, 0] - p[:, 0]) / (q[:, 1] - p[:, 1])
            across += int((np.bincount(rings[cut][xs > x]) % 2).sum())
    return dict(self=within, between=across)


def winding(q, x, t):
    a, b, c = normal(x[t] - q).transpose(1, 0, 2)
    return np.arctan2(dot(a, np.cross(b, c)), 1 + dot(a, b) + dot(b, c) + dot(c, a)).sum() / (
        2 * np.pi
    )


def build_native(folder, *, motion=True):
    output = Path(folder) / "audit.so"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-shared",
            "-fPIC",
            str(Path(__file__).with_name("motion.cpp" if motion else "contact.cpp")),
            "-o",
            str(output),
        ],
        check=True,
    )
    lib = C.CDLL(str(output))
    i, p = C.c_int, C.c_void_p
    lib.tree.argtypes = [i, p, i, p]
    lib.tree.restype = p
    lib.release.argtypes = [p]
    lib.release.restype = None
    lib.crossings.argtypes = [p, p, i, p]
    lib.crossings.restype = i
    lib.query.argtypes = [p, i, p, p, p, p]
    lib.query.restype = None
    return lib


class Shell:
    def __init__(self, lib, x, t):
        require(len(t) > 0 and t.min() >= 0 and t.max() < len(x), "vertex index")
        require(
            np.isfinite(x).all() and norm(area(x[t])).min() > 1e-10, "degenerate or nonfinite surface"
        )
        self.x = x
        self.t = t
        self.lib = lib
        X = np.ascontiguousarray(x, np.float64)
        T = np.ascontiguousarray(t, np.int32)
        self.ptr = lib.tree(len(x), X.ctypes.data, len(t), T.ctypes.data)
        g = np.zeros_like(x)
        for v in t.T:
            np.add.at(g, v, area(x[t]))
        self.normal = normal(g)

    def __del__(self):
        if getattr(self, "ptr", None):
            self.lib.release(self.ptr)

    def hits(self, other=None):
        return self.lib.crossings(self.ptr, (other or self).ptr, 0, None)

    def nearest(self, x):
        v = np.ascontiguousarray(x, np.float64)
        ids = np.full(len(v), -1, np.int32)
        p = np.empty_like(v)
        b = np.empty_like(v)
        self.lib.query(self.ptr, len(v), v.ctypes.data, ids.ctypes.data, p.ctypes.data, b.ctypes.data)
        require(ids.min() >= 0 and ids.max() < len(self.t), "projection face")
        return ids, p, b

    def project(self, x):
        ids, p, b = self.nearest(x)
        n = normal((self.normal[self.t[ids]] * b[..., None]).sum(1))
        return p, n


def section_segments(x, t, paper, flat, level, *, through=None):
    # For the torso keep the longest component. For a limb use an
    # interior reference point and require the loop to contain it.
    q = x[t]
    a, b = np.nonzero((q[:, :, 1] < level) != (np.roll(q[:, :, 1], -1, axis=1) < level))
    c = (b + 1) % 3
    w = (level - q[a, b, 1]) / (q[a, c, 1] - q[a, b, 1])

    def endpoints(v, tri):
        ends = v[tri[a, b]] * (1 - w[:, None]) + v[tri[a, c]] * w[:, None]
        return ends.reshape(-1, 2, v.shape[1])

    segments = endpoints(x, t)
    in_space = norm(segments[:, 1] - segments[:, 0])
    planar = endpoints(paper, flat)
    require(np.array_equal(a[::2], a[1::2]), "horizontal intersection is not paired")
    graph = {}
    addresses = list(zip(np.minimum(t[a, b], t[a, c]), np.maximum(t[a, b], t[a, c])))
    for n, key in enumerate(addresses):
        graph.setdefault(key, []).append(n // 2)
    parent = np.arange(len(in_space))

    def find(i):
        while i != parent[i]:
            i = parent[i]
        return i

    for pair in graph.values():
        require(len(pair) == 2, "section open")
        i, j = pair
        parent[find(j)] = find(i)
    groups = [find(k) for k in range(len(parent))]
    if through is None:
        section = np.bincount(groups, in_space).argmax()
    else:
        u, v = segments[:, :, [0, 2]].transpose(1, 0, 2) - np.asarray(through)
        hits = (u[:, 1] < 0) != (v[:, 1] < 0)
        side = (v[hits, 0] * u[hits, 1] - u[hits, 0] * v[hits, 1]) / (u[hits, 1] - v[hits, 1])
        crossings = np.bincount(np.asarray(groups)[hits][side > 0])
        inside = np.flatnonzero(crossings % 2)
        require(len(inside) == 1, "no unique section around the axis")
        section = int(inside[0])
    ids = np.flatnonzero(np.array(groups) == section)
    # Walk connected edges in order, not triangle ID order. The 3D ends
    # coincide across a sewn lip, but each segment has its own paper chart.
    i = ids[0]
    first = addresses[2 * i]
    start = first
    order = []
    flip = []
    for _ in ids:
        rev = start != addresses[2 * i]
        require(start == addresses[2 * i + int(rev)], "open ring")
        order.append(i)
        flip.append(rev)
        start = addresses[2 * i + int(not rev)]
        u, v = graph[start]
        i = v if i == u else u
    require(start == first and i == ids[0] and len(set(order)) == len(ids), "ring did not close")

    def ordered(p):
        s = p[order].copy()
        s[flip] = s[flip, ::-1]
        return s

    return a[::2][order], ordered(segments), ordered(planar)


def cross_section(x, t, paper, flat, level):
    _, space, rest = section_segments(x, t, paper, flat, level)
    return norm(space[:, 1] - space[:, 0]).sum(), norm(rest[:, 1] - rest[:, 0]).sum()


def check_gauges(x, t, paper, flat, row, tol=2.0e-5):
    """Check browser values without assuming an origin or winding on the slice."""
    _, space, rest = section_segments(x, t, paper, flat, row["level"])
    length = norm(space[:, 1] - space[:, 0])
    planar = norm(rest[:, 1] - rest[:, 0])
    keep = length > 1.0e-7
    a = length[keep]
    b = planar[keep]
    require(len(a) > 0 and b.min() > 0, "collapsed arc")
    s = np.r_[0.0, np.tile(a, 2).cumsum()]
    p = np.r_[0.0, np.tile(b, 2).cumsum()]
    require(set(row["local"]) == {"mm30", "mm60"}, "missing gauge")
    for width in (30, 60):
        require(width < a.sum(), "short loop")
        cuts = s[: len(a)]
        starts = np.r_[cuts, (cuts - width) % a.sum()]
        strain = width / (np.interp(starts + width, s, p) - np.interp(starts, s, p)) - 1
        stated = row["local"]["mm" + str(width)]
        near(
            [strain.min(), strain.max()],
            [stated["min"], stated["max"]],
            row["key"] + " moving gauge",
            tol,
        )


def glb_check(path, points, t, panel, paths, report, names, format_id):
    data = Path(path).read_bytes()
    magic, version, size, n, kind = struct.unpack_from("<5I", data)
    require((magic, version, size, kind) == (0x46546C67, 2, len(data), 0x4E4F534A), "GLB header")
    doc = json.loads(data[20 : 20 + n])
    total, bin_kind = struct.unpack_from("<II", data, 20 + n)
    require(bin_kind == 0x004E4942 and total + 28 + n == len(data), "GLB binary length")
    require(
        doc["buffers"] == [dict(byteLength=total)] and not doc.get("extensionsUsed"), "GLB buffers"
    )
    require(doc["extras"]["productionReady"] is False, "GLB release state")
    meta = doc["extras"]
    require(meta["digitalPass"] is report["digitalPass"], "GLB screening result")
    require(meta["units"] == "m" and meta["format"] == format_id, "GLB units")
    if format_id in ("ZF-SEWN-2", "ZF-SEWN-3", "ZF-SEWN-4"):
        require(meta.get("bandPass") is report["bandPass"], "GLB limb screen")
    if format_id == "ZF-SEWN-4":
        require(meta.get("routePass") is report["routes"]["passed"], "GLB route summary")
        require(
            [q.get("route") for q in meta["seams"]] == report["routes"]["runs"],
            "GLB route placement",
        )
    if format_id in ("ZF-SEWN-3", "ZF-SEWN-4"):
        require(meta.get("tightAnkles") == report["tightAnkles"], "GLB ankle exception")
    for key in ("template", "mode", "fabric", "lineNPerMPerMm", "backingKPaPerMm", "bendingRigidityMicroNm"):
        if key == "bendingRigidityMicroNm" and key not in report:
            continue
        require(meta[key] == report[key], "GLB " + key)
    require(meta["fixedPaper"] is report.get("fixedPaper", False), "GLB fixed paper")
    require(meta.get("adjustment") == report.get("adjustment"), "GLB joint adjustment")
    require(
        doc["nodes"] == [{"mesh": 0, "name": "试缝校样"}]
        and doc["scenes"] == [{"nodes": [0]}]
        and doc["scene"] == 0,
        "GLB scene transforms",
    )
    require(len(doc["meshes"]) == 1 and "animations" not in doc, "GLB mesh count")
    require(len(meta["seams"]) == len(paths), "GLB repeated seam")

    def get(i):
        a = doc["accessors"][i]
        attrib = i < 2
        require(
            a["type"] == ("VEC3" if attrib else "SCALAR")
            and a["componentType"] == (5126 if attrib else 5123),
            "GLB attribute type",
        )
        require(
            a.get("byteOffset", 0) == 0 and not a.get("normalized") and "sparse" not in a,
            "GLB attribute layout",
        )
        k = 3 if attrib else 1
        view = doc["bufferViews"][a["bufferView"]]
        require(view["buffer"] == 0 and "byteStride" not in view, "GLB buffer layout")
        require(
            view["byteLength"] == a["count"] * (12 if attrib else 2)
            and 0 <= view["byteOffset"] <= total - view["byteLength"],
            "GLB view bounds",
        )
        start = 28 + n + view["byteOffset"]
        return np.frombuffer(
            data, "<f4" if a["componentType"] == 5126 else "<u2", count=a["count"] * k, offset=start
        )

    pieces = doc["meshes"][0]["primitives"]
    require(len(pieces) == len(set(panel)), "GLB panel count")
    normals = np.zeros_like(points)
    for indices in t.T:
        np.add.at(normals, indices, area(points[t]))
    near(get(1).reshape(-1, 3), normal(normals), "GLB normals", 2e-6)
    require(doc["accessors"][0]["count"] == len(points), "GLB vertex count")
    coordinates = get(0).reshape(-1, 3)
    for k, values in (("min", coordinates.min(0)), ("max", coordinates.max(0))):
        require(np.array_equal(doc["accessors"][0][k], values), "GLB bounding box")
    worst = 0
    for j, part in enumerate(pieces):
        require(doc["materials"][j]["name"].split(" · ")[0] == names[j], "GLB material name")
        require(part.get("mode", 4) == 4 and "targets" not in part, "GLB primitive type")
        require(
            part["attributes"] == dict(POSITION=0, NORMAL=1) and part["indices"] == j + 2,
            "GLB common vertices",
        )
        pos = get(part["attributes"]["POSITION"]).astype(float).reshape(-1, 3) * 1000
        require(np.isfinite(pos).all(), "GLB non-finite position")
        require(part["material"] == j, "GLB material association")
        worst = max(worst, float(norm(pos - points).max()))
        require(np.array_equal(get(part["indices"]), t[panel == j].ravel()), "GLB triangle index")
    require(worst < 0.0002, "GLB length units")
    require({r["key"]: r["vertices"] for r in doc["extras"]["seams"]} == paths, "GLB seam geometry")
    return worst


def read_guards(values, columns, count, unique=False):
    a = np.asarray(values, float).reshape(-1, columns)
    require(np.isfinite(a).all(), "non-finite constraint")
    ids = a[:, 0].astype(int)
    require(
        np.array_equal(ids, a[:, 0]) and np.all((ids >= 0) & (ids < count)),
        "invalid constraint index",
    )
    if unique:
        require(len(np.unique(ids)) == len(ids), "duplicate area constraint")
    near(norm(a[:, 1:4]), 1.0, "constraint normal", 1.0e-6)
    return ids, a[:, 1:]


def contact_residual(stage, meta, delta, normals, faces):
    c = stage["constraints"]
    i, h = read_guards(c["halfspaces"], 5, len(delta))
    j, _ = read_guards(c["areaNormals"], 4, faces, True)
    require(
        len(i) == meta["contacts"] and len(j) == meta["secondaryAreaChecks"], "missing constraints"
    )
    lower = float(dot(normals, delta).min())
    extra = float((dot(h[:, :3], delta[i]) - h[:, 3]).min(initial=0.0))
    error = max(-lower, -extra, 0.0)
    near(error, meta["planeError"], "plane residual", 1.0e-9)
    return error


def audit(data, lib, glb=None, block=None, default_cm=None):
    require(
        data["format"] in ("ZF-SEWN-1", "ZF-SEWN-2", "ZF-SEWN-3", "ZF-SEWN-4") and data["units"] == "mm", "units"
    )
    extended = data["format"] in ("ZF-SEWN-2", "ZF-SEWN-3", "ZF-SEWN-4")
    require(data["strain"] == "engineering", "strain units")
    require(data["productionReady"] is False, "release state")
    r = data["report"]
    require(
        r["thresholds"]
        == dict(
            gapMaxMm=3,
            movement99Mm=0.1,
            movementMaxMm=0.1,
            movementWindow=64,
            planeErrorMm=0.001,
            extensionMax=0.5,
            planningMax=0.45,
            feedMax=0.15,
            travelMaxMm=15,
            ringErrorMm=1,
            coreMin=0.05,
            coreMax=0.18,
            **(dict(bandMin=0.03, bandMax=0.18) if extended else {}),
        ),
        "screen thresholds",
    )
    require(
        r["materialNPerM"] == {"CL02": [395, 290], "CL03": [271, 184]}[r["fabric"]],
        "fabric stiffness",
    )
    require(0 <= r.get("bendingRigidityMicroNm", 0) < float("inf"), "invalid bending rigidity")
    require(r["lineNPerMPerMm"] > 0 and r["backingKPaPerMm"] >= 0, "support")
    require(r["mmPerPixel"] > 0, "sheet scale")
    near(r["mmPerPixel"] * 120, r["sheetWidthCm"], "sheet width")
    require(r["productionReady"] is False, "release state in report")
    p = data["paper"]
    standard = validate_export(block, data) if block is not None else None
    b = data["contact"]
    final = data["closed"]
    sheet = np.array(p["xy"]).reshape(-1, 2)
    t = index(p)
    w = np.asarray(p["paperToSewn"])
    require(w.dtype.kind in "iu" and w.ndim == 1, "weld index type")
    ids = index(final)
    face_group = np.array(p["panelPerFace"])
    require(t.max() < len(w) and np.array_equal(w[t], ids), "welding map")
    require(
        len(set(p["panels"])) == len(p["panels"]) and set(face_group) == set(range(len(p["panels"]))),
        "missing panel",
    )
    require(
        np.isfinite(sheet).all() and len(sheet) == len(w) and t.min() >= 0 and t.max() < len(w),
        "paper",
    )
    require(len(np.unique(t)) == len(w), "unused material node")
    d = sheet[t[:, 1:]] - sheet[t[:, :1]]
    require((np.linalg.det(d) < 0).all(), "folded sheet")
    rim = edges(t)
    require(max(rim.values()) == 1, "duplicate paper edge")
    remaining = Counter(tuple(sorted((i, j))) for i, j in rim if (j, i) not in rim)
    sewn = edges(ids)
    require(max(sewn.values()) == 1 and all((j, i) in sewn for i, j in sewn), "open shell")
    require(len(np.unique(ids)) - len(sewn) // 2 + len(ids) == 2, "Euler characteristic")
    joined = xyz(final, "xyz")
    loose = xyz(data["open"], "xyz")
    initial = xyz(data["open"], "initialXYZ")
    require(len(loose) == len(initial) == len(sheet), "open node count")
    require(manifold(ids, len(joined), True) == 1, "disconnected shell")
    require(manifold(t, len(sheet), False) == len(p["panels"]), "disconnected paper")
    require(
        len(sheet) - (len(rim) + sum(remaining.values())) // 2 + len(t) == len(p["panels"]),
        "paper is not a set of disks",
    )
    raw = np.array(p["referencePx"]).reshape(-1, 2) * r["mmPerPixel"]
    require(len(raw) == len(sheet) and np.isfinite(raw).all(), "reference sheet")
    boundary = np.unique(np.asarray(list(remaining.keys())).reshape(-1))
    change = norm(raw[boundary] - sheet[boundary])
    near(
        np.quantile(change, [0.5, 0.95, 1], method="inverted_cdf"),
        [r["change"][k] for k in ("median", "p95", "max")],
        "change to reference",
    )
    gaps = []
    paired = 0
    paths = {}
    worst_gap = 0
    feed = 0
    matches = {r["key"]: r for r in r["seams"]["runs"]}
    reachable = True
    require(len(matches) == len(r["seams"]["runs"]), "duplicate seam in report")
    owners = np.full(len(sheet), -1)
    owners[t.ravel()] = np.repeat(face_group, 3)
    require(np.all(owners[t] == face_group[:, None]) and min(owners) >= 0, "panel boundaries")
    require(planar_audit(remaining, sheet, owners) == r["rims"], "flat pattern crossings")
    for path in p["seams"]:
        key = path["key"]
        row = matches[key]
        pair = np.array(path["pairedPaperIds"]).reshape(-1, 2)
        require(key not in paths and len(pair) > 1, "seam key")
        require(pair.min() >= 0 and pair.max() < len(sheet), "seam station range")
        require([p["panels"][i] for i in owners[pair[0]]] == [row["a"], row["b"]], "panel pair")
        require(len(pair) - 1 == row["intervals"], "interval count")
        require((w[pair[:, 0]] == w[pair[:, 1]]).all(), "pair mismatch")
        paths[key] = w[pair[:, 0]].tolist()
        paired += len(pair) - 1
        for a, c in zip(pair, pair[1:]):
            signs = []
            for i, j in zip(a, c):
                remaining[tuple(sorted((i, j)))] -= 1
                signs.append((i, j) in rim)
            require(signs[0] != signs[1], "seam orientation")
        length = norm(np.diff(sheet[pair], axis=0))
        near(length.sum(0), [row["left"], row["right"]], key + " lengths")
        mismatch = np.max(length.max(1) / length.min(1) - 1)
        weight = np.convolve(length.sum(1), [0.25, 0.25])
        i, j = pair[pair[:, 0] != pair[:, 1]].T
        gap = norm(loose[pair[:, 0]] - loose[pair[:, 1]]).max()
        gaps.extend(
            zip(
                weight[pair[:, 0] != pair[:, 1]],
                norm(initial[i] - initial[j]),
                norm(loose[i] - loose[j]),
            )
        )
        near(mismatch, row["maxFeed"], key + " feed")
        near(gap, row["gapMax"], key + " closure")
        line = joined[paths[key]]
        chord = norm(line[-1] - line[0])
        intervals = norm(np.diff(line, axis=0))
        near(intervals.sum(), row["sewn"], key + " sewn")
        near(chord, row["chord"], key + " chord")
        near(max(0, (intervals / length.min(1) - 1).max()), row["peak"], key + " peak")
        near(length.sum(0).max() / length.sum(0).min() - 1, row["mismatch"], key + " mismatch")
        reachable &= chord <= 1.5 * length.sum(0).min()
        feed = max(feed, mismatch)
        worst_gap = max(worst_gap, gap)
    require(
        not any(remaining.values()) and len(paths) == len(matches), "edge not consumed exactly once"
    )
    near(worst_gap, r["seams"]["gapMax"], "max gap")
    weights0, before, after = np.array(gaps).T
    # The initial lip positions are generated in float64 and packed once
    # into float32. Distance between endpoints can change by at most the
    # vector norm of one ULP per axis. No such allowance for solved gaps.
    ulp = norm(np.spacing(np.abs(initial).astype(np.float32).max(axis=0)))
    near(percentile(before, weights0), r["seams"]["gapBefore95"], "gap before", float(ulp))
    near(percentile(after, weights0), r["seams"]["gap95"], "gap after")
    near(feed, r["seams"]["maxFeed"], "max feed")
    body = Shell(lib, xyz(b, "bodyXYZ"), index(b, "bodyIndex"))
    require(manifold(body.t, len(body.x), True) == 1, "disconnected body")
    require(body.hits() == r["bodyCross"], "body self-intersections")
    placed = xyz(b, "placedXYZ")
    binding = binding_distance(b, body.x, body.t, placed, r["customBody"])
    # The solver samples its support normals before packing the reference
    # to f32. Recover those coordinates from the independently checked
    # barycentric binding. Quantizing first can jump across a finger crease.
    origin = placed if r["customBody"] else attached_position(b, body.x, body.t)
    n0 = body.project(origin)[1]
    support = xyz(b, "tangentNormals")
    near(norm(support), 1.0, "mis-scaled tangent", 1.0e-6)
    near(support, n0, "inconsistent tangent", 0.003 if r["customBody"] else 0.00001)
    original = Shell(lib, placed, ids)
    require(
        dict(self=original.hits(), body=original.hits(body)) == r["baseline"], "placement contact"
    )
    report = dict(seams=len(paths), intervals=paired, maxGapMm=float(worst_gap), maxFeed=float(feed))
    report.update(placementChangeMaxMm=binding, blockMatched=block is not None)
    require(
        r["topology"]
        == dict(
            paperEdges=2 * paired,
            joinedEdges=paired,
            euler=2,
            panels=len(p["panels"]),
            seams=len(paths),
            faces=len(ids),
        ),
        "topology counts",
    )
    keys = ["chest", "underbust", "waist", "abdomen", "highHip", "hip"]
    has_gauges = any("local" in q for k in ("initialRings", "rings") for q in r[k])
    for stage_name in ("initialRings", "rings"):
        require([q["key"] for q in r[stage_name]] == keys, "section names")
        if has_gauges:
            require(all("local" in q for q in r[stage_name]), "incomplete moving gauges")
    for row, end in zip(r["initialRings"], r["rings"]):
        require(row["level"] == end["level"] and row["body"] == end["body"], "section moved")
        near(data["measurementsCm"][row["key"]] * 10, row["body"], "target body")
        for sample in (row, end):
            if default_cm is not None or not r["customBody"]:
                change = (
                    0.92 * (row["body"] - 10 * default_cm[row["key"]]) if r["customBody"] else 0.0
                )
                near(sample["base"] + change, sample["target"], "grade target")
        if standard is not None:
            near(
                cross_section(placed, ids, standard, t, row["level"])[1],
                row["base"],
                "grade base",
                0.01,
            )
            near(
                cross_section(joined, ids, standard, t, row["level"])[1],
                end["base"],
                "grade base on garment",
            )
        worn, flat = cross_section(placed, ids, sheet, t, row["level"])
        # The export stores only the placement as float32. The original
        # registration and the ring targets use double precision.
        near([worn, flat], [row["worn"], row["relaxed"]], row["key"] + " initial", 0.01)
        if has_gauges:
            check_gauges(placed, ids, sheet, t, row, 2.0e-4)
            check_gauges(joined, ids, sheet, t, end)
    for key, tri, x in [("open", t, loose), ("closed", ids, joined)]:
        old = xyz(data[key], "previousXYZ")
        require(len(old) == len(x) == r[key]["nodes"], "stage nodes")
        previous = norm(x - old)
        sim = Shell(lib, x, tri)
        matrix = np.linalg.solve(d, x[tri[:, 1:]] - x[tri[:, :1]])
        hi = np.linalg.svd(matrix, compute_uv=False)[:, 0] - 1
        rest = abs(np.linalg.det(d)) / 2
        actual = {
            "peak": float(hi.max()),
            "p95": percentile(np.maximum(hi, 0), rest),
            "area": float(rest.sum()),
            "over50": float(rest[hi > 0.5].sum() / rest.sum()),
            "slack": float(rest[hi < -0.01].sum() / rest.sum()),
            "overCount": int((hi > 0.5).sum()),
            "movement99": float(np.quantile(previous, 0.99, method="inverted_cdf")),
            "movementMax": float(previous.max()),
            "self": sim.hits(),
            "body": sim.hits(body),
        }
        nf = normal(area(x[tri]))
        flipped = np.zeros(len(tri), bool)
        for tag, ns in [
            ("referenceFlips", n0[ids].mean(1)),
            ("nodeFlips", body.project(x)[1][tri].mean(1)),
            ("centreFlips", body.project(x[tri].mean(1))[1]),
        ]:
            actual[tag] = int((dot(nf, ns) <= 0).sum())
            if tag != "referenceFlips":
                flipped |= dot(nf, ns) <= 0
        actual["reversed"] = int(flipped.sum())
        for label, value in actual.items():
            near(value, r[key][label], key + " " + label)
        travel = float(norm(x - (placed if key == "closed" else placed[w])).max())
        near(travel, r[key]["travelMax"], key + " travel", 0.00015)
        actual["travelMax"] = travel
        addr = w if key == "open" else np.arange(len(x))
        actual["planeError"] = contact_residual(
            data[key], r[key], x - placed[addr], support[addr], len(tri)
        )
        report[key] = actual
        if key == "closed":
            require([v["name"] for v in r["byPanel"]] == p["panels"], "panel list")
            for j, row in enumerate(r["byPanel"]):
                valid = face_group == j
                near(
                    [
                        float(rest[valid].sum()),
                        max(float(hi[valid].max()), 0.0),
                        float(rest[valid & (hi > 0.5)].sum() / rest[valid].sum()),
                    ],
                    [row["area"], row["peak"], row["over50"]],
                    "panel " + row["name"],
                )
            near(np.maximum(hi, 0), final["principalExtensionPerFace"], "strain per face")
            pressure, mass = membrane_load(d, matrix, x, tri, n0, r["materialNPerM"])
            report["peakArea10MeanKPa"] = check_peak(r["load"]["hotspot"], x, tri, pressure, mass)
            report["loadP95KPa"] = percentile(pressure, mass)
            report["loadPeakKPa"] = float(pressure.max())
            report["maxLoadDeltaKPa"] = float(abs(pressure - final["normalLoadKPaPerNode"]).max())
            near(pressure, final["normalLoadKPaPerNode"], "normal load", 0.001)
            near(
                [report["loadP95KPa"], report["loadPeakKPa"]],
                [r["load"]["p95"], r["load"]["peak"]],
                "load summary",
                0.001,
            )
            report["winding"] = float(winding(body.x[0], x, tri))
            report["bodyWinding"] = float(winding(x[0], body.x, body.t))
            near(report["winding"], r["coverage"]["clothWinding"], "winding")
            near(report["bodyWinding"], r["coverage"]["bodyWinding"], "body winding")
            dist = norm(body.x - sim.project(body.x)[0])
            report["near3"] = float(np.average(dist <= 3, weights=weights(body.x, body.t)))
            near(report["near3"], r["coverage"]["near3"], "coverage")
            near(percentile(dist, weights(body.x, body.t)), r["coverage"]["p95"], "distance 95")
            near(float(dist.max()), r["coverage"]["max"], "max distance")
            for row in r["rings"]:
                worn, flat = cross_section(x, tri, sheet, t, row["level"])
                near(cross_section(x, tri, raw, t, row["level"])[1], row["raw"], row["key"] + " raw")
                near([worn, flat], [row["worn"], row["relaxed"]], row["key"])
                near(worn / flat - 1, row["extension"], row["key"])
    enclosed = bool(
        abs(report["winding"] - 1) < 1e-4
        and abs(report["bodyWinding"]) < 1e-4
        and not (report["closed"]["self"] or report["closed"]["body"])
    )
    require(enclosed == r["coverage"]["enclosed"], "enclosure")
    stage = lambda q: (
        q["movement99"] <= 0.1
        and q["movementMax"] <= 0.1
        and q["planeError"] <= 0.001
        and q["travelMax"] < 15
        and q["peak"] <= 0.5
        and not any(q[k] for k in ("self", "body", "nodeFlips", "centreFlips", "referenceFlips"))
    )
    core = all(0.05 <= v["extension"] <= 0.18 for v in r["rings"])
    graded = r["mode"] in ("balanced", "local")
    initial_bands = r.get("initialBands", [])
    if extended and r["customBody"] and r["mode"] == "balanced":
        from sections import measure

        require(len(initial_bands) == 19, "incomplete initial oblique targets")
        observed = measure(data, brief=True, additional_pose=placed)["rows"]
        for q in initial_bands:
            key = q["key"] + ("-" + q["side"] if q["side"] else "")
            require(key in observed, "unexpected or duplicate grade target " + key)
            check = observed.pop(key)
            require(
                min(q["original"], q["originalWorn"], q["target"]) > 0, "invalid reference length"
            )
            near(
                [check["wornMm"], check["relaxedMm"]],
                [q["worn"], q["relaxed"]],
                "initial section " + key,
                0.01,
            )
            near(
                q["original"] * q["worn"] / q["originalWorn"],
                q["target"],
                "incorrect grade ratio " + key,
            )
        require(not observed, "missing grade target")
    else:
        require(not initial_bands, "unexpected oblique targets")
    on_target = not graded or all(
        abs(v["relaxed"] - v["target"]) <= 1 for v in [*r["initialRings"], *initial_bands]
    )
    mechanical = bool(
        enclosed
        and stage(report["open"])
        and stage(report["closed"])
        and worst_gap <= 3
        and feed <= 0.15
        and reachable
        and on_target
        and not (r["bodyCross"] or any(r["baseline"].values()) or any(r["rims"].values()))
    )
    require("path" in r and "motion" in data, "missing motion record")
    require("opening" in r and "partedXYZ" in data["open"], "missing opening record")
    report["path"] = report["opening"] = None
    if mechanical and core:
        from motion import confirm

        report["path"] = confirm(data, lib)
        mechanical = bool(report["path"]["passed"])
    else:
        require(r["path"] is None and data["motion"] is None, "unearned motion result")
    if mechanical and core and r["opening"] is not None:
        from opening import confirm_opening

        report["opening"] = confirm_opening(data, lib)
    else:
        require(r["opening"] is None and data["open"]["partedXYZ"] is None, "unearned opening result")
        if core:
            mechanical = False
    report["format"] = data["format"]
    report["separator"] = r.get("separator")
    if extended:
        require(
            "bands" in r and "bandPass" in r and len(r["bands"]) == 19, "missing oblique sections"
        )
    if "bands" in r or "bandPass" in r:
        from sections import measure

        report["bands"] = measure(data, brief=True)
    routed = data["format"] == "ZF-SEWN-4"
    if routed:
        from route_audit import seam_bends, seam_clearance, verify_routes

        report["routes"] = verify_routes(body.x, joined, ids, paths, r["routes"])
        report["routes"]["seamClearance"] = seam_clearance(body, joined, paths)
        report["routes"]["bends"] = seam_bends(p, joined, ids, paths)
    report.update(
        mechanicalPass=mechanical,
        corePass=core,
        digitalPass=mechanical and core and (not extended or report["bands"]["passed"])
        and (not routed or report["routes"]["passed"]),
    )
    for k in ("mechanicalPass", "corePass", "digitalPass"):
        require(report[k] == r[k], k + " disagrees with measurements")
    if routed and report["digitalPass"]:
        # A short return between the 1% sections can still catch a needle
        # under the arch. Bound every interval on the exact welded mesh.
        from foot_path import certify

        bounds = certify(body.x, joined, ids, paths)
        require(all(v["passed"] for v in bounds.values()), "uncertified foot side interval")
        report["routes"]["continuousSides"] = bounds
    if glb:
        report["glbMaxDeltaMm"] = glb_check(
            glb, joined, ids, face_group, paths, r, p["panels"], data["format"]
        )
    return report


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3, 4):
        raise SystemExit(__doc__)
    with tempfile.TemporaryDirectory() as directory:
        result = audit(
            json.loads(Path(sys.argv[1]).read_text()),
            build_native(directory),
            sys.argv[2] if len(sys.argv) >= 3 else None,
            decode(sys.argv[3]) if len(sys.argv) == 4 else None,
        )
        print(json.dumps(result, indent=2))

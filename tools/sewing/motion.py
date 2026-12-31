"""Build and check continuous paths between two exported equilibrium states.

The candidate waypoints are *not* integrator iterates. They are a geometric
witness. Stage forces are checked separately at the actual two equilibrium
states. No physical sewing order or contact pressure follows from this.
"""

import ctypes as C
from pathlib import Path
import json
import numpy as np

from verify import build_native, Shell, require, index, xyz, norm, dot, near


def bind(lib):
    i, p = C.c_int, C.c_void_p
    lib.trail.argtypes = [p, p, p, p, i, i, p, p, p]
    lib.trail.restype = None
    return lib


def engine(temp):
    return bind(build_native(temp, motion=True))


def sweep(lib, x, f, end, w, body, depth=13, capacity=2048, *, counts_only=False):
    """x and f are indexed in the starting topology; w may only merge at end."""
    x = np.ascontiguousarray(x, float)
    f = np.ascontiguousarray(f, np.int32)
    w = np.ascontiguousarray(w, np.int32)
    end = np.ascontiguousarray(end, float)
    require(
        x.ndim == 2
        and x.shape[1] == 3
        and np.isfinite(x).all()
        and f.ndim == 2
        and f.shape[1] == 3
        and f.min() >= 0
        and f.max() < len(x),
        "invalid sweep mesh",
    )
    require(
        len(w) == len(x)
        and w.ndim == 1
        and w.min() == 0
        and w.max() < len(end)
        and end.ndim == 2
        and end.shape[1] == 3
        and np.isfinite(end).all(),
        "invalid sweep target",
    )
    require(not np.any(w[f] == np.roll(w[f], 1, axis=1)), "weld degeneracy")
    require(0 <= depth <= 24 and 0 < capacity <= 100000, "invalid interval check limits")
    # Line searches can reject a proposed step with many thousands of crossings.
    # Ask the native traversal to count all of them without storing witnesses.
    if counts_only:
        capacity = 0
    target = end[w]
    surface = Shell(lib, x, f)
    tests = np.empty((2, 4), np.int32)
    pairs = np.empty((2, capacity, 3), np.int32)
    when = np.empty((2, capacity), float)
    lib.trail(
        surface.ptr,
        target.ctypes.data,
        w.ctypes.data,
        body.ptr,
        depth,
        capacity,
        tests.ctypes.data,
        pairs.ctypes.data,
        when.ctypes.data,
    )
    out = {}
    for k, key in enumerate(("self", "body")):
        candidates, missing, visits, deep = map(int, tests[k])
        require(0 <= missing and (counts_only or missing <= capacity), "too many unresolved pairs")
        out[key] = dict(
            sweptPairs=candidates,
            unresolved=missing,
            intervals=visits,
            deepest=deep,
            pairs=pairs[k, :missing].tolist(),
            time=when[k, :missing].tolist(),
        )
    return out


def average(x, w):
    z = np.zeros((w.max() + 1, 3))
    np.add.at(z, w, x)
    count = np.bincount(w)
    require(count.min() > 0, "unused vertex")
    return z / count[:, None]


def minima(a, b, c):
    """Minimum of a scalar quadratic in the Bernstein basis over [0,1]."""
    v = a - 2 * b + c
    t = np.divide(a - b, v, out=np.zeros_like(v), where=v > 0)
    t = np.clip(t, 0, 1)
    inside = a * (1 - t) ** 2 + 2 * b * t * (1 - t) + c * t**2
    return np.minimum(np.minimum(a, c), inside)


def orientation(p, q, reference):
    a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    c, d = q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]
    return minima(
        dot(np.cross(a, b), reference),
        0.5 * dot(np.cross(a, d) + np.cross(c, b), reference),
        dot(np.cross(c, d), reference),
    )


def distances(pos, t, sources):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    i, j = t.ravel(), np.roll(t, -1, axis=1).ravel()
    A = coo_matrix((norm(pos[i] - pos[j]), (i, j)), shape=(len(pos), len(pos))).tocsr()
    return dijkstra(A, directed=False, indices=np.unique(sources), min_only=True)


def limit_waypoint(seed, t, B):
    """Reconstruct the proposed limiting operation in material space.

    Use a separate linear algebra implementation. A reconstructed point
    still has to pass the continuous geometry and extension checks.
    """
    mid = seed.copy()
    for _ in range(24):
        G = B @ (mid[t[:, 1:]] - mid[t[:, :1]])
        a = dot(G[:, 0], G[:, 0])
        b = dot(G[:, 0], G[:, 1])
        c = dot(G[:, 1], G[:, 1])
        ids = np.flatnonzero((a + c + np.hypot(a - c, 2 * b)) * 0.5 > 1.5**2)
        if not len(ids):
            break
        for f in ids:
            angle = 0.5 * np.arctan2(2 * b[f], a[f] - c[f])
            coeff = np.array([np.cos(angle), np.sin(angle)]) @ B[f]
            weights = np.r_[-coeff.sum(), coeff]
            v = coeff @ (mid[t[f, 1:]] - mid[t[f, 0]])
            length = np.linalg.norm(v)
            if length <= 1.5:
                continue
            mid[t[f]] += np.outer(weights, v) * ((1.498 - length) / (length * (weights @ weights)))
    return mid


class PathCheck:
    def __init__(self, lib, r):
        self.lib = lib
        p = r["paper"]
        self.f = index(p)
        self.t = index(r["closed"])
        self.w = np.asarray(p["paperToSewn"], np.int32)
        self.body = Shell(lib, xyz(r["contact"], "bodyXYZ"), index(r["contact"], "bodyIndex"))
        self.x = xyz(r["open"], "xyz")
        self.y = xyz(r["closed"], "xyz")
        self.z = average(self.x, self.w)
        require(np.array_equal(self.t, self.w[self.f]), "different sewn faces")
        self.q = np.asarray(p["xy"]).reshape(-1, 2)[self.f]
        self.B = np.linalg.inv(self.q[:, 1:] - self.q[:, :1])
        self.factor = abs(np.linalg.det(self.B))
        self.reference = xyz(r["contact"], "tangentNormals")[self.t].mean(1)
        self.reforigin = xyz(r["contact"], "placedXYZ")
        self.nodes = np.arange(len(self.y))

    def step(self, p, v, opened):
        w, f = (self.w, self.f) if opened else (self.nodes, self.t)
        result = sweep(self.lib, p, f, v, w, self.body)
        margin = orientation(p[f], v[self.t], self.reference) * self.factor

        # Spectral norm on affine deformations is convex, as is travel.
        def deformation(a, t):
            G = self.B @ (a[t[:, 1:]] - a[t[:, :1]])
            return np.maximum(0, np.linalg.svd(G, compute_uv=False)[:, 0] - 1)

        stretch = np.maximum(deformation(p, f), deformation(v, self.t))
        travel = np.maximum(norm(v - self.reforigin)[self.t], norm(p - self.reforigin[w])[f])
        invalid = ~((margin > 1.0e-9) & (stretch <= 0.5) & (travel.max(1) < 15))
        result.update(
            minReferenceAreaRatio=float(margin.min()),
            peak=float(stretch.max()),
            invalid=np.flatnonzero(invalid).tolist(),
            invalidFaces=int(invalid.sum()),
            travelMaxMm=float(travel.max()),
        )
        result["passed"] = not (
            result["self"]["unresolved"] or result["body"]["unresolved"] or invalid.any()
        )
        return result

    def failures(self, data):
        faces = set()
        for i, j, _ in data["self"]["pairs"]:
            faces.update((i, j))
        for i, j, _ in data["body"]["pairs"]:
            faces.add(i)
        faces.update(data["invalid"])
        return np.array(sorted(faces), int)

    def route(self, v):
        return [self.step(self.x, v, True), self.step(v, self.y, False)]

    def delay(self, direct, width):
        slow = self.t[self.failures(direct)]
        d = distances(self.y, self.t, slow)
        f = np.minimum(d / width, 1.0)
        alpha = f * f * (3.0 - 2.0 * f)
        return np.where((alpha >= 1)[:, None], self.y, self.z + alpha[:, None] * (self.y - self.z))


def compare(result, reported):
    require(isinstance(reported, dict), "missing path interval")
    clean = {}
    for k in ("self", "body"):
        actual = {
            key: result[k][key] for key in ("sweptPairs", "unresolved", "intervals", "deepest")
        }
        require(actual == reported.get(k), "swept " + k + " counts differ")
        clean[k] = actual
    for k in ("minReferenceAreaRatio", "peak", "travelMaxMm"):
        near(result[k], reported[k], "path " + k, 1.0e-9)
        clean[k] = result[k]
    for k in ("invalidFaces", "passed"):
        require(result[k] == reported.get(k), "path " + k)
        clean[k] = result[k]
    return clean


def confirm(data, lib):
    """Verify the *exported* route, including rejected direct motion.

    End states are checked elsewhere against both the geometry and the GLB.
    The waypoint is a numerical witness. Reproduce its construction too, so
    that the reported distance has a verifiable meaning.
    """
    path = data["report"]["path"]
    require(isinstance(path, dict), "missing path certificate")
    checker = PathCheck(bind(lib), data)
    direct = checker.step(checker.x, checker.y, True)
    clean = compare(direct, path["direct"])
    via = data.get("motion")
    width = path.get("widthMm")
    kind = path.get("kind")
    if width is None:
        require(path.get("waypointAdjustmentMm") is None, "unexpected delay adjustment")
    if kind != "staged":
        require(path.get("localShiftMm") is None, "unexpected local correction")
    if kind == "direct":
        require(direct["passed"] and width is None and via is None, "wrong direct motion")
        segments = [direct]
    elif kind == "staged":
        require(not direct["passed"] and width in (None, 28, 60, 12, 100), "wrong staged motion")
        require(isinstance(via, list) and len(via) == 3 * len(checker.y), "missing waypoint")
        q = np.asarray(via, float).reshape(-1, 3)
        require(
            q.shape == checker.y.shape and np.isfinite(q).all(), "invalid intermediate positions"
        )
        if width is None:
            shift = norm(q - checker.y)
            allowed = checker.t[checker.failures(direct)]
            require(
                shift.max() > 1.0e-10 and np.isin(np.flatnonzero(shift > 0.0), allowed).all(),
                "nonlocal motion change",
            )
            near(shift.max(), path.get("localShiftMm", -1.0), "motion shift", 1.0e-9)
        else:
            expected = checker.delay(direct, width)
            if path.get("waypointAdjustmentMm") is not None:
                limited = limit_waypoint(expected, checker.t, checker.B)
                shift = norm(limited - expected).max()
                require(shift > 0.0, "unnecessary delay adjustment")
                near(shift, path["waypointAdjustmentMm"], "adjusted delay shift", 1.0e-8)
                expected = limited
            if path.get("localShiftMm") is not None:
                previous = checker.step(checker.x, expected, True)
                fails = checker.failures(previous)
                require(
                    not previous["passed"] and not previous["invalidFaces"] and len(fails),
                    "unnecessary extra projection",
                )
                shift = norm(q - expected)
                require(
                    shift.max() > 1.0e-10
                    and np.isin(np.flatnonzero(shift > 1.0e-8), checker.t[fails]).all(),
                    "unexpected change outside the intermediate conflict",
                )
                near(shift.max(), path["localShiftMm"], "extra motion shift", 1.0e-8)
            else:
                require(abs(q - expected).max() < 1.0e-8, "wrong waypoint")
        segments = checker.route(q)
        require(all(s["passed"] for s in segments), "unproven staged motion")
    else:
        require(
            kind == "unresolved" and not direct["passed"] and width is None and via is None,
            "wrong unresolved motion",
        )
        segments = []
    require(
        isinstance(path.get("segments"), list) and len(path["segments"]) == len(segments),
        "missing interval",
    )
    results = [compare(step, item) for step, item in zip(segments, path["segments"], strict=True)]
    require(path["passed"] is bool(results), "motion result")
    return dict(
        kind=kind,
        passed=bool(results),
        widthMm=width,
        localShiftMm=path.get("localShiftMm"),
        waypointAdjustmentMm=path.get("waypointAdjustmentMm"),
        direct=clean,
        segments=results,
    )


if __name__ == "__main__":
    import sys
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        lib = engine(tmp)
        for filename in sys.argv[1:]:
            saved = json.loads(Path(filename).read_text())
            result = confirm(saved, lib)
            print(
                filename,
                result["kind"],
                result["widthMm"],
                [sum(s[k]["sweptPairs"] for k in ("self", "body")) for s in result["segments"]],
            )

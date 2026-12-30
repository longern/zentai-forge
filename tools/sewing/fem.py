"""Shared operators of the offline FEM and triangle hierarchy, in mm."""

import ctypes as C
import json
import time
from optimize import minim

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla


def norm(a):
    return np.linalg.norm(a, axis=-1)


X = np.fromfile("default.body", "f").reshape(-1, 3).astype("d") * 1000
N = np.fromfile("default.n", "f").reshape(-1, 3).astype("d")
F = np.fromfile("tri.raw", "I").reshape(-1, 3)
sheet = np.fromfile("flat.raw", "d").reshape(-1, 2) / 1.25
idx = np.fromfile("index.raw", "H").reshape(-1, 3)
island = np.fromfile("island.raw", "B")
sect = np.fromfile("zones.raw", "B")
names = "A-L A-R B-L B-R C-L C-R D-L D-R E-L E-R M".split()
guide = json.load(open("default.json"))["guides"]

lib = C.CDLL("./kernels.so")
i = C.c_int
d = C.c_double
p = C.c_void_p


def bind(name, ret, *args):
    fn = getattr(lib, name)
    fn.argtypes = args
    fn.restype = ret
    return fn


tree = bind("tree", p, i, p, i, p)
release = bind("release", None, p)
query = bind("query", None, p, i, p, p, p, p)
crossings = bind("crossings", i, p, p, i, p)


def c(x):
    assert x.flags.c_contiguous
    return x.ctypes.data


def point(v):
    x = np.ascontiguousarray(v, dtype=np.float64)
    assert x.ndim == 2 and x.shape[1] == 3
    return x


class Mesh:
    def __init__(self, x, t):
        self.x = x = point(x)
        self.t = t = np.ascontiguousarray(t, dtype=np.int32)
        assert t.ndim == 2 and t.shape[1] == 3 and t.max() < len(x) and t.min() >= 0
        self.obj = tree(len(x), c(x), len(t), c(t))

    def __del__(self):
        if getattr(self, "obj", None):
            release(self.obj)

    def project(self, x, hint=None):
        x = point(x)
        if hint is None:
            hint = np.full(len(x), -1, np.int32)
        assert hint.dtype == np.int32 and len(hint) == len(x)
        y = np.empty_like(x)
        w = np.empty_like(x)
        query(self.obj, len(x), c(x), c(hint), c(y), c(w))
        return hint, y, w

    def intersect(self, mesh=None):
        limit = max(len(self.t), 10000)
        out = np.empty((limit, 2), np.int32)
        obj = self.obj if mesh is None else mesh.obj
        n = crossings(self.obj, obj, limit, c(out))
        if n > limit:
            out = np.empty((n, 2), np.int32)
            n = crossings(self.obj, obj, n, c(out))
        return out[:n]


directed = bind("directed", None, p, i, p, p, p, d, p, p, p)


def directional(mesh, x, dir, normals, penalty=12):
    x = point(x)
    dir = point(dir)
    normals = point(normals)
    assert len(x) == len(dir) and len(normals) == len(mesh.t)
    ids = np.zeros(len(x), np.int32)
    y = np.empty_like(x)
    w = np.empty_like(x)
    directed(mesh.obj, len(x), c(x), c(dir), c(normals), penalty, c(ids), c(y), c(w))
    return ids, y, w


"""Register sewn reference topology to a reference surface. No changes to the UVs."""
membrane = bind("membrane", d, i, p, p, p, p, p, p, p)


def dot(a, b):
    return np.sum(a * b, axis=-1)


def unit(a):
    return a / np.maximum(norm(a), 1e-12)[:, None]


def apply(t, x):
    return x[t].mean(1)


def areaVec(t, x):
    return np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]])


def unitNormal(t, x):
    return unit(areaVec(t, x))


def nodeNormal(t, x):
    a = areaVec(t, x)
    v = np.zeros_like(x)
    for j in t.T:
        np.add.at(v, j, a)
    return unit(v)


def setup(q, t):
    # directional gradients, positive sign runs UP the page (front-facing).
    a = q[t[:, 1]] - q[t[:, 0]]
    b = q[t[:, 2]] - q[t[:, 0]]
    det = a[:, 1] * b[:, 0] - a[:, 0] * b[:, 1]
    assert det.min() > 1e-6
    return np.column_stack((-b[:, 1] / det, -b[:, 0] / det, a[:, 1] / det, a[:, 0] / det, 0.5 * det))


def laplacian(n, t, r):
    G = r[:, :4].reshape(-1, 2, 2)
    G = np.concatenate((-G.sum(1, keepdims=True), G), 1)
    K = G @ G.transpose(0, 2, 1) * r[:, 4, None, None]
    return sp.coo_matrix(
        (K.ravel(), (np.repeat(t, 3, axis=1).ravel(), np.tile(t, (1, 3)).ravel())), (n, n)
    ).tocsc()


def energy(
    t,
    x,
    r,
    normal,
    metric=1.0,
    orient=12.0,
    cap=0.0,
    ceiling=1.5,
    floor=0.43,
    angle=0.18,
    diag=0.0,
    report=False,
):
    g = np.zeros_like(x)
    out = np.empty((len(t), 4)) if report else None
    w = np.array([metric, orient, cap, ceiling, floor, angle, diag, 0.0])
    val = membrane(len(t), c(t), c(x), c(g), c(r), c(normal), c(w), c(out) if report else None)
    return val, g, out


def diag(x):
    return sp.diags(x, format="csc")


def varea(t, a):
    return np.bincount(t.ravel(), np.repeat(a / 3, 3))


class Garment:
    def __init__(self, src="net.npz", body=None):
        net = dict(np.load(src))
        self.uv = net["paper"]
        self.ft = net["faces"]
        self.panel = net["panel"]
        self.t = np.ascontiguousarray(net["tri"], np.int32)
        self.w = net["weld"]
        self.net = net
        self.n = self.w.max() + 1
        self.mesh = Mesh(X if body is None else body, F)
        self.normal = nodeNormal(self.mesh.t, self.mesh.x)
        self.fn = unitNormal(self.mesh.t, self.mesh.x)
        self.px = 1.48
        self.r = setup(self.uv * self.px, self.ft)
        self.area = self.r[:, 4]
        self.A = varea(self.t, self.area)
        self.K = laplacian(self.n, self.t, self.r)

    def project(self, y, offset=0.0):
        i, p, w = self.mesh.project(y)
        nv = unit((self.normal[self.mesh.t[i]] * w[:, :, None]).sum(1))
        dist = dot(y - p, nv)
        return p + nv * offset, nv, dist

    def summary(self, y, detail=False):
        p, n, dist = self.project(y)
        fn = unit(apply(self.t, n))
        e, g, o = energy(self.t, y, self.r, fn, report=True)
        t = self.t
        rev = o[:, 2] < 0
        self.shell = Mesh(y, self.t)
        pairs = self.shell.intersect()
        count = len(self.shell.intersect(self.mesh)) if detail else "-"
        face = unitNormal(t, y)
        _, n2, dist2 = self.project(apply(t, y))
        flips = dot(face, n2) < 0
        print(
            "H",
            np.round(np.percentile(o[:, 0], [50, 95, 99, 100]), 2),
            "L",
            np.round(np.percentile(o[:, 1], [0, 5, 50]), 2),
            "det",
            round(o[:, 2].min(), 3),
            "rev",
            rev.sum(),
            flips.sum(),
            "self",
            len(pairs),
            "body",
            count,
            "dist",
            np.round(np.percentile(dist, [0, 50, 100]), 1),
            "cen",
            np.round(np.percentile(dist2, [0, 100]), 1),
            flush=True,
        )
        if detail:
            for i, key in enumerate(names):
                ids = self.panel == i
                apex = o[ids, 0].max()
                print(
                    key,
                    round(apex, 2),
                    "flip",
                    flips[ids].sum(),
                    "self",
                    ids[pairs].sum(),
                    "areaOver",
                    (self.area[ids] * (o[ids, 0] > 1.5)).sum().round(),
                )
        return o, pairs

    def align(
        self,
        y,
        target,
        steps=10,
        inner=20,
        thick=1.5,
        tether=0.001,
        sdf=0.035,
        minarea=0.4,
        orient=20.0,
        angle=0.3,
        cap=0.0,
        ceiling=1.45,
        metric=1,
        verbose=False,
        extra=None,
    ):
        n = self.n
        t = self.t
        A = self.A
        scale = metric + 0.04 * orient + 0.32 * angle + 0.065 * cap
        w = np.broadcast_to(tether, (n,)).copy()
        solver = sla.factorized(scale * self.K + diag(A * (w + sdf * 0.16 + 1e-5)))

        # Lagged normal and tangent-plane projections from true closest triangles.
        def solve(v):
            return solver(v)

        for k in range(steps):
            p, normals, d = self.project(y, thick)
            fn = unit(apply(t, normals))

            def force(x):
                val, g, _ = energy(
                    t,
                    x,
                    self.r,
                    fn,
                    metric=metric,
                    orient=orient,
                    cap=cap,
                    ceiling=ceiling,
                    floor=minarea,
                    angle=angle,
                )
                reg = x - target
                gap = dot(x - p, normals)
                g += (w * A)[:, None] * reg + (A * sdf * gap)[:, None] * normals
                val += 0.5 * np.sum(A * (sdf * gap**2 + w * dot(reg, reg)))
                if extra:
                    val += extra(x, g)
                return val, g

            new, val = minim(force, y, solve, inner)
            if verbose:
                print(k, round(val, 1), norm(new - y).max().round(3))
            y = new
        return y


def initialize():
    s = Garment()
    y0 = np.load("initial.npz")["y"]
    y = y0
    t = time.time()
    for i, (nit, nt, reg, sdf, m, slope) in enumerate(
        [
            (8, 25, 0.009, 0.015, 0.18, 5),
            (12, 25, 0.001, 0.025, 0.3, 10),
            (14, 30, 0.0002, 0.06, 0.36, 18),
            (15, 30, 0.00005, 0.08, 0.4, 25),
        ]
    ):
        y = s.align(y, y0, nit, nt, tether=reg, sdf=sdf, minarea=m, orient=slope)
        print("stage", i, time.time() - t, flush=True)
        s.summary(y, i == 3)
        np.save("y" + str(i), y)

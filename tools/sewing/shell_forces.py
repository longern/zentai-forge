"""Contact between moving triangles and a rigid mandrel.

Barrier values and derivatives are used for descent. Separation and
motion of the final mesh are independently checked by other routines.
"""

import ctypes as ct
import subprocess
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from verify import require, Shell


def build(folder):
    root = Path(__file__).parent
    target = Path(folder) / "shell.so"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-shared",
            "-fPIC",
            root / "shell_contact.cpp",
            root / "bed.cpp",
            "-o",
            target,
        ],
        check=True,
    )
    return bind(target)


def bind(path):
    lib = ct.CDLL(str(Path(path).resolve()))
    i, p, d = ct.c_int, ct.c_void_p, ct.c_double
    lib.tree.argtypes = [i, p, i, p]
    lib.tree.restype = p
    lib.query.argtypes = [p, i, p, p, p, p]
    lib.query.restype = None
    lib.crossings.argtypes = [p, p, i, p]
    lib.crossings.restype = i
    lib.release.argtypes = [p]
    lib.release.restype = None
    lib.shellForces.argtypes = [p, i, p, i, p, p, p, p, p, i, p, p, p, p, p, p]
    lib.shellForces.restype = i
    lib.skinWindows.argtypes = [p, p, i, p, p]
    lib.skinWindows.restype = i
    lib.onTable.argtypes = [i, p, p, p, p, p, p, d, d, i, p, p, p]
    lib.onTable.restype = d
    return lib


def matrix(ids, jac, n, negative):
    """Row factors are derivatives w.r.t. moving cloth nodes only."""
    mask = ids >= 0
    i, j = np.nonzero(mask)
    col = ids[i, j]
    v = jac[i, j]
    axis = np.arange(3)
    pos = sp.coo_matrix(
        (v.ravel(), (np.repeat(i, 3), (col[:, None] * 3 + axis).ravel())), shape=(len(ids), 3 * n)
    ).tocsr()
    pos.eliminate_zeros()
    H = pos.T @ pos
    if negative is not None:
        out = sp.coo_matrix((negative[i, j], (i, col)), shape=(len(ids), n)).tocsr()
        out.eliminate_zeros()
        H -= sp.kron(out.T @ out, sp.eye(3), format="csr")
    return H


def windows(surface, field, radii):
    """Integrate piecewise-linear or face-constant densities over the mesh.

    For each centre vertex, return both the patch area and the integral.
    Distance is the piecewise linear interpolant of edge-path distances.
    """
    values = np.ascontiguousarray(field, float)
    radii = np.ascontiguousarray(radii, float)
    require(
        values.shape == surface.t.shape
        and np.isfinite(values).all()
        and radii.ndim == 1
        and len(radii) > 0
        and np.isfinite(radii).all()
        and np.all(radii > 0),
        "invalid pressure field",
    )
    result = np.zeros((len(surface.x), len(radii), 2))
    n = surface.lib.skinWindows(
        surface.ptr, values.ctypes.data, len(radii), radii.ctypes.data, result.ctypes.data
    )
    require(
        n == len(surface.x) and np.isfinite(result).all() and np.all(result[:, :, 0] > 0),
        "invalid measuring patch",
    )
    return result


def tributaries(t, area):
    """Store one material-area weight per unique vertex and undirected edge."""
    u = np.asarray(t, np.int64).ravel()
    v = np.roll(t, -1, axis=1).ravel()
    edge = np.minimum(u, v) * (int(u.max()) + 1) + np.maximum(u, v)
    result = np.zeros((len(t), 6))
    for k, address in enumerate((u, edge)):
        _, owner, ids = np.unique(address, return_index=True, return_inverse=True)
        result[owner // 3, owner % 3 + 3 * k] = np.bincount(ids.ravel(), np.repeat(area / 3.0, 3))
    return result


class Force:
    def __init__(self, lib, body, tri, area, *, features=False):
        self.lib = lib
        self.body = Shell(lib, *body)
        self.tri = np.ascontiguousarray(tri, np.int32)
        self.area = np.ascontiguousarray(area, float)
        require(self.tri.shape == (len(area), 3) and self.area.min() > 0.0, "invalid surface")
        self.cap = 4096
        self.cells = []
        if features:
            q = self.body.x[self.body.t]
            measure = 0.5 * np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1)
            require(measure.min() > 0.0, "invalid mandrel triangles")
            self.cells = [tributaries(self.tri, self.area), tributaries(self.body.t, measure)]

    def query(self, z, parameters, want=False, exact=True, *, skin=False):
        """Max support distances, effective stiffness and regularization in mm."""
        x = np.ascontiguousarray(z, float)
        params = np.ascontiguousarray(parameters, float)
        require(
            len(x) > self.tri.max()
            and self.tri.min() >= 0
            and x.shape == (len(z), 3)
            and np.isfinite(x).all(),
            "invalid contact positions",
        )
        require(
            params.shape == (4,)
            and np.isfinite(params).all()
            and min(params[:2]) > 2.0 * params[3] > 0.0
            and params[2] >= 0.0,
            "invalid activation range",
        )
        info = np.empty((2, 6))
        while True:
            m = self.cap if want else 0
            ids = np.empty((m, 6), np.int32)
            positive = np.empty((m, 6, 3))
            negative = np.zeros((m, 6)) if exact and m else None
            g = np.zeros((2, len(z), 3))
            applied = np.zeros((len(self.body.t), 3, 4)) if skin else None
            total = self.lib.shellForces(
                self.body.ptr,
                len(z),
                x.ctypes.data,
                len(self.tri),
                self.tri.ctypes.data,
                self.area.ctypes.data,
                params.ctypes.data,
                g.ctypes.data,
                info.ctypes.data,
                m,
                ids.ctypes.data,
                positive.ctypes.data,
                negative.ctypes.data if negative is not None else None,
                applied.ctypes.data if skin else None,
                *(tuple(v.ctypes.data for v in self.cells) or (None, None)),
            )
            if total <= m:
                break
            require(want and total < 6.0e6, "contact system too large")
            self.cap = max(total, int(total * 1.12))
        H = (
            matrix(
                ids[:total], positive[:total], len(z), None if negative is None else negative[:total]
            )
            if m
            else None
        )
        return (info, g, H, applied) if skin else (info, g, H)

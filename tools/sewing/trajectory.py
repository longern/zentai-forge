"""Differentiate a short, local closed-shell relaxation for inverse grading.

This model predicts small material changes at fixed bind and contact frames.
It has no role in deciding whether a proposal passes. The full open-seam and
welded-mesh solves are always run again outside this predictor.
"""

import ctypes as ct
from pathlib import Path
import subprocess

import numpy as np

from verify import require


class Data(ct.Structure):
    _fields_ = [("faces", ct.c_int), ("vertices", ct.c_int)] + [
        (k, ct.c_void_p)
        for k in (
            "body",
            "paper",
            "target",
            "normals",
            "fn",
            "rest",
            "diagonal",
            "mass",
            "opt",
            "extra",
            "states",
            "residual",
            "active",
        )
    ]


def compile_library(folder):
    target = Path(folder).resolve() / "trajectory.so"
    subprocess.run(
        [
            "g++",
            "-march=native",
            "-O3",
            "-fopenmp",
            "-std=c++17",
            "-fPIC",
            "-shared",
            Path(__file__).with_suffix(".cpp"),
            "-o",
            target,
        ],
        check=True,
    )
    return ct.CDLL(str(target))


def metric(q, t):
    """Y up for membrane directions. Y down in the paper file."""
    a = q[t[:, 1]] - q[t[:, 0]]
    b = q[t[:, 2]] - q[t[:, 0]]
    det = a[:, 1] * b[:, 0] - a[:, 0] * b[:, 1]
    require(det.min() > 1.0e-7, "inverted chart in local step")
    return np.column_stack((-b[:, 1] / det, -b[:, 0] / det, a[:, 1] / det, a[:, 0] / det, 0.5 * det))


class LocalPatch:
    def __init__(self, lib, t, flat, y, normal, fn, locked, frames, stiffness):
        require(t.shape == flat.shape and t.ndim == 2 and t.shape[1] == 3, "triangle array")
        require(t.dtype.kind in "iu" and flat.dtype.kind in "iu" and len(t) > 0, "non-integral index")
        require(
            t.min() >= 0 and t.max() < len(y) and flat.min() >= 0 and max(len(y), flat.max()) < 2**31,
            "index range",
        )
        require(normal.shape == y.shape == (len(y), 3) and fn.shape == (len(t), 3), "normal shape")
        require(frames.shape == (len(y), 4) and locked.shape == (len(y),), "local frame shape")
        require(
            len(stiffness) == 2 and min(stiffness) > 0 and np.isfinite(stiffness).all(), "material"
        )
        require(
            all(np.isfinite(q).all() for q in [y, normal, fn, frames]), "nonfinite local constraint"
        )
        self.lib = lib
        self.lib.evolve.argtypes = [ct.POINTER(Data), ct.c_int]
        self.lib.evolve.restype = None
        self.lib.pullback.argtypes = [ct.POINTER(Data), ct.c_int, ct.c_void_p, ct.c_void_p]
        self.lib.pullback.restype = None
        self.pieces = [np.ascontiguousarray(v, np.int32) for v in (t, flat)]
        self.fixed = [np.ascontiguousarray(v, np.float64) for v in (y, normal, fn)]
        self.frames = np.ascontiguousarray(frames, np.float64)
        self.locked = np.asarray(locked, bool)
        self.stiffness = stiffness
        self.n = len(y)
        self.t, self.flat = self.pieces

    def contact_frame(self, q, z, backing, threshold):
        """Estimate one local support from the measured reaction at equilibrium.

        This is an approximation to the changing active set. Only the complete
        solve, which rebuilds its collision planes, can accept a paper update.
        """
        f = self.forward(q, z, backing, 1, return_residual=True)
        y, n, _ = self.fixed
        tangent = f - n * (f * n).sum(1)[:, None]
        active = (np.linalg.norm(tangent, axis=1) > threshold) & ~self.locked
        self.frames.fill(0.0)
        d = f[active] / np.linalg.norm(f[active], axis=1)[:, None]
        self.frames[active, :3] = d
        self.frames[active, 3] = (d * (z[active] - y[active])).sum(1)
        return int(active.sum())

    def forward(self, q, z, backing, steps, *, return_residual=False):
        require(q.ndim == 2 and q.shape[1] == 2 and self.flat.max() < len(q), "paper range")
        require(
            isinstance(steps, int)
            and steps > 0
            and steps * self.n < 2**31
            and np.isfinite(backing)
            and backing >= 0
            and z.shape == (self.n, 3)
            and np.isfinite(z).all()
            and np.isfinite(q).all(),
            "initial state",
        )
        kx, ky = self.stiffness
        k0 = kx * 1.2 + 750 * 0.68 + 2 * 25 * ky / 290
        options = np.array(
            [kx, ky, 0.035, 0.28, 750.0, 25 * ky / 290, backing, backing, 0.46, 0.88, k0], np.float64
        )
        rest = metric(q, self.flat)
        g = rest[:, :4].reshape(-1, 2, 2)
        g = np.concatenate([-g.sum(1, keepdims=True), g], 1)
        K = np.bincount(self.t.ravel(), ((g**2).sum(2) * rest[:, 4, None]).ravel(), minlength=self.n)
        mass = np.bincount(self.t.ravel(), np.repeat(rest[:, 4] / 3, 3), minlength=self.n)
        require(min(mass) > 0, "unused local vertex")
        diagonal = K * k0 + backing * mass
        diagonal[self.locked] = np.inf
        states = np.empty((steps + 1, self.n, 3))
        states[0] = z
        force = np.empty((steps, self.n, 3))
        active = np.empty((steps, self.n), np.uint16)
        arrays = [
            *self.pieces,
            *self.fixed,
            rest,
            diagonal,
            mass,
            options,
            self.frames,
            states,
            force,
            active,
        ]
        require(all(p.flags.c_contiguous for p in arrays), "non-contiguous local array")
        storage = Data(len(self.t), self.n, *(p.ctypes.data for p in arrays))
        self.lib.evolve(ct.byref(storage), steps)
        require(np.isfinite(states[-1]).all(), "divergent local relaxation")
        if return_residual:
            return force[0]

        def adjoint(terminal):
            require(terminal.shape == z.shape, "wrong force shape")
            v = np.ascontiguousarray(terminal, np.float64)
            result = np.zeros(q.shape, np.float64)
            # Keep alive every array whose address the C++ kernel reads.
            self.lib.pullback(ct.byref(storage), steps, v.ctypes.data, result.ctypes.data)
            require(len(arrays) == 13 and np.isfinite(result).all(), "nonfinite derivative")
            return result

        return states[-1], adjoint

"""Prepare a smooth net for independent re-sewing and equilibrium correction.

Jointly estimate the 2D material coordinates and a *temporary* 3D surface.
Use an actual backed trial to initialize the 3D field, then discard the
predicted field. Only the 2D candidate is kept. No screen in this module
can replace the subsequent WebGPU trials with and without support.
"""

import argparse
import ctypes as ct
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from accept import write
from bands import Bands, Margins
from calibration import Conditions, Paper, feed_cost, regularizer
from equilibrium import Outline, Settings
from optimize import minim
from positive import positive_factor
from relief import constraints, jacobian
from rim import FairRim
from tape import Tape
from verify import build_native, dot, norm, normal, require

# Iterations, contour cost, peak cost, feed cost, feed onset, stretch onset.
# These are search weights, independent of the thresholds in verify.py.
SCHEDULE = [
    (130, 47, 90, 380, 0.090, 1.34),
    (175, 152, 126, 730, 0.090, 1.35),
    (175, 422, 263, 1350, 0.080, 1.34),
    (165, 1350, 387, 2300, 0.079, 1.34),
]


def build_form(folder):
    output = Path(folder) / "form.so"
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-march=native",
            "-shared",
            "-fPIC",
            str(Path(__file__).with_name("form.cpp")),
            "-o",
            str(output),
        ],
        check=True,
    )
    func = ct.CDLL(str(output.resolve())).energy
    func.argtypes = [ct.c_int] + 9 * [ct.c_void_p] + [ct.c_double] * 3
    func.restype = ct.c_double
    return func


def surface_energy(func, paper, z):
    """Return a closure over the initialized surface normals and fixed weights."""
    require(z.ndim == 2 and z.shape[1] == 3 and np.isfinite(z).all(), "bad surface")
    for idx, size in ((paper.tri, len(paper.xy)), (paper.surface, len(z))):
        require(
            idx.shape == paper.tri.shape
            and idx.shape[1] == 3
            and idx.dtype.kind in "iu"
            and 0 <= idx.min() <= idx.max() < size < 2**31,
            "bad triangle indices",
        )
    _, area = jacobian(paper.xy, paper.tri)
    t = np.ascontiguousarray(paper.tri, np.int32)
    u = np.ascontiguousarray(paper.surface, np.int32)
    d = z[u[:, 1:]] - z[u[:, :1]]
    n = -normal(np.cross(d[:, 0], d[:, 1]))
    require(np.isfinite(n).all() and (norm(n) > 0.99).all(), "invalid initial normal")
    weights = np.ascontiguousarray(area, np.float64)
    normals = np.ascontiguousarray(n, np.float64)

    def energy(q, x, goal, peak, strength):
        require(q.shape == paper.xy.shape and x.shape == z.shape, "wrong surface shape")
        q = np.ascontiguousarray(q, np.float64)
        x = np.ascontiguousarray(x, np.float64)
        stat = np.array([0.0, np.inf, np.inf])
        dq = np.zeros_like(q)
        dx = np.zeros_like(x)
        args = [t, u, weights, normals, q, x, dq, dx, stat]
        value = func(len(t), *(a.ctypes.data for a in args), goal, peak, strength)
        return value, dq, dx, stat

    return energy


def propose(p, data, func, out, name):
    x = data.poses[0].copy()
    n = data.body.project(data.rest)[1]
    t, l, surf = p.tri, p.links, p.surface
    raw, base = data.reference, p.xy
    g, a = jacobian(base, t)
    m = np.bincount(surf.ravel(), np.repeat(a / 3.0, 3))
    hx = sp.coo_matrix(
        (
            (g @ g.transpose(0, 2, 1) * a[:, None, None]).ravel(),
            (surf.repeat(3, 1).ravel(), np.tile(surf, (1, 3)).ravel()),
        ),
        shape=(len(x), len(x)),
    ).tocsr()
    H, k = regularizer(base, t, l, np.arange(len(base)), 200.0, 1.5)
    H = H * 0.35
    cfg = Settings(
        outline_goal=44.0,
        outline_weight=0.022,
        outline_peak=9.0,
        band_mean=460.0,
        band_low=1.06,
        band_target=1.092,
        band_high=1.14,
        tape_weight=3300.0,
        tape_low=1.035,
        tape_high=1.147,
    )
    rim = FairRim(p, raw, 14, 0.012)
    mgn = Margins(p, 1.8)
    ref = Outline(p, raw)
    surface = surface_energy(func, p, x)
    tape = Tape(data.body, x, p)
    bands = Bands(data.body, p, x, cfg)
    scale = norm(base[l[:, :, 1]] - base[l[:, :, 0]]).sum(1)
    cut = base.size
    bar = 2200.0
    # Reuse the surface metric; update the net metric between continuation steps.
    T = sp.kron(hx * 15.0 + sp.diags(m * 0.1), sp.eye(3), format="csr")
    row = np.arange(x.size) // 3
    A = sp.csr_matrix((n.ravel(), (row, np.arange(x.size))), shape=(len(x), x.size))
    solveX = positive_factor(T + A.T @ sp.diags(0.22 * m) @ A)
    losses = []

    def launch(w, counts, rimwt, peak, rep, feed, through):
        q0 = base + w[:cut].reshape(-1, 2)
        v = q0[l[:, :, 1]] - q0[l[:, :, 0]]
        directions = normal(v) * np.array([1.0, -1.0])[None, :, None]
        op = constraints(
            l.reshape(-1, 4), np.stack([-directions, directions], 2).reshape(-1, 4, 2), len(base)
        )
        grade = op.T @ op
        Hg = (
            H
            + 18 * k
            + rim.metric(q0) * rimwt
            + grade * (0.22 * rep)
            + mgn.metric(bar)
            + bands.metric(q0, cfg)
        )
        Hg += sp.diags(np.repeat(np.bincount(t.ravel(), np.repeat(a / 3, 3)) * 0.003, 2))
        solveQ = positive_factor(Hg)

        def solve(z):
            return np.r_[solveQ(z[:cut]), solveX(z[cut:])]

        def cost(w):
            dp = w[:cut].reshape(-1, 2)
            dz = w[cut:].reshape(-1, 3)
            q = base + dp
            z = x + dz
            val, dq, dx, _ = surface(q, z, through, peak, 2.0)
            if not np.isfinite(val):
                return np.inf, np.zeros_like(w)
            H1 = (H @ w[:cut]).reshape(-1, 2)
            val += 0.5 * H1.ravel() @ dp.ravel()
            dq += H1
            # Sliding is cheaper than normal motion. Keep the prediction near
            # the existing registration, without fixing a particular seam.
            axial = dot(dz, n)
            size = norm(z - data.rest)
            tr = np.maximum(size - 11.75, 0.0)
            f1, f2, f3 = 0.004 * m, 0.44 * m, 1.7 * m
            val += 0.5 * (f1 @ dot(dz, dz) + f2 @ (axial**2) + f3 @ (tr**2))
            dx += (
                dz * f1[:, None]
                + n * (f2 * axial)[:, None]
                + (z - data.rest) * (f3 * tr / np.maximum(size, 1.0e-6))[:, None]
            )
            loss, grad = rim.cost(q)
            val += loss * rimwt
            dq += grad * rimwt
            loss, grad = ref.evaluate(dp, cfg)
            val += loss
            dq += grad
            loss, grad = feed_cost(q, p.links, scale, rep, feed)
            val += loss
            dq += grad
            loss, grad = mgn.cost(w[:cut], bar)
            val += loss
            dq += grad.reshape(-1, 2)
            loss, grad = bands.fit(q, cfg)
            val += loss
            dq += grad
            loss, gg, dd = tape.eval(dz, dp, cfg)
            val += loss
            dq += dd
            dx += gg
            return val, np.r_[dq.ravel(), dx.ravel()]

        start = cost(w)[0]
        answer, final = minim(cost, w, solve, counts, tol=0.00001, maxmem=28, verbose=True)
        require(np.isfinite(final) and final <= start, "joint prediction failed")
        losses.append(dict(initial=float(start), final=float(final)))
        return answer

    w = np.zeros(x.size + base.size)
    for args in SCHEDULE:
        w = launch(w, *args)
    q = base + w[:cut].reshape(-1, 2)
    meta = dict(calibration="joint-fairing", schedule=SCHEDULE, losses=losses, trials=data.files)
    path = p.store(out, q, meta, name)
    write(
        out / "contour.json",
        dict(
            reference=rim.summary(raw), before=rim.summary(base), after=rim.summary(Paper(path).xy)
        ),
    )
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("trials", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        paper = Paper(args.source)
        trials = Conditions(args.trials, paper, build_native(tmp))
        propose(paper, trials, build_form(tmp), args.out, args.name)

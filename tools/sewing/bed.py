"""Two-disc flat-lay experiment with gravity, bending and unilateral contact.

The fixed-back state supplies a starting pose only. Both layers lift
and slide in the mobile problem. Positive projected orientation, one
simple rim and separation over every face intersection exclude crossing.
The prescribed fold and vertical graph assumption exclude piled folds.
This is a sensitivity experiment, not a free drape reconstruction.
"""

import ctypes as c
from dataclasses import dataclass
from pathlib import Path
import subprocess

import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import factorized

from layout import material, root, simple_boundary
from optimize import minim
from verify import require, norm, near


@dataclass(frozen=True)
class Parameters:
    gsm: float = 180.0
    bending: float = 2.5  # mN mm = micro N m
    gravity: float = 9.80665
    floor: float = 0.001  # mm, numerical separation only at free vertices


def library(tmp):
    lib = Path(tmp) / "table.so"
    subprocess.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            "-fPIC",
            "-shared",
            root / "bed.cpp",
            root / "layout.cpp",
            root / "layer_contact.cpp",
            "-o",
            lib,
        ],
        check=True,
    )
    obj = c.CDLL(str(lib))
    i, p, d = c.c_int, c.c_void_p, c.c_double
    obj.onTable.argtypes = [i, *([p] * 6), d, d, i, p, p, p]
    obj.onTable.restype = d
    obj.outlineBarrier.argtypes = [i, p, p, p]
    obj.outlineBarrier.restype = d
    obj.overlayContact.argtypes = [i, p, p, p, p, d, p, p, i, i, i, p, p, d, d, d, d, p, p]
    obj.overlayContact.restype = d
    obj.radialWitnesses.argtypes = [i, p, p, p, p, d]
    obj.radialWitnesses.restype = i
    obj.liftDiscs.argtypes = [i, i, p, p, p, p, p, d]
    obj.liftDiscs.restype = i
    return obj


def stiffness(t, uv, s, area, D):
    """Same-side crease weights D times edge length / dual width."""
    edge = np.stack((t, np.roll(t, -1, axis=1)), axis=-1).reshape(-1, 2)
    a, b = np.sort(edge, axis=1).T
    h, k = np.lexsort((b, a)).reshape(-1, 2).T
    require(np.array_equal(edge[h], edge[k, ::-1]), "orientation of crease twin")
    keep = s[h // 3] == s[k // 3]
    h, k = h[keep], k[keep]
    sizes = norm(uv - np.roll(uv, -1, axis=1)).ravel()
    length = 0.5 * (sizes[h] + sizes[k])
    width = (2.0 / 3.0) * (area[h // 3] / sizes[h] + area[k // 3] / sizes[k])
    pairs = np.c_[h // 3, k // 3].astype(np.int32)
    return np.ascontiguousarray(pairs), np.ascontiguousarray(D * length / width)


class FlatLay:
    def __init__(self, d, law, config, lib):
        self.lib = lib
        self.config = config
        require(
            all(
                np.isfinite(f) and f > 0
                for f in (*law, config.gsm, config.bending, config.gravity, config.floor)
            ),
            "non-positive fabric parameter",
        )
        self.law = tuple(law)
        self.x0 = d["x"].astype(float)
        self.t = t = np.ascontiguousarray(d["T"], dtype=np.int32)
        self.s = s = np.ascontiguousarray(d["s"], dtype=float)
        self.rim = np.ascontiguousarray(d["b"], dtype=np.int32)
        self.front = np.unique(t[s > 0])
        self.back = np.unique(t[s < 0])
        require(
            np.array_equal(np.intersect1d(self.front, self.back), np.sort(self.rim)),
            "different discs",
        )
        self.free = free = np.setdiff1d(self.front, self.rim)
        require(np.isin(t[s > 0], free).any(1).all(), "front triangle with no interior vertex")
        uv = d["U"].astype(float)
        area, g = material(uv.reshape(-1, 2), np.arange(t.size).reshape(-1, 3))
        self.g = np.ascontiguousarray(g)
        self.area = np.ascontiguousarray(area)
        self.hinges, self.k = stiffness(t, uv, s, area, config.bending)
        self.mass = mass = np.bincount(t.ravel(), np.repeat(area / 3, 3), minlength=len(self.x0))
        require(len(mass) == len(self.x0) and np.all(mass > 0), "material area allocation")
        # g/m² maps to mN/mm² after multiplication by g and 1e-6.
        self.load = mass * config.gsm * config.gravity * 1.0e-6
        self.stats = np.zeros(3)
        self.calls = 0
        self.pins = np.zeros(len(self.x0))
        self.fixture = None
        rows, cols = np.repeat(t, 3, axis=1), np.tile(t, (1, 3))
        self.L = sp.coo_matrix(
            ((g @ g.transpose(0, 2, 1) * area[:, None, None]).ravel(), (rows.ravel(), cols.ravel())),
            shape=(len(mass), len(mass)),
        ).tocsc()

    def membrane(self, z):
        require(
            z.dtype == np.float64 and z.flags.c_contiguous and z.shape == (len(self.mass), 3),
            "invalid table coordinates",
        )
        grad = np.zeros_like(z)
        val = self.lib.onTable(
            len(self.t),
            *[v.ctypes.data for v in (self.t, self.g, self.area, self.s, z, grad)],
            *self.law,
            len(self.k),
            self.hinges.ctypes.data,
            self.k.ctypes.data,
            self.stats.ctypes.data,
        )
        return val, grad

    def objective(self, z):
        value, g = self.membrane(z)
        if not np.isfinite(value):
            return np.inf, g, {}
        x = np.ascontiguousarray(z[:, :2])
        barrier = np.zeros_like(x)
        rim = 275.0 * self.lib.outlineBarrier(
            len(self.rim), self.rim.ctypes.data, x.ctypes.data, barrier.ctypes.data
        )
        if not np.isfinite(rim):
            return np.inf, g, {}
        g[:, :2] += 275.0 * barrier
        gravity = self.load @ z[:, 2]
        g[:, 2] += self.load
        d = x - self.x0
        f = self.pins[:, None] * d
        anchor = 0.5 * float(np.sum(f * d))
        g[:, :2] += f
        metrics = dict(
            membrane=self.stats[0],
            bending=self.stats[1],
            projectedOrientation=self.stats[2],
            outlineGuard=rim,
            gravity=gravity,
            planarGuide=anchor,
        )
        if self.fixture is not None:
            work, derivative = self.fixture.energy(z)
            metrics["directionalGuide"] = work
            value += work
            g += derivative
        return value + rim + gravity + anchor, g, metrics

    def coordinates(self, u):
        z = u.copy()
        h = u[self.free, 2]
        smooth = np.hypot(h, 0.3)
        z[:, 2] = 0.0
        z[self.free, 2] = smooth - 0.3 + self.config.floor
        return z, h / smooth

    def cost(self, u):
        self.calls += 1
        z, slope = self.coordinates(u)
        value, grad, _ = self.objective(z)
        grad[self.back, 2] = 0.0
        grad[self.free, 2] *= slope
        return value, grad

    def solver(self, distance):
        k = 0.5 * sum(self.law)
        self.pins = self.mass * (k / distance**2) if distance > 0 else np.zeros_like(self.mass)
        # The final problem has no horizontal tethers. A small mass shift
        # in the preconditioner avoids the translational nullspace, but
        # adds no forces to the specimen.
        H = k * self.L + sp.diags(self.pins + self.mass * (k / 1800**2))
        Z = 0.11 * k * self.L + sp.diags(self.mass * 0.018)
        solve = factorized(H.tocsc())
        rise = factorized(Z[self.free, :][:, self.free].tocsc())

        def precondition(g):
            ans = np.zeros_like(g)
            ans[:, :2] = solve(g[:, :2])
            ans[self.free, 2] = rise(g[self.free, 2])
            return ans

        return precondition

    def seed(self, phase=0.0):
        # Planar states can remain stationary at a buckling instability.
        # Introduce the same small deterministic seeds on both garments.
        x, y = self.x0.T
        waves = (
            0.36 * np.cos(x / 7.5 + phase)
            + 0.42 * np.sin(y / 11.0 - phase)
            + 0.22 * np.cos((x + y) / 4.5 + phase)
        )
        u = np.c_[self.x0, 0.6 * waves]
        u[self.back, 2] = 0.0
        return u

    def solve(self, phase=0.0, schedule=((430, 350), (1100, 420), (0, 700))):
        u = self.seed(phase)
        history = []
        for distance, steps in schedule:
            solve = self.solver(distance)
            iteration = self.calls
            before, _ = self.cost(u)
            require(np.isfinite(before), "table start is not injective")
            u, after = minim(self.cost, u, solve, steps, maxmem=25)
            z, _ = self.coordinates(u)
            end, g = self.cost(u)
            near(end, after, "moved table state", 1.0e-5)
            require(
                end <= before and not simple_boundary(z[self.rim, :2]), "table relaxation diverged"
            )
            row = dict(
                guideMm=distance,
                calls=self.calls - iteration,
                initialMilliNmm=float(before),
                energyMilliNmm=float(end),
                peakHeightMm=float(z[:, 2].max()),
                gradientMax=float(norm(g).max()),
            )
            history.append(row)
            print(row, flush=True)
        return z, history


@dataclass(frozen=True)
class MobileParameters(Parameters):
    # Soft support targets are numerical assumptions in mm. The reverse
    # layer may lift and slide. There is no downward table constraint.
    layer_gap: float = 0.45
    ground: float = 0.24
    contact: float = 2.5  # kPa/mm
    # Numerical minimum vertical clearance as a fraction of the offset.
    # Both offsets still taper to zero on the shared fold.
    minimum_fraction: float = 0.25
    radial_strength: float = 12.0  # mN mm per interacting face pair
    radial_reach: float = 0.6  # fraction of local target thickness
    witness_radius: float = 0.016  # mm, smooth near ties in contact force only


class MobileLay(FlatLay):
    def __init__(self, d, law, config, lib):
        super().__init__(d, law, config, lib)
        require(
            0 <= config.minimum_fraction < 0.8
            and min(config.ground, config.layer_gap, config.contact) > 0.0
            and 0 <= config.radial_strength < np.inf
            and 0.0 < config.radial_reach <= 1.0
            and 0.0 <= config.witness_radius < config.layer_gap,
            "invalid layer contact setting",
        )
        self.thickness = np.full(len(self.x0), 0.5 * config.layer_gap)
        self.thickness[self.rim] = 0.0
        use = self.s < 0
        self.bottom = np.bincount(
            self.t[use].ravel(), np.repeat(self.area[use] / 3, 3), minlength=len(self.x0)
        )
        self.cover = np.zeros(13)

    def contact(self, z, full=False, strict=True, rows=None, corrections=None):
        require(
            z.shape == (len(self.mass), 3) and z.flags.c_contiguous and z.dtype == np.float64,
            "layer coordinates",
        )
        g = np.zeros_like(z)
        self.cover[:] = np.nan
        capacity, ids, J = (
            (0, None, None)
            if rows is None
            else (len(rows[0]), rows[0].ctypes.data, rows[1].ctypes.data)
        )
        val = self.lib.overlayContact(
            len(self.t),
            *[q.ctypes.data for q in (self.t, self.s, z, self.thickness)],
            self.config.contact,
            g.ctypes.data,
            self.cover.ctypes.data,
            int(full),
            int(strict),
            capacity,
            ids,
            J,
            self.config.minimum_fraction,
            self.config.radial_strength,
            self.config.radial_reach,
            self.config.witness_radius,
            *([p.ctypes.data for p in corrections] if corrections is not None else [None, None]),
        )
        return val, g

    def tangent(self, z, strict=True, *, exact=False):
        capacity = 4 * len(self.t)
        while True:
            ids = np.empty((capacity, 6), dtype=np.int32)
            jac = np.empty((capacity, 18))
            extra = (np.zeros((len(self.t), 9, 9)), np.zeros((capacity, 6))) if exact else None
            val, _ = self.contact(z, strict=strict, rows=(ids, jac), corrections=extra)
            require(np.isfinite(val), "cannot linearize an infeasible contact")
            count = int(self.cover[8])
            if count <= capacity:
                break
            capacity = count
        indices = (3 * ids[:count, :, None] + np.arange(3, dtype=np.int32)).ravel()
        rows = sp.csr_matrix(
            (jac[:count].ravel(), indices, np.arange(count + 1, dtype=np.int32) * 18),
            shape=(count, z.size),
        )
        if not exact:
            return rows
        hess, neg = extra
        H = rows.T @ rows
        engaged = np.flatnonzero(np.any(neg[:count], axis=1))
        K = sp.csr_matrix(
            (
                neg[engaged].ravel(),
                ids[engaged].ravel(),
                np.arange(len(engaged) + 1, dtype=np.int32) * 6,
            ),
            shape=(len(engaged), len(z)),
        )
        H -= sp.kron(K.T @ K, sp.eye(3), format="csr")
        hit = np.flatnonzero(np.any(hess, axis=(1, 2)))
        vertices = (self.t[hit, :, None] * 3 + np.arange(3)).reshape(-1, 9)

        def flatten(a):
            return np.broadcast_to(a, (len(hit), 9, 9)).ravel()

        return (
            H
            + sp.coo_matrix(
                (hess[hit].ravel(), (flatten(vertices[:, :, None]), flatten(vertices[:, None, :]))),
                shape=H.shape,
            ).tocsr()
        )

    def support(self, z):
        height = z[:, 2]
        force = np.zeros_like(self.mass)
        level = self.config.ground
        k = self.config.contact
        core = level * self.config.minimum_fraction
        if np.min(height) < core + (level - core) / 4096.0:
            return np.inf, force
        work = 0.0
        for _ in range(12):
            if height.min() >= level:
                break
            delta = np.minimum(0.0, height - level)
            f = k * self.bottom * delta
            force += f
            work += 0.5 * f @ delta
            level = core + 0.5 * (level - core)
            k *= 32.0
        return work, force

    def objective(self, z):
        ground, force = self.support(z)
        if not np.isfinite(ground):
            return ground, np.zeros_like(z), {}
        val, g, components = super().objective(z)
        if not np.isfinite(val):
            return val, g, {}
        layer, gradient = self.contact(z)
        components.update(ground=ground, between=layer)
        g += gradient
        g[:, 2] += force
        return val + ground + layer, g, components

    def cost(self, z):
        self.calls += 1
        value, g, _ = self.objective(z)
        return value, g

    def solver(self, distance=0, vertical=0.25):
        k = 0.5 * sum(self.law)
        self.pins = self.mass * (k / distance**2) if distance > 0 else np.zeros_like(self.mass)
        pre = sp.diags(self.mass * (k / 1800**2))
        H = (k * self.L + sp.diags(self.pins) + pre).tocsc()
        Z = (vertical * k * self.L + sp.diags(self.mass * self.config.contact * 0.4)).tocsc()
        solve = factorized(H)
        rise = factorized(Z)

        def precondition(g):
            ans = np.empty_like(g)
            ans[:, :2] = solve(g[:, :2])
            ans[:, 2] = rise(g[:, 2])
            return ans

        return precondition

    def elevate(self, y):
        # Lift each layer by its own nodal offset from the common rim.
        # This gives gap >= target even where an upper sliver overlaps
        # a wide back triangle. A single offset applied only to the top
        # can start arbitrarily close to an interlayer intersection.
        z = y.copy()
        z[:, 2] += self.config.ground + 0.5 * self.config.layer_gap - self.thickness
        z[self.free, 2] += 2.0 * self.thickness[self.free]
        return z

    def lift(self, y, fraction=0.85):
        """Compute a feasible seed. This is not a post-solve repair."""
        from bed_check import height_constraints

        ids, A, b = height_constraints(
            y, self.t, self.s, self.thickness, self.back, self.config.ground
        )
        ids = np.ascontiguousarray(ids, dtype=np.int32)
        A = np.ascontiguousarray(A, dtype=np.float64)
        b = np.ascontiguousarray(fraction * b, dtype=np.float64)
        require(
            0.0 < fraction < 1.0 and fraction > self.config.minimum_fraction, "invalid lift fraction"
        )
        h = y[:, 2].copy()
        used = self.lib.liftDiscs(
            len(A), 1000, *[x.ctypes.data for x in (ids, A, b, self.mass, h)], 1.0e-9
        )
        z = y.copy()
        z[:, 2] = h
        # A positive margin is enough for the initial state. Rare nearly
        # parallel constraints may need a convex blend toward a flat seed.
        slack = np.sum(A * h[ids], axis=1)
        select = b > 1.0e-9
        ratio = (slack[select] / b[select]).min()
        if ratio < 0.95:
            alpha = (0.95 - ratio) / (1.0 / fraction - ratio)
            template = y.copy()
            template[:, 2] = 0.0
            z[:, 2] = (1.0 - alpha) * h + alpha * self.elevate(template)[:, 2]
        require(np.isfinite(self.objective(z)[0]), "cannot construct a feasible start")
        return z, used

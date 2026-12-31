"""Independent post-weld release with gravity and moving unilateral contact.

Do not use the placement normals, solver forces or artwork to hold the
fabric. The shell may slide over the mandrel. No seating of the user,
soft tissue, fasteners, gait or manufacturing approval are implied.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from bed import stiffness
from bed_tangent import elastic_response
from bed_solve import regularizer, positive_solve
from layout import material
from motion import sweep
from shell_forces import Force
from verify import index, norm, require, xyz


@dataclass(frozen=True)
class Options:
    gsm: float = 180.0
    gravity: float = 9.80665
    bend: float = 2.5
    bodyMm: float = 0.32
    clothMm: float = 0.52
    barrier: float = 6.0
    smoothMm: float = 0.0004


class Secants:
    """Limited-memory inverse updates around a fresh positive shell metric.

    The contact set changes whenever material slides past a skin edge.
    Never use this approximation to decide equilibrium or local stability.
    A new barrier or a failed descent invalidates the previous secants.
    """

    def __init__(self, count):
        self.history = deque(maxlen=count)

    def observe(self, s, y):
        product = float(np.vdot(s, y))
        if product > 1.0e-7 * np.linalg.norm(s) * np.linalg.norm(y):
            self.history.append((s, y, 1.0 / product))

    def solve(self, H, g):
        q = g.copy()
        factors = []
        for s, y, w in reversed(self.history):
            a = w * float(np.vdot(s, q))
            factors.append(a)
            q -= a * y
        h = positive_solve(H, q)
        for s, y, w in self.history:
            h += (factors.pop() - w * float(np.vdot(y, h))) * s
        return h


class Trial:
    """Units are mm, mN, mN mm, g/m², mm² and N/m. No fixed cloth vertices."""

    def __init__(self, trial, lib, options=Options()):
        self.config = opt = options
        self.lib = lib
        self.s = None
        self.law = trial["report"]["materialNPerM"]
        self.initial = xyz(trial["closed"], "xyz")
        self.t = np.ascontiguousarray(index(trial["closed"]), np.int32)
        p = trial["paper"]
        self.uv = uv = np.asarray(p["xy"], float).reshape(-1, 2)
        self.flat = flat = index(p)
        self.area, g = material(uv, flat)
        self.g = np.ascontiguousarray(g)
        self.hinges, self.k = stiffness(self.t, uv[flat], np.ones(len(flat)), self.area, opt.bend)
        self.mass = np.bincount(
            self.t.ravel(), np.repeat(self.area / 3, 3), minlength=len(self.initial)
        )
        require(self.mass.min() > 0.0 and self.area.min() > 0.0, "empty element")
        self.load = self.mass * opt.gsm * opt.gravity * 1.0e-6
        body = trial["contact"]
        self.mandrel = xyz(body, "bodyXYZ"), index(body, "bodyIndex")
        self.contact = Force(lib, self.mandrel, self.t, self.area, features=True)
        self.ax = np.arange(len(self.initial))
        t = self.t
        self.L = sp.coo_matrix(
            (
                (g @ g.transpose(0, 2, 1) * self.area[:, None, None]).ravel(),
                (np.repeat(t, 3, axis=1).ravel(), np.tile(t, (1, 3)).ravel()),
            ),
            shape=(len(self.mass), len(self.mass)),
        ).tocsc()
        self.R = regularizer(self)
        self.reference = np.mean(self.initial[:, 1])
        self.eps = opt.smoothMm
        self.gravityForce = np.linalg.norm(self.load)
        self.calls = 0
        self.start_residual = np.inf

    def elastic(self, z):
        require(
            z.dtype == np.float64 and z.flags.c_contiguous and z.shape == self.initial.shape,
            "coordinate storage",
        )
        grad = np.zeros_like(z)
        terms = np.zeros(3)
        value = self.lib.onTable(
            len(self.t),
            self.t.ctypes.data,
            self.g.ctypes.data,
            self.area.ctypes.data,
            None,
            z.ctypes.data,
            grad.ctypes.data,
            *self.law,
            len(self.k),
            self.hinges.ctypes.data,
            self.k.ctypes.data,
            terms.ctypes.data,
        )
        return value, grad, terms

    def ev(self, z, *, hessian=False, exact=True):
        self.calls += 1
        value, g, parts = self.elastic(z)
        if not np.isfinite(value):
            return np.inf, g, {}, None
        c = self.config
        parameters = (c.bodyMm, c.clothMm, c.barrier, self.eps)
        stats, contact, H = self.contact.query(z, parameters, hessian, exact)
        gravity = self.load @ (z[:, 1] - self.reference)
        value += gravity + stats[:, 1].sum()
        if not np.isfinite(value):
            return np.inf, g, {}, None
        cloth = g + contact[1]
        cloth[:, 1] += self.load
        total = cloth + contact[0]
        relative = np.linalg.norm(total)
        denominator = np.linalg.norm(cloth)
        require(denominator > 0, "empty forces")
        r = dict(
            energy=float(value),
            components=[float(v) for v in [*parts, gravity, *stats[:, 1]]],
            relativeToWeight=float(relative / self.gravityForce),
            relativeToCloth=float(relative / denominator),
            forceError=float(norm(total.sum(0)) / self.load.sum()),
            forceMaxMilliN=float(norm(total).max()),
            bodyGapCapped=float(stats[0, 0]),
            bodyPairs=int(stats[0, 4]),
            bodyN=float(stats[0, 2] / 1000),
            selfGapCapped=float(stats[1, 0]),
            selfPairs=int(stats[1, 4]),
            selfN=float(stats[1, 2] / 1000),
            motionMm=float(norm(z - self.initial).max()),
            smooth=self.eps,
            smoothDistanceMinMm=float(min(stats[:, 5])),
        )
        if hessian:
            H += elastic_response(self, z, exact=exact)
        return value, total, r, H

    def advance(self, z, sigma, exact, guard, model=None):
        val, g, info, H = self.ev(z, hessian=True, exact=exact)
        require(np.isfinite(val), "nonfinite current state")
        for tries in range(13):
            try:
                matrix = H + sigma * self.R
                h = model.solve(matrix, g) if model is not None else positive_solve(matrix, g)
                break
            except ArithmeticError:
                sigma *= 2.5
                if sigma > 120.0:
                    return None
        else:
            return None
        descent = (g * h).sum()
        if not np.isfinite(descent) or descent <= 0.0:
            return None
        d2 = descent if not exact else h.ravel() @ (H @ h.ravel())
        m = norm(h).max()
        rate = min(1.0, 1.5 / m)
        sweeps = 0
        for _ in range(25):
            y = z - rate * h
            v, a, after, _ = self.ev(y)
            predicted = rate * descent - 0.5 * rate * rate * d2
            ratio = (val - v) / predicted
            # A local barrier can gain almost no energy yet contribute an
            # arbitrarily large derivative. Restrict the residual as well
            # as the descent ratio while the contact patch changes.
            if (
                np.isfinite(v)
                and predicted > 0
                and ratio > 0.08
                and after["relativeToWeight"]
                < min(
                    2.0 * info["relativeToWeight"],
                    max(info["relativeToWeight"], self.start_residual),
                )
            ):
                if guard is not None:
                    tests = sweep(
                        guard.lib, z, self.t, y, self.ax, guard, depth=16, counts_only=True
                    )
                    sweeps += 1
                    if any(u["unresolved"] for u in tests.values()):
                        rate *= 0.5
                        continue
                after.update(
                    shift=sigma,
                    curved=exact,
                    stageStep=rate,
                    ratio=float(ratio),
                    secants=0 if model is None else len(model.history),
                    displacementMm=float(rate * m),
                    factorizations=tries + 1,
                    energyDecrease=float(val - v),
                    motionChecks=sweeps,
                )
                if model is not None:
                    if rate < 0.08:
                        model.history.clear()
                    elif rate >= 0.25:
                        model.observe(y - z, a - g)
                return y, after
            rate *= 0.5
        return None

    def relax(self, z, steps=420, guard=None, callback=None, *, memory=0):
        # Prefer a fresh search metric as contact features change. Carrying
        # secants across new pairs can slow motion on the rest of the suit.
        # Keep memory updates opt-in for comparisons on smoother patches.
        opt = self.config
        params = [opt.bodyMm, opt.clothMm, 0.0, 0.0000001]
        gaps = self.contact.query(z, params)[0][:, 0]
        self.eps = float(min(opt.smoothMm, min(gaps) * 0.17))
        require(self.eps > 0.0, "initial contact has zero separation")
        val, _, stats, _ = self.ev(z)
        require(np.isfinite(val), "initial contact infeasible")
        trace = []
        self.start_residual = stats["relativeToWeight"]
        print("initial", val, stats["relativeToWeight"], gaps, self.eps, flush=True)
        shift = 0.09
        positive = 0.18
        fallback = 0
        model = Secants(memory)
        stage = 0
        for k in range(steps):
            # Re-establish equilibrium at the current regularization
            # before tightening the lower bound again. Increasing it at
            # every iteration can consume contact slack faster than the
            # descent direction can separate the surfaces.
            if self.eps < opt.smoothMm and stage >= 4 and stats["relativeToCloth"] < 0.08:
                # For any barycentric witness the two squared norms sum
                # to 2/3..2. Raising eps² by t consumes at most 4t/3 of
                # the squared slack to the barrier. Leave half the slack
                # even if the minimizer changes, and re-evaluate the state.
                slack = stats["smoothDistanceMinMm"] ** 2 - 2.0 * self.eps**2
                require(slack > 0.0, "closed contact barrier")
                self.eps = min((self.eps**2 + 0.375 * slack) ** 0.5, opt.smoothMm)
                model.history.clear()
                _, _, stats, _ = self.ev(z)
                require(stats, "invalid barrier continuation")
                stage = 0
            if (
                self.eps == opt.smoothMm
                and stats["relativeToWeight"] < 0.0002
                and stats["forceError"] < 0.0002
            ):
                break
            exact = stats["relativeToCloth"] < 0.007 and fallback == 0
            result = self.advance(z, shift, True, guard) if exact else None
            if result is None:
                fallback = max(0, fallback - 1)
                result = self.advance(z, positive, False, guard, model)
                if result is None:
                    model.history.clear()
                    for sigma in (1.5, 24.0, 384.0, 6144.0):
                        result = self.advance(z, sigma, False, guard)
                        if result is not None:
                            break
            require(result is not None, "shell line search stalled")
            z, stats = result
            stage += 1
            trace.append(stats)
            rate = stats["stageStep"]
            if stats["curved"]:
                model.history.clear()
                shift = stats["shift"]
                if rate > 0.52 and stats["ratio"] > 0.54:
                    shift = max(1.0e-8, shift * (0.38 if stats["factorizations"] == 1 else 0.8))
                elif rate < 0.13:
                    shift = min(1.0, shift * 1.6)
                if shift >= 0.65:
                    shift = 0.24
                    fallback = 4
            else:
                positive = stats["shift"]
                if rate > 0.35:
                    positive = max(0.00003, positive * 0.6)
                if rate < 0.18:
                    positive = min(1024.0, positive * (3.2 if rate < 0.075 else 1.8))
            if callback:
                callback(z, stats, k)
            if k < 8 or k % 5 == 4 or stats["relativeToWeight"] < 0.03:
                print(
                    k,
                    "C" if stats["curved"] else "P",
                    round(stats["energy"], 4),
                    "rel",
                    round(stats["relativeToWeight"], 6),
                    round(stats["relativeToCloth"], 7),
                    "gap",
                    round(stats["bodyGapCapped"], 5),
                    round(stats["selfGapCapped"], 4),
                    "slip",
                    round(stats["motionMm"], 4),
                    "step",
                    round(rate, 6),
                    "shift",
                    round(stats["shift"], 8),
                    "eps",
                    round(self.eps, 7),
                    flush=True,
                )
        return z, trace

"""Redistribute the 2D material around measured contours on a calibration body.

Take BOTH boundary conditions as input. Alternate a short differentiable local
membrane prediction with a fresh complete solve in the application (outside
this program). Keep the body registration, stitches, and original chart fixed.
No print template or approval can be produced by this command.
"""

import argparse
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import tempfile

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import factorized

from arcs import slice_cost
from calibration import Conditions, Paper, Patch, accumulate, regularizer, stretch, feed_cost
from optimize import minim
from relief import constraints, jacobian
from trajectory import compile_library
from verify import build_native, dot, norm, normal, require, section_segments


@dataclass(frozen=True)
class Schedule:
    # Geometry is in mm. The stiffness and objective coefficients below
    # guide the optimizer only. None is an acceptance threshold.
    radius: float = 220.0
    controls: float = 162.0
    reaction: float = 1.0
    steps: int = 110
    supported_steps: int = 110
    iterations: int = 45
    precondition: float = 2.45
    bend: float = 9.0
    regularizer: float = 0.78
    area: float = 17.0
    peak: float = 165.0
    limit: float = 1.365
    travel: float = 0.6
    leash: float = 8.8
    seam: float = 40.0
    feed: float = 0.071
    linear: float = 0.21
    bulk_target: float = 1.102
    sliding: float = 4860.0
    mean: float = 2130.0
    low: float = 1.053
    high: float = 1.136
    ring_target: float = 1.092


def schedules(wide, polish=False):
    if polish:
        return [
            Schedule(
                radius=432.0,
                controls=305.0,
                reaction=0.20,
                steps=138,
                supported_steps=92,
                iterations=30,
                precondition=3.0,
                regularizer=2.4,
                bend=10.0,
                area=9.0,
                peak=94.0,
                limit=1.37,
                travel=0.041,
                leash=10.75,
                seam=50.0,
                feed=0.088,
                linear=0.12,
                bulk_target=1.09,
                sliding=7460.0,
                mean=635.0,
                low=1.063,
                high=1.127,
                ring_target=1.091,
            )
        ]
    if wide:
        a = Schedule(
            radius=432.0,
            controls=305.0,
            reaction=0.20,
            steps=98,
            supported_steps=92,
            iterations=35,
            precondition=2.0,
            regularizer=2.0,
            area=7.0,
            peak=125.0,
            limit=1.375,
            travel=0.041,
            leash=11.2,
            seam=45.0,
            feed=0.088,
            linear=0.11,
            bulk_target=1.09,
            sliding=3980.0,
            mean=500.0,
            low=1.052,
            high=1.141,
            ring_target=1.091,
        )
        return [a, replace(a, steps=260, iterations=32, precondition=4.0, travel=0.06)]
    a = Schedule()
    return [
        a,
        replace(a, steps=254, supported_steps=254, iterations=32, precondition=3.4),
        replace(
            a,
            steps=460,
            supported_steps=460,
            iterations=30,
            precondition=6.3,
            area=15.0,
            leash=10.5,
            travel=0.25,
            sliding=5910.0,
            mean=2060.0,
            low=1.056,
            high=1.135,
        ),
    ]


def horizontal(F):
    """Horizontal stretch = area ratio / norm of material height gradient."""
    M = F @ F.transpose(0, 2, 1)
    v = F[:, :, 1]
    d = dot(v, v) + 1.0e-12
    r = np.sqrt(np.linalg.det(M) / d)
    H = np.linalg.solve(M, F)
    H[:, :, 1] -= v / d[:, None]
    return r, H * r[:, None, None], np.minimum(1, d / 0.8)


def torso_patch(lib, paper, data, settings):
    # Start at all vertices of all material triangles intersected by the
    # reference circumferences. Use geodesic distance to exclude the arms.
    source = np.unique(
        np.concatenate(
            [
                paper.surface[
                    section_segments(data.rest, paper.surface, paper.xy, paper.tri, level)[0]
                ].ravel()
                for level in data.levels
            ]
        )
    )
    return Patch(paper, data, lib, source, settings.radius, 2.0, settings.reaction)


class Distribution:
    def __init__(self, paper, data, patch, config):
        self.settings = config
        self.paper = paper
        self.data = data
        self.patch = patch
        self.flat = patch.cut
        self.t = t = patch.t
        q = paper.xy
        distance = patch.dist[paper.weld]
        self.active = ids = np.flatnonzero(distance < config.controls)
        columns = (2 * ids[:, None] + np.arange(2)).ravel()
        g, a = jacobian(q, self.flat)
        self.a = a
        self.mass = np.bincount(t.ravel(), np.repeat(a / 3, 3))
        R, K = regularizer(q, self.flat, paper.links, ids, 56.0, config.bend)
        self.H = config.regularizer * R
        self.links = links = paper.links[np.any(distance[paper.links] < config.controls, axis=(1, 2))]
        v = q[links[:, :, 1]] - q[links[:, :, 0]]
        self.scale = norm(v).sum(1)
        u = normal(v) * np.array([1.0, -1.0])[None, :, None]
        J = constraints(links.reshape(-1, 4), np.stack([-u, u], axis=2).reshape(-1, 4, 2), len(q))[
            :, columns
        ]
        # A fixed 25 mm band prevents optimizing only a thin line.
        F = g.transpose(0, 2, 1) @ patch.y[t]
        _, C, mask = horizontal(F)
        self.weights = a * np.exp(-0.5 * (patch.dist[patch.ids][t].mean(1) / 25.0) ** 2) * mask
        C4 = -(g @ C) @ F.transpose(0, 2, 1)
        L = constraints(self.flat, C4, len(q))[:, columns]
        pre = config.precondition
        matrix = self.H + config.seam * (J.T @ J)
        matrix += pre * (config.area * L.T @ diags(self.weights) @ L) + pre * K
        self.solve = factorized(matrix.tocsc())
        self.evaluations = 0

    def field(self, F, initial):
        s = self.settings
        sig, pk = stretch(F)
        excess = np.maximum(0, sig - (1.485 if initial else s.limit))
        w = s.peak * self.a * (0.10 if initial else 1.0)
        value = 0.5 * w @ (excess**2)
        grad = pk * (w * excess)[:, None, None]
        ratio, direction, _ = horizontal(F)
        r = ratio - np.clip(ratio, 1.049, 1.147)
        delta = ratio - s.bulk_target
        w = s.area * self.weights * (0.16 if initial else 1.0)
        value += w @ (0.5 * r * r + 0.5 * s.linear * delta**2)
        grad += direction * (w * (r + s.linear * delta))[:, None, None]
        return value, grad

    def cost(self, d):
        self.evaluations += 1
        s = self.settings
        q = self.paper.xy.copy()
        q[self.active] += d.reshape(-1, 2)
        try:
            g, _ = jacobian(q, self.flat)
        except ValueError:
            return np.inf, np.zeros_like(d)
        # Control excessive distortion even in the absence of load.
        A = g.transpose(0, 2, 1) @ self.paper.xy[self.flat]
        sigma, U = stretch(A)
        if sigma.max() > 2.1:
            return np.inf, np.zeros_like(d)
        r = self.H @ d
        cost = 0.5 * r @ d
        excess = np.maximum(0, sigma - 1.42)
        mult = 50.0 * self.a * excess
        cost += 0.5 * mult @ excess
        material = -((g @ U) @ A.transpose(0, 2, 1)) * mult[:, None, None]
        r += accumulate(self.flat, material, len(q))[self.active].ravel()
        val, total = feed_cost(q, self.links, self.scale, s.seam, s.feed)
        cost += val
        for state in [None, *self.patch.states]:
            if state is None:
                z = self.patch.y
            else:
                try:
                    z, pull = state.run(q, s.supported_steps if state.backing else s.steps)
                except ValueError:
                    return np.inf, np.zeros_like(d)
            F = g.transpose(0, 2, 1) @ z[self.t]
            value, D = self.field(F, state is None)
            grad = g @ D
            total += accumulate(self.flat, -grad @ F.transpose(0, 2, 1), len(q))
            if state is not None:
                movement = z - self.patch.y
                delta = np.maximum(0, norm(movement) - s.leash)
                value += 0.5 * s.travel * self.mass @ (delta**2)
                dz = accumulate(self.t, grad, len(z))
                dz += (
                    movement
                    * (delta * s.travel * self.mass / np.maximum(1.0e-10, norm(movement)))[:, None]
                )
                full = self.data.rest.copy()
                full[self.patch.ids] = z
                v, dx, dp = slice_cost(
                    full,
                    self.paper.surface,
                    q,
                    self.paper.tri,
                    self.data.levels,
                    sliding=s.sliding,
                    mean=s.mean,
                    lo=s.low,
                    hi=s.high,
                    target=s.ring_target,
                )
                total += dp
                dz += dx[self.patch.ids]
                value += v
                total += pull(dz)
            cost += value
        return cost, total[self.active].ravel() + r

    def fit(self, initial):
        d = (initial - self.paper.xy)[self.active].ravel()
        result, val = minim(
            self.cost, d, self.solve, self.settings.iterations, tol=1.0e-6, verbose=True, maxmem=14
        )
        require(np.isfinite(val), "invalid material step")
        q = self.paper.xy.copy()
        q[self.active] += result.reshape(-1, 2)
        return q, dict(
            schedule=asdict(self.settings), objective=float(val), evaluations=self.evaluations
        )


def distribute(source, measurements, out, wide=False, polish=False):
    paper = Paper(source)
    params = schedules(wide, polish)
    with tempfile.TemporaryDirectory() as folder:
        data = Conditions(measurements, paper, build_native(folder))
        patch = torso_patch(compile_library(folder), paper, data, params[0])
        q = paper.xy
        runs = []
        for settings in params:
            model = Distribution(paper, data, patch, settings)
            q, item = model.fit(q)
            runs.append(item)
    return paper.store(
        out,
        q,
        dict(
            method="circumference",
            wide=wide,
            polish=polish,
            inputs=data.files,
            frames=[s.active for s in patch.states],
            steps=runs,
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("block", type=Path)
    cli.add_argument("trials", type=Path)
    cli.add_argument("out", type=Path)
    stage = cli.add_mutually_exclusive_group()
    stage.add_argument(
        "--wide",
        action="store_true",
        help="repeat using both new whole-garment exports and a wider patch",
    )
    stage.add_argument(
        "--polish", action="store_true", help="final small-shift pass using updated contact frames"
    )
    args = cli.parse_args()
    distribute(args.block, args.trials, args.out, args.wide, args.polish)

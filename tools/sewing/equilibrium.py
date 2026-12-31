"""Predict a common material revision on nested triangulations.

The forward state is an actual closed export. Linearize equilibrium in
material coordinates, with an approximate active contact set. Use one
factorization per state for both forward displacements and adjoints. The
unknowns are always on the parent paper even when a loaded mesh has more
degrees of freedom. The linear response is a guide, not an acceptance test.
"""

import argparse
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from arcs import slice_cost
from calibration import Conditions, Paper, feed_cost, regularizer, stretch
from optimize import minim
from refine import validate
from relief import constraints, jacobian, transfer
from rim import FairRim
from surface_cost import SurfaceCost
from tangent import block_diag as block
from tangent import hessian, material_derivative
from verify import build_native, dot, norm, normal, require


@dataclass(frozen=True)
class Settings:
    # Optimizer weights and targets only. No acceptance thresholds here.
    support: float = 80.0
    reaction: float = 1.5
    shift: float = 0.004
    goal: float = 10.6
    motion: float = 0.055
    slip_weight: float = 165.0
    slip_start: float = 11.75
    ridge: float = 0.0005
    peak: float = 235.0
    high_peak: float = 66000.0
    limit: float = 1.396
    sliding: float = 2900.0
    mean: float = 730.0
    low: float = 1.046
    high: float = 1.14
    target: float = 1.091
    feed: float = 0.088
    seam: float = 40.0
    reach: float = 115.0
    bend: float = 9.0
    smoothing: float = 1.25
    stretch_cost: float = 185.0
    iterations: int = 42
    gap_goal: float = 2.55
    gap_weight: float = 0.018
    load_goal: float = 1.55
    load_weight: float = 0.105
    outline_goal: float = 43.0
    outline_weight: float = 0.014
    outline_peak: float = 29.0
    band_mean: float = 365.0
    band_target: float = 1.085
    band_low: float = 1.048
    band_high: float = 1.122
    band_clearance: float = 0.94
    margin_weight: float = 1250.0
    margin_mm: float = 1.65
    tape_weight: float = 2800.0
    tape_low: float = 1.034
    tape_high: float = 1.142
    rim: float = 0.0
    rim_span: float = 18.0
    rim_size: float = 0.025
    rim_fan: float = 0.0


def basis(g, t):
    return sp.csr_matrix(
        (
            g.transpose(0, 2, 1).ravel(),
            np.repeat(t, 2, axis=0).ravel(),
            np.arange(2 * len(t) + 1) * 3,
        ),
        shape=(2 * len(t), int(t.max() + 1)),
    )


def factor(A):
    A = A.tocsc()
    A.sum_duplicates()
    A.eliminate_zeros()
    A.sort_indices()
    solver = splu(
        A, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options={"SymmetricMode": True}
    )
    return solver.solve


def maximum_cost(value, limit, weight):
    """Half the squared L8 norm of the violations, plus its gradient.

    The surface integral alone almost ignores a tiny vertex or a short
    fold, although the independent final test checks every point.
    """
    e = np.maximum(0.0, value - limit)
    scale = float(e.max(initial=0.0))
    if scale == 0:
        return 0.0, np.zeros_like(value)
    u = e / scale
    total = np.sum(u**8)
    return 0.5 * weight * scale**2 * total**0.25, (weight * scale * total ** (-0.75)) * u**7


def springs(links, q, z, line):
    """Independent seam lips, including the paper derivative of line weight.

    Each end station of each interval receives one quarter of the sum
    of its two paper lengths. Summing interval contributions also handles
    multi-way joins. An endpoint tied to itself has zero incidence.
    """
    u = links[:, :, 0]
    v = links[:, :, 1]
    edges = q[v] - q[u]
    lengths = norm(edges)
    require(np.all(lengths > 0), "zero reference interval")
    weight = 0.25 * line * lengths.sum(1)
    directions = 0.25 * line * normal(edges)
    dw = constraints(
        links.reshape(-1, 4), np.stack((-directions, directions), axis=2).reshape(-1, 4, 2), len(q)
    )
    # Two rows per interval, one for each of the opposite station pairs.
    a, b = links.transpose(1, 0, 2).reshape(2, -1)
    i = np.arange(len(a))
    A = sp.coo_matrix(
        (np.tile([1.0, -1.0], len(a)), (i.repeat(2), np.c_[a, b].ravel())), shape=(len(i), len(q))
    ).tocsr()
    A.eliminate_zeros()
    K = sp.kron(A.T @ sp.diags(weight.repeat(2)) @ A, sp.eye(3), format="csr")
    gap = A @ z
    C = sp.kron(A.T, sp.eye(3), format="csr") @ block(gap[:, :, None]) @ dw[i // 2]
    return K, C


class Equilibrium:
    def __init__(self, p, z, x, n, backing, config, line=0.0, body=None):
        self.surface = t = p.tri if line else p.surface
        self.z = z
        self.q = q = p.xy
        self.flat = l = p.tri
        require(z.shape == n.shape == x.shape == (int(t.max()) + 1, 3), "wrong shell")
        g, self.area = jacobian(q, l)
        a = self.area
        F = g.transpose(0, 2, 1) @ z[t]
        # Paper Y points down. Flipping Y is equivalent to reversing
        # the barrier normal for this symmetric pair of bias fibres.
        P, H = hessian(F, -normal(n[t].sum(1)))
        r = sp.kron(basis(g, t), sp.eye(3), format="csr")
        G = sp.kron(basis(g, l), sp.eye(2), format="csr")
        U = material_derivative(F, P, H)
        mass = self.mass = np.bincount(t.ravel(), np.repeat(a / 3, 3), minlength=len(z))
        self.move = z - x
        active = dot(self.move, n) < 0.02
        # The residual force includes collision planes unavailable to
        # the reduced model. Penalize motion into their measured normal.
        f = (r.T @ (a[:, None, None] * P).ravel()).reshape(-1, 3) + self.move * mass[
            :, None
        ] * backing
        if line:
            tie, dtie = springs(p.links, q, z, line)
            f += (tie @ z.ravel()).reshape(-1, 3)
        Q = n[:, :, None] * n[:, None, :] * active[:, None, None]
        tang = f - n * dot(n, f)[:, None] * active[:, None]
        lateral = norm(tang) > np.maximum(config.reaction, 0.025 * mass)
        vectors = normal(tang[lateral])
        Q[lateral] += vectors[:, :, None] * vectors[:, None, :]
        node = mass[:, None, None] * ((config.shift + backing) * np.eye(3) + config.support * Q)
        # K dx + C dq = 0. Regularization acts only in this derivative.
        K = r.T @ block((H + 0.025 * np.eye(6)) * a[:, None, None]) @ r + block(node)
        C = r.T @ block(U * a[:, None, None]) @ G
        if line:
            K += tie
            C += dtie
        if backing:
            # The nodal area multiplying the backing also varies with q.
            W = sp.coo_matrix(
                (np.repeat(a / 3, 3), (t.ravel(), np.arange(len(t)).repeat(3))),
                shape=(len(x), len(t)),
            ).tocsr()
            D = G[::4] + G[3::4]
            C += block((backing * self.move)[:, :, None]) @ W @ D
        self.C = C
        self.solve = factor(K)
        self.penalty = None
        self.tape = None
        if body is not None:
            require(not line, "clearance only applies to the closed shell")
            self.penalty = SurfaceCost(body, t, z, n, F, a, r, G)
        # Include a margin around the active strains in the predictor.
        # The fresh full-mesh tests check every triangle.
        self.where = ids = np.flatnonzero(stretch(F)[0] > 1.235)
        self.S = F[ids]
        self.G = g[ids]
        self.j = t[ids]
        self.i = l[ids]

    def response(self, dp):
        return self.solve(-(self.C @ dp.ravel())).reshape(-1, 3)

    def adjoint(self, u):
        return -(self.C.T @ self.solve(u.ravel(), trans="T")).reshape(-1, 2)

    def eval(self, d, config, levels):
        dz = self.response(d)
        mv = self.move + dz
        travel = norm(mv)
        extra = np.maximum(0, travel - config.goal)
        w = self.mass * config.motion
        cost = 0.5 * w @ (extra**2)
        v, g = maximum_cost(travel, config.slip_start, config.slip_weight)
        cost += v
        dx = mv * ((w * extra + g) / np.maximum(travel, 1.0e-6))[:, None]
        ridge = config.ridge * self.mass
        cost += 0.5 * ridge @ dot(dz, dz)
        dx += dz * ridge[:, None]
        dp = np.zeros_like(d)
        if len(self.where):
            # Include partial derivatives with respect to both material
            # and spatial positions before the equilibrium pullback.
            G, F = self.G, self.S
            DF = G.transpose(0, 2, 1) @ (dz[self.j] - d[self.i] @ F)
            sig, deriv = stretch(F + DF)
            hi = np.maximum(0, sig - config.limit)
            w = config.peak * self.area[self.where]
            cost += 0.5 * w @ (hi**2)
            v, g = maximum_cost(sig, config.limit + 0.025, config.high_peak)
            cost += v
            high = np.flatnonzero(hi > 0)
            grad = G[high] @ (deriv[high] * (w * hi + g)[high, None, None])
            np.add.at(dx, self.j[high], grad)
            np.add.at(dp, self.i[high], -grad @ F[high].transpose(0, 2, 1))
        if levels:
            val, x0, p0 = slice_cost(
                self.z + dz,
                self.surface,
                self.q + d,
                self.flat,
                levels,
                sliding=config.sliding,
                mean=config.mean,
                lo=config.low,
                hi=config.high,
                target=config.target,
                n=128,
            )
            cost += val
            dx += x0
            dp += p0
        if self.penalty is not None:
            val, x0, p0 = self.penalty.eval(dz, d, config)
            cost += val
            dx += x0
            dp += p0
        if self.tape is not None:
            val, x0, p0 = self.tape.eval(dz, d, config)
            cost += val
            dx += x0
            dp += p0
        dp += self.adjoint(dx)
        return cost, dp


class Outline:
    """Discourage departures from the same registered source stations.

    Arc-length weights are frozen on the traced rim, not recomputed on
    the iterate. Both seam lips count, including same-piece closures.
    No data from the photograph of the finished garment enters the loss.
    """

    def __init__(self, p, reference):
        i, j = p.links.reshape(-1, 2).T
        require(reference.shape == p.xy.shape and np.isfinite(reference).all(), "invalid reference")
        ds = 0.5 * norm(reference[i] - reference[j])
        weights = np.zeros(len(p.xy))
        np.add.at(weights, i, ds)
        np.add.at(weights, j, ds)
        self.boundary = np.flatnonzero(weights)
        self.weight = weights[self.boundary]
        self.start = p.xy[self.boundary] - reference[self.boundary]

    def evaluate(self, d, config):
        u = self.start + d[self.boundary]
        size = norm(u)
        move, grad = maximum_cost(size, config.outline_goal, config.outline_peak)
        rim = np.maximum(0.0, size - 0.62 * config.outline_goal)
        source_weight = self.weight * config.outline_weight
        val = move + 0.5 * source_weight @ (rim**2)
        g = np.zeros_like(d)
        g[self.boundary] = u * ((grad + source_weight * rim) / np.maximum(size, 1.0e-8))[:, None]
        return val, g


class Coupled:
    """One net update against all requested loads and sampling densities."""

    def __init__(self, p, models, config, reference=None, bands=None):
        self.paper = p
        self.models = models
        self.bands = bands
        self.margins = None
        self.config = config
        self.outline = Outline(p, reference) if reference is not None else None
        self.rim = (
            FairRim(p, reference, config.rim_span, config.rim_size, config.rim_fan)
            if config.rim
            else None
        )
        n = len(p.xy)
        R, K = regularizer(p.xy, p.tri, p.links, np.arange(n), config.reach, config.bend)
        self.H = R * config.smoothing
        links = p.links
        v = p.xy[links[:, :, 1]] - p.xy[links[:, :, 0]]
        self.scale = norm(v).sum(1)
        u = normal(v) * np.array([1.0, -1.0])[None, :, None]
        L = constraints(links.reshape(-1, 4), np.stack([-u, u], axis=2).reshape(-1, 4, 2), n)
        self.g, self.a = jacobian(p.xy, p.tri)
        mass = np.bincount(p.tri.ravel(), np.repeat(self.a / 3, 3), minlength=n)
        diagonal = sp.diags(0.0015 * np.repeat(mass, 2))
        if self.rim is not None:
            diagonal += config.rim * self.rim.metric(p.xy)
        if self.outline is not None:
            weight = np.zeros(n)
            weight[self.outline.boundary] = config.outline_weight * self.outline.weight
            diagonal += sp.diags(np.repeat(weight, 2))
        if self.bands is not None:
            from bands import Margins

            self.margins = Margins(p, config.margin_mm)
            diagonal += self.margins.metric(config.margin_weight)
            diagonal += self.bands.metric(p.xy, config)
        self.solve = factor(self.H + L.T @ L * (0.33 * config.seam) + diagonal + 3.5 * K)
        self.evaluations = 0

    def cost(self, w):
        self.evaluations += 1
        p, s = self.paper, self.config
        d = w.reshape(-1, 2)
        # Guard the material map before accepting an optimizer step.
        slope = self.g.transpose(0, 2, 1) @ d[p.tri]
        size = norm(slope.reshape(-1, 4))
        if not np.isfinite(size).all() or size.max() > 0.58:
            return np.inf, np.zeros_like(w)
        r = self.H @ w
        val = 0.5 * w @ r
        if self.rim is not None:
            fair, gradient = self.rim.cost(p.xy + d)
            val += s.rim * fair
            r += s.rim * gradient.ravel()
        if self.bands is not None:
            score, derivative = self.bands.fit(p.xy + d, s)
            val += score
            r += derivative.ravel()
            score, derivative = self.margins.cost(w, s.margin_weight)
            val += score
            r += derivative
        if self.outline is not None:
            match, gradient = self.outline.evaluate(d, s)
            val += match
            r += gradient.ravel()
        cost, deriv = feed_cost(p.xy + d, p.links, self.scale, s.seam, s.feed)
        val += cost
        r += deriv.ravel()
        additional = np.maximum(0, size - 0.13)
        weight = self.a * s.stretch_cost
        val += 0.5 * weight @ (additional**2)
        active = np.flatnonzero(additional > 0)
        grad = weight[active] * additional[active] / size[active]
        if self.rim is not None:
            # Smooth approach to the same predictor trust limit. Without
            # this term a single tiny triangle can stop a global line search.
            if size.max() >= 0.58:
                return np.inf, np.zeros_like(w)
            delta = np.maximum(0.0, size[active] - 0.32)
            z = delta / 0.26
            barrier = 6400.0 * delta / (1.0 - z)
            val += 0.5 * barrier @ delta
            grad += barrier * (1.0 - 0.5 * z) / ((1.0 - z) * size[active])
        np.add.at(
            r.reshape(-1, 2), p.tri[active], (self.g[active] @ slope[active]) * grad[:, None, None]
        )
        try:
            for op, P, levels in self.models:
                loss, adj = op.eval(P @ d, s, levels)
                val += loss
                r += (P.T @ adj).ravel()
        except ValueError:
            # An intermediate step can collapse a cell or kink a slice.
            # Reject it, retaining all cases and the previous valid iterate.
            return np.inf, np.zeros_like(w)
        return val, r

    def fit(self):
        w = np.zeros(self.paper.xy.size)
        before, _ = self.cost(w)
        require(np.isfinite(before), "invalid starting projection")
        result, value = minim(
            self.cost, w, self.solve, self.config.iterations, tol=1.0e-4, maxmem=25, verbose=True
        )
        require(np.isfinite(value) and value <= before, "invalid coupled result")
        return self.paper.xy + result.reshape(-1, 2), dict(
            objectiveBefore=float(before), objective=float(value), evaluations=self.evaluations
        )


def cases(data, p, P, config, lips=False, contact=False):
    normals = data.body.project(data.rest)[1]
    require(tuple(data.stiffness) == (395, 290), "expected CL02 stiffness")
    for z, backing in zip(data.poses, (1.5, 0.0)):
        op = Equilibrium(
            p, z, data.rest, normals, backing, config, body=data.body if contact else None
        )
        yield op, P, data.levels
    if lips:
        # Each vertex here has its own degrees of freedom, including both
        # copies of a split point. Do not measure closed rings on free edges.
        for z, backing in zip(data.open, (1.5, 0.0)):
            op = Equilibrium(p, z, data.rest[p.weld], normals[p.weld], backing, config, line=180.0)
            yield op, P, []


def propose(
    block,
    base,
    uniform,
    out,
    config,
    name,
    lips=False,
    nested=None,
    contact=False,
    source=False,
    bands=False,
    tape=False,
):
    require(
        all(
            np.isfinite(v) and (v >= 0 if k in {"rim", "rim_fan"} else v > 0)
            for k, v in asdict(config).items()
        ),
        "invalid optimization weights",
    )
    require(not config.rim or source, "rim fairing needs --source")
    require(not config.rim_fan or config.rim, "junction control needs --rim")
    require(
        config.low < config.target < config.high < config.limit and 1 < config.limit < 1.5,
        "invalid goal",
    )
    paper = Paper(block)
    detail = None
    with tempfile.TemporaryDirectory() as folder:
        lib = build_native(folder)
        coarse = Conditions(base, paper, lib)
        curves = None
        if bands:
            from bands import Bands

            require(
                1.0 < config.band_low < config.band_target < config.band_high < config.limit,
                "invalid band range",
            )
            curves = Bands(coarse.body, paper, coarse.poses[0], config)
            print("Fitting", len(curves.length), "body perimeters", flush=True)
        models = list(
            cases(coarse, paper, sp.eye(len(paper.xy), format="csr"), config, lips, contact)
        )
        if tape:
            from tape import Tape

            require(
                1 < config.tape_low < config.tape_high < config.limit, "invalid local band range"
            )
            for model, _, levels in models:
                if levels:
                    model.tape = Tape(coarse.body, model.z, paper)
                    print("Tape stations", len(model.tape.old), flush=True)
        if uniform is not None:
            fine = Paper(uniform / "refined.zfsew")
            _, P, parent = transfer(paper.block, [uniform])
            require(
                np.array_equal(np.bincount(parent), np.full(len(paper.tri), 4)),
                "incomplete uniform split",
            )
            detail = Conditions(uniform, fine, lib)
            require(
                np.array_equal(coarse.body.x, detail.body.x)
                and np.array_equal(coarse.body.t, detail.body.t),
                "different body",
            )
            with np.load(uniform / "correspondence.npz", allow_pickle=False) as corr:
                validate(
                    paper.block,
                    fine.block,
                    coarse.body,
                    corr["parent"],
                    corr["paperEdges"],
                    corr["sewnEdges"],
                )
            models.extend(cases(detail, fine, P, config, lips, contact))
        if nested:
            # A separate branch can recursively subdivide material close
            # to high-fan joins. Only the last mesh in this chain is loaded.
            _, A, _ = transfer(paper.block, nested)
            parent = paper.block
            for path in nested:
                child = Paper(path / "refined.zfsew")
                with np.load(path / "correspondence.npz", allow_pickle=False) as corr:
                    validate(
                        parent,
                        child.block,
                        coarse.body,
                        corr["parent"],
                        corr["paperEdges"],
                        corr["sewnEdges"],
                    )
                parent = child.block
            local = Conditions(nested[-1], child, lib)
            require(
                np.array_equal(coarse.body.x, local.body.x)
                and np.array_equal(coarse.body.t, local.body.t),
                "different nested body",
            )
            models.extend(cases(local, child, A, config, lips, contact))
        print("Linearizations", len(models), "states", flush=True)
        coupled = Coupled(paper, models, config, coarse.reference if source else None, curves)
        q, meta = coupled.fit()
        if curves is not None:
            meta.update(
                perimeters=len(curves.length),
                bandCostBefore=float(curves.fit(paper.xy, config)[0]),
                bandCostProposed=float(curves.fit(q, config)[0]),
            )
    meta.update(
        method="coupled",
        settings=asdict(config),
        coarse=coarse.files,
        uniform=detail.files if detail else None,
        independentLips=lips,
        spatialContact=contact,
        sourceRegularizer=source,
        localBandTapes=tape,
    )
    if nested:
        meta.update(nested=local.files, nestedLevels=len(nested))
    result = paper.store(out, q, meta, name or paper.block["header"]["id"] + "-coupled")
    if coupled.rim is not None:
        from accept import write

        write(
            out / "contour.json",
            dict(
                reference=coupled.rim.summary(coarse.reference),
                before=coupled.rim.summary(paper.xy),
                after=coupled.rim.summary(Paper(result).xy),
            ),
        )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("block", type=Path)
    cli.add_argument("base", type=Path, help="parent mesh paired exports")
    cli.add_argument(
        "uniform",
        type=Path,
        help="midpoint split and both fresh exports, or - for the parent stage",
    )
    cli.add_argument("out", type=Path)
    cli.add_argument("--name")
    cli.add_argument(
        "--lips", action="store_true", help="also differentiate the independent seam states"
    )
    cli.add_argument(
        "--contact", action="store_true", help="include gap and normal load derivatives"
    )
    cli.add_argument(
        "--bands", action="store_true", help="fit neck and both arm and leg perimeters"
    )
    cli.add_argument(
        "--tape", action="store_true", help="control shortening on individual 30 mm arcs"
    )
    cli.add_argument(
        "--source",
        action="store_true",
        help="regularize rim displacement from the estimated original",
    )
    cli.add_argument(
        "--nested", type=Path, nargs="+", help="chain of subdivisions ending in a paired trial"
    )
    for key, value in asdict(Settings()).items():
        cli.add_argument("--" + key.replace("_", "-"), type=type(value), default=value)
    args = cli.parse_args()
    params = Settings(**{k: vars(args)[k] for k in asdict(Settings())})
    propose(
        args.block,
        args.base,
        None if str(args.uniform) == "-" else args.uniform,
        args.out,
        params,
        args.name,
        args.lips,
        args.nested,
        args.contact,
        args.source,
        args.bands,
        args.tape,
    )

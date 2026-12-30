"""Numerical preparation and safeguarded minimization for the table experiment."""

import numpy as np
import scipy.sparse as sp

from bed import FlatLay, MobileLay
from bed_tangent import metric
from layout import simple_boundary
from optimize import minim
from verify import norm, require


def seed(
    table,
    d,
    phase=0.0,
    schedule=((350, 230), (900, 310), (0, 540)),
    prepare=((0.75, 275), (1.0, 460), (8.0, 240)),
):
    """Buckling seed and continuation. Never used in the geometry verdict.

    Initialization first rests the back layer, then uses soft layers to
    relax high compression. Neither initializer has to be in equilibrium.
    Only after a fixed-projection lift do both the strict barriers and the
    independent geometry checks apply. No 3D position is fixed thereafter.
    """
    initial = FlatLay(d, table.law, table.config, table.lib)
    initial.fixture = table.fixture
    seed, stages = initial.solve(phase, schedule=schedule)
    z = table.elevate(seed)
    soft = []
    for multiplier, steps in prepare:

        def objective(u):
            val, g, _ = FlatLay.objective(table, u)
            if not np.isfinite(val):
                return val, g
            layer, gradient = table.contact(u, strict=False)
            delta = np.minimum(0.0, u[:, 2] - table.config.ground)
            force = table.config.contact * table.bottom * delta
            g += multiplier * gradient
            g[:, 2] += multiplier * force
            return val + multiplier * (layer + 0.5 * force @ delta), g

        pre = table.solver(vertical=0.24)
        before, _ = objective(z)
        z, after = minim(objective, z, pre, steps, maxmem=28)
        require(
            np.isfinite(after) and after <= before and not simple_boundary(z[table.rim, :2]),
            "initial planar solve failed",
        )
        row = dict(scale=multiplier, iterations=steps, initial=float(before), final=float(after))
        print("initializer", row, flush=True)
        soft.append(row)
    seed, attempts = table.lift(z, 0.89)
    return seed, dict(clamped=stages, soft=soft, liftPasses=attempts)


def measure(table, z):
    """Only a stopping test. Reassemble and verify independently on output."""
    value, g, parts = table.objective(z)
    require(np.isfinite(value) and np.isfinite(g).all(), "infeasible table")
    require(parts["planarGuide"] == 0.0 and not np.any(table.pins), "table guide active")
    ground = -table.support(z)[1].sum()
    weight = table.load.sum()
    return dict(
        energyMilliNmm=float(value),
        gravityN=float(weight / 1000.0),
        tableN=float(ground / 1000.0),
        relativeForceError=float(abs(ground - weight) / weight),
        residualVsWeight=float(np.linalg.norm(g) / np.linalg.norm(table.load)),
        maxResidualMilliN=float(norm(g).max()),
        gapFraction=float(table.cover[7]),
        peakHeightMm=float(z[:, 2].max()),
        minHeightMm=float(z[:, 2].min()),
    )


def positive_solve(matrix, rhs):
    """Require a positive definite search metric even on a buckling branch."""
    from cvxopt import cholmod, matrix as dense, spmatrix

    c = sp.tril(matrix, format="coo")
    c.sum_duplicates()
    c.eliminate_zeros()
    a = spmatrix(c.data, c.row, c.col, size=matrix.shape, tc="d")
    L = cholmod.symbolic(a)
    cholmod.numeric(a, L)
    b = dense(rhs.ravel(), tc="d")
    cholmod.solve(L, b)
    return np.asarray(b).reshape(rhs.shape)


def regularizer(table):
    """Increment norm used only by the numerical search."""
    return sp.diags(np.repeat(0.05 * table.mass, 3)) + sp.kron(table.L, sp.eye(3), format="csr")


def local_test(table, z):
    """A smooth-branch curvature diagnostic, not a global stability proof.

    Use Cholesky to check for unresolved negative curvature after a small
    shift to account for neutral translations and the in-plane rotation.
    Do not move the recorded equilibrium during this check.
    """
    H = metric(table, z, 0.0, exact=True)
    R = regularizer(table)
    e = float(abs(H - H.T).max())
    require(e < 1.0e-7, "asymmetric table tangent")
    _, g, _ = table.objective(z)
    for shift in (1.0e-9, 1.0e-7, 1.0e-6, 1.0e-5, 1.0e-3, 0.1, 1.0, 10.0, 100.0, 1000.0):
        try:
            step = positive_solve(H + shift * R, g)
        except ArithmeticError:
            continue
        largest = float(norm(step).max())
        return dict(
            tangentAsymmetry=e,
            dofs=int(z.size),
            testedShift=shift,
            nextIncrementMaxMm=largest,
            passed=bool(shift <= 1.0e-6 and largest < 0.05),
        )
    return dict(
        tangentAsymmetry=e, dofs=int(z.size), testedShift=None, nextIncrementMaxMm=None, passed=False
    )


def advance(table, z, R, exact, damping):
    """Regularize increments only. Re-evaluate all contact, gravity and
    fabric terms for each backtracking trial. A new active distance pair
    can make a Newton step inaccurate even if the energy has decreased.
    """
    value, g, _ = table.objective(z)
    require(np.isfinite(value) and np.isfinite(g).all(), "bad table state")
    initial = np.linalg.norm(g)
    H = metric(table, z, 0.0, exact=True) if exact else metric(table, z, damping)
    for tries in range(14):
        try:
            h = positive_solve(H + damping * R if exact else H, g)
        except ArithmeticError:
            if not exact:
                return None
            damping *= 2.25
            if damping > 180.0:
                return None
            continue
        break
    else:
        return None
    descent = (h * g).sum()
    require(np.isfinite(descent) and descent > 0.0, "no table descent")
    second = h.ravel() @ (H @ h.ravel()) if exact else descent
    step = min(1.0, (1.75 if exact else 1.45) / norm(h).max())
    for backtracks in range(30):
        u = z - step * h
        energy, b, _ = table.objective(u)
        if np.isfinite(energy):
            model = step * descent - 0.5 * step**2 * second
            gain = (value - energy) / model
            if (
                gain > (0.10 if exact else 0.24)
                and np.linalg.norm(b) < (5.0 if exact else 3.0) * initial
            ):
                break
        step *= 0.5
    else:
        return None
    return u, dict(
        curvature=bool(exact),
        factorizations=tries + 1,
        damping=float(damping),
        step=float(step),
        gain=float(gain),
        calls=backtracks + 1,
        dropMilliNmm=float(value - energy),
        updateMaxMm=float(step * norm(h).max()),
    )


def run(table: MobileLay, z, steps=650, report=None):
    """Globalize with a positive metric, then use the second variation of
    the full potential. A step cap is never an equilibrium certificate.
    """
    require(steps > 0 and not np.any(table.pins), "invalid free relaxation")
    seen = []
    stats = measure(table, z)
    damping = 0.003
    shift = 0.45
    R = regularizer(table)
    cooldown = 0
    for k in range(steps):
        if stats["residualVsWeight"] < 0.00003 and stats["relativeForceError"] < 0.0001:
            if local_test(table, z)["passed"]:
                break
        # Remove coarse compression first. The second variation may be
        # strongly indefinite when a contact set is still being discovered.
        if stats["residualVsWeight"] < 1.5 and not cooldown:
            result = advance(table, z, R, True, shift)
        else:
            result = None
        if result is None:
            result = advance(table, z, R, False, damping)
            if result is None:
                result = advance(table, z, R, False, 0.12)
            require(result is not None, "no acceptable table step")
            cooldown = max(0, cooldown - 1)
        z, trace = result
        stats = measure(table, z)
        trace.update(stats)
        seen.append(trace)
        if report is not None:
            report(z, trace, k)
        if k < 4 or k % 5 == 4 or trace["residualVsWeight"] < 0.01:
            print(
                "curvature" if trace["curvature"] else "positive",
                k,
                "energy",
                round(stats["energyMilliNmm"], 5),
                "residual",
                round(stats["residualVsWeight"], 7),
                "table",
                round(stats["tableN"], 5),
                "gap",
                round(stats["gapFraction"], 6),
                "step",
                round(trace["step"], 6),
                "shift",
                round(trace["damping"], 8),
                flush=True,
            )
        rate = trace["step"]
        if trace["curvature"]:
            shift = trace["damping"]
            if rate < 0.14:
                shift = min(140.0, shift * 1.7)
            elif rate > 0.45 and trace["gain"] > 0.60:
                shift = max(2.0e-7, shift * (0.33 if trace["factorizations"] == 1 else 0.8))
            if shift >= 0.8:
                cooldown = 3
                shift = 0.45
        else:
            damping = trace["damping"]
            if rate < 0.09:
                damping = min(0.1, damping * 1.55)
            if rate > 0.34:
                damping = max(0.000002, damping * 0.6)
    require(not simple_boundary(z[table.rim, :2]), "self-intersection of the solved fold")
    return z, seen

"""Static first-order residual of the actual discrete sewing model.

Reconstruct the energy, including regularization terms that are excluded
from the tensile load proxy. Project its gradient onto the cone of active
constraint normals. This is a diagnostic on the final recorded halfspaces,
not an identification of a physical contact surface or a certificate of
global equilibrium. All coordinates in mm, area in mm², forces in mN.
"""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.optimize import nnls

from accept import write
from verify import (
    Shell,
    build_native,
    dot,
    index,
    near,
    norm,
    normal,
    percentile,
    require,
    read_guards,
    weights,
    xyz,
)


def membrane(z, tri, sheet, direction, law, dual):
    """Energy and gradient without GPU buffers. The sheet is Y-up here."""
    rest = sheet[:, 1:] - sheet[:, :1]
    area = np.linalg.det(rest) * 0.5
    require(area.min() > 1.0e-7, "material triangle reversed")
    gradient = np.linalg.solve(rest, z[tri[:, 1:]] - z[tri[:, :1]])
    kx, ky = law
    fibre = normal(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, -1.0]]))
    stiffness = np.array([kx, ky, 0.08 * min(law), 0.08 * min(law)])
    a = fibre @ gradient
    s = norm(a)
    require(s.min() > 1.0e-4, "degenerate fibre in force check")
    k = stiffness * np.where(s < 1.0, 0.035, 1.0)
    stress = fibre.T @ (a * (k * (1.0 - 1.0 / s))[..., None])
    energy = 0.5 * np.sum(k * (s - 1.0) ** 2, axis=1)
    u, v = gradient[:, 0], gradient[:, 1]
    shear = dot(u, v)
    energy += 0.5 * 25 / 290 * ky * shear**2
    stress += (25 / 290 * ky * shear)[:, None, None] * gradient[:, ::-1]
    normals = normal(direction[tri].sum(1))
    secondary, n = dual
    barriers = 0
    for ids, axes in [(slice(None), normals), (secondary, n)]:
        cross = np.cross(u[ids], v[ids])
        short = np.minimum(0.0, dot(cross, axes) - 0.28)
        barriers += int(np.count_nonzero(short))
        energy[ids] += 0.5 * 750 * short**2
        stress[ids, 0] += 750 * short[:, None] * np.cross(v[ids], axes)
        stress[ids, 1] += 750 * short[:, None] * np.cross(axes, u[ids])
    edge = np.linalg.solve(rest.transpose(0, 2, 1), area[:, None, None] * stress)
    grad = np.zeros_like(z)
    np.add.at(grad, tri[:, 0], -edge.sum(1))
    for i in (0, 1):
        np.add.at(grad, tri[:, i + 1], edge[:, i])
    return float(energy @ area), grad, area, barriers


def bending(z, material, paper, tri, rigidity):
    """Cross-edge slopes on the two material charts, before or after welding.

    Energy in µN m, gradient in mN. Within one piece the tangential
    derivatives already agree. Across a seam only the inward derivatives
    are compared, in the separate material frames of the two cuts.
    """
    pts = material[paper]
    edges = pts[:, 1:] - pts[:, :1]
    twice = np.linalg.det(edges)
    require(twice.min() > 2.0e-7, "degenerate triangle in bending audit")
    inv = np.linalg.inv(edges)
    g = inv @ (z[tri[:, 1:]] - z[tri[:, :1]])

    # Match the active degrees of freedom. Unsewn edges have no partner.
    ends = np.stack((tri.ravel(), np.roll(tri, -1, axis=1).ravel()), axis=1)
    u, v = np.sort(ends, axis=1).astype(np.int64).T
    code = u * len(z) + v
    order = np.argsort(code)
    paired = np.flatnonzero(np.diff(code[order]) == 0)
    left, right = order[paired], order[paired + 1]
    require(np.array_equal(ends[left], ends[right, ::-1]), "inconsistent bending hinge")
    axis = (np.roll(pts, -1, axis=1) - pts).reshape(-1, 2)

    def side(e):
        face = e // 3
        length = norm(axis[e])
        inward = (axis[e, ::-1] * [-1.0, 1.0]) / length[:, None]
        slope = np.einsum("ij,ijk->ik", inward, g[face])
        return length, twice[face] / length, inward, slope

    a, h, n, x = side(left)
    b, j, m, y = side(right)
    jump = x + y
    derivative = ((1.5 * rigidity) * (a + b) / (h + j))[:, None] * jump
    value = 0.5 * np.sum(derivative * jump)
    face = np.zeros_like(g)
    np.add.at(face, left // 3, n[:, :, None] * derivative[:, None, :])
    np.add.at(face, right // 3, m[:, :, None] * derivative[:, None, :])
    pair = inv.transpose(0, 2, 1) @ face
    out = np.zeros_like(z)
    np.add.at(out, tri[:, 1:], pair)
    np.add.at(out, tri[:, 0], -pair.sum(1))
    return value, out



def line_forces(z, material, paths, line):
    grad = np.zeros_like(z)
    value = 0.0
    for path in paths:
        a = np.asarray(path["pairedPaperIds"]).reshape(-1, 2)
        tributary = 0.25 * norm(np.diff(material[a], axis=0)).sum(1)
        k = line * (np.r_[0.0, tributary] + np.r_[tributary, 0.0])
        delta = z[a[:, 0]] - z[a[:, 1]]
        value += 0.5 * k @ dot(delta, delta)
        np.add.at(grad, a[:, 0], k[:, None] * delta)
        np.add.at(grad, a[:, 1], -k[:, None] * delta)
    return value, grad


def energy(z, initial, n, tri, paper, t, report, dual, open_lips):
    mat = np.asarray(paper["xy"]).reshape(-1, 2) * [1.0, -1.0]
    value, gradient, area, barriers = membrane(z, tri, mat[t], n, report["materialNPerM"], dual)
    stiffness = report.get("bendingRigidityMicroNm", 0)
    if stiffness:
        flex, df = bending(z, mat, t, tri, stiffness)
        value += flex
        gradient += df
    if open_lips:
        extra, d = line_forces(z, mat, paper["seams"], report["lineNPerMPerMm"])
        value += extra
        gradient += d
    near(gradient.sum(0), np.zeros(3), "force drift before backing", 1.0e-5)
    mass = np.bincount(tri.ravel(), np.repeat(area / 3, 3), minlength=len(z))
    backing = report["backingKPaPerMm"] * mass
    value += 0.5 * backing @ dot(z - initial, z - initial)
    gradient += (z - initial) * backing[:, None]
    return value, gradient, barriers


def reaction(g, delta, normals, planes, tol):
    """Minimum residual over nonnegative multipliers on the near-active set.

    For a multiply supported node only the vector projection is unique.
    Avoid attributing individual multipliers to physical sources.
    """
    ids, extra = planes
    main_slack = dot(delta, normals)
    active = main_slack <= tol
    slack = dot(extra[:, :3], delta[ids]) - extra[:, 3]
    take = slack <= tol
    x = normals * (active * np.maximum(0.0, dot(normals, g)))[:, None]
    selected = {}
    for i, v in zip(ids[take], extra[take, :3]):
        selected.setdefault(i, []).append(v)
    for i, group in selected.items():
        if active[i]:
            group.append(normals[i])
        cone = np.array(group).T
        lam, _ = nnls(cone, g[i], maxiter=300)
        x[i] = cone @ lam
    return x, dict(
        toleranceMm=tol,
        primaryActive=int(active.sum()),
        extraActive=int(take.sum()),
        extraNodes=len(selected),
        minSlackMm=float(min(main_slack.min(), slack.min(initial=0.0))),
    )


def metrics(x):
    q = np.percentile(x, [50, 95, 99, 100])
    return dict(zip(("median", "p95", "p99", "max"), q.tolist()))


def stage(trial, phase, body):
    source = trial[phase]
    z = xyz(source, "xyz")
    q = trial["contact"]
    p = trial["paper"]
    t = index(p)
    report = trial["report"]
    tri = t if phase == "open" else index(source)
    ids = np.asarray(p["paperToSewn"]) if phase == "open" else np.arange(len(z))
    initial = xyz(q, "placedXYZ")[ids]
    n = xyz(q, "tangentNormals")[ids]
    record = source["constraints"]
    guards = read_guards(record["halfspaces"], 5, len(z))
    dual = read_guards(record["areaNormals"], 4, len(tri), True)
    value, gradient, barriers = energy(z, initial, n, tri, p, t, report, dual, phase == "open")
    area = weights(z, tri)
    gap = norm(z - body.nearest(z)[1])
    require(area.min() > 0 and np.isfinite(gradient).all(), "invalid reaction geometry")
    results = []
    mag = norm(gradient)
    for tol in (0.00025, 0.001, 0.01):
        force, row = reaction(gradient, z - initial, n, guards, tol)
        size = norm(force)
        res = norm(gradient - force)
        total = float(size.sum())
        density = size / area
        hot = density.argmax()
        require(total > 0, "no active support")
        row.update(
            stationarityRelativeL2=float(np.linalg.norm(res) / np.linalg.norm(mag)),
            residualMilliN=metrics(res),
            residualP95KPa=float(percentile(res / area, area)),
            projectedSumN=total / 1000,
            projectedP95KPa=float(percentile(density, area)),
            projectedPeakKPa=float(density[hot]),
            peakId=int(hot),
            peakGapMm=float(gap[hot]),
            peakXYZmm=z[hot].tolist(),
            peakAreaMm2=float(area[hot]),
            supportedBeyondMm={str(d): float(size[gap > d].sum() / total) for d in (1, 2, 3, 5)},
        )
        if phase == "closed":
            proxy = np.asarray(source["normalLoadKPaPerNode"])
            own = proxy.argmax()
            row.update(
                tensilePeakId=int(own),
                tensilePeakKPa=float(proxy[own]),
                tensilePeakGapMm=float(gap[own]),
                projectedAtTensilePeakKPa=float(density[own]),
                residualAtTensilePeakMilliN=float(res[own]),
                tensileAtProjectedPeakKPa=float(proxy[hot]),
                projectedPeakResidualMilliN=float(res[hot]),
            )
        results.append(row)
    return dict(
        nodes=len(z),
        gradientMilliN=metrics(mag),
        barriersBelowTarget=barriers,
        extraHalfspaces=len(guards[0]),
        secondaryNormals=len(dual[0]),
        energyMilliNmm=value,
        tests=results,
    )


def measure(case, lib):
    b = case["contact"]
    body = Shell(lib, xyz(b, "bodyXYZ"), index(b, "bodyIndex"))
    n = xyz(b, "tangentNormals")
    near(norm(n), 1.0, "invalid base normals", 1.0e-6)
    if not case["report"]["customBody"]:
        from block import attached_position

        placed = attached_position(b, body.x, body.t)
        near(n, body.project(placed)[1], "incorrect reference planes", 1.0e-5)
    result = {k: stage(case, k, body) for k in ("open", "closed")}
    return dict(
        template=case["report"]["template"],
        mode=case["report"]["mode"],
        backing=case["report"]["backingKPaPerMm"],
        **result,
        conditionalOnRecordedConstraints=True,
        exactEquilibriumVerified=False,
        pressureVerified=False,
        productionReady=False,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("prefix", nargs="+", type=Path)
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        lib = build_native(tmp)
        for prefix in args.prefix:
            case = json.loads(Path(str(prefix) + ".trial.json").read_text())
            result = measure(case, lib)
            write(Path(str(prefix) + ".reaction.json"), result)
            for name in ("open", "closed"):
                r = result[name]["tests"][1]
                print(
                    prefix,
                    name,
                    "minSlack %.5g L2 %.5g P95 %.4g peak %.4g beyond3 %.4g"
                    % (
                        r["minSlackMm"],
                        r["stationarityRelativeL2"],
                        r["projectedP95KPa"],
                        r["projectedPeakKPa"],
                        r["supportedBeyondMm"]["3"],
                    ),
                    flush=True,
                )

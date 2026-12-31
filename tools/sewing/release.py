"""Remove the standing halfspaces and repeat contact against mobile features.

This is a separate, more demanding sensitivity test. Its only geometry
inputs are the sewn triangle connectivity, relaxed paper, mandrel and
starting state. All closest pairs are searched again as the cloth moves.
Use --audit-only to re-evaluate the geometry, force and swept-pose witnesses.
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import tempfile

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

import clearance
import motion
import sections
import table_asset
from accept import write
from bed_solve import positive_solve
from free_shell import Trial
from mapping import zones
from shell_forces import build, windows
from table import fingerprint
from verify import Shell, area, dot, norm, normal, near, percentile, require, weights, winding


def changes(shell, z):
    """Independent reconstruction in local paper coordinates, y down."""
    paper = shell.uv[shell.flat]
    F = np.linalg.solve(paper[:, 1:] - paper[:, :1], z[shell.t[:, 1:]] - z[shell.t[:, :1]])
    u, v = F.transpose(1, 0, 2)
    kx, ky = shell.law
    k = 0.08 * min(kx, ky)
    work = 0.0
    for direction, stiffness in ((u, kx), (v, ky), ((u + v) / 2**0.5, k), ((u - v) / 2**0.5, k)):
        e = norm(direction) - 1.0
        work += 0.5 * stiffness * shell.area @ (np.where(e < 0, 0.035, 1.0) * e**2)
    work += 0.5 * 25.0 * ky / 290.0 * shell.area @ (dot(u, v) ** 2)
    n = normal(area(z[shell.t]))
    a, b = shell.hinges.T
    c = np.clip(dot(n[a], n[b]), -1.0, 1.0)
    require(c.min() > -1.0, "folding back onto a neighbouring face")
    bend = 2.0 * shell.k @ ((1.0 - c) / (1.0 + c))
    J = norm(np.cross(u, v))
    guard = 0.5 * 750 * shell.area @ (np.minimum(J - 0.28, 0.0) ** 2)
    guard -= 650 * shell.area @ (np.minimum(J - 0.1, 0.0) ** 2 * np.log(J / 0.1))
    size = np.linalg.svd(F, compute_uv=False)[:, 0] - 1.0
    theta = np.degrees(np.arccos(c))
    turn = dot(n, normal(area(shell.initial[shell.t])))
    drift = norm(z - shell.initial)
    return dict(
        energyTerms=[float(work), float(bend), float(guard)],
        peak=float(size.max()),
        peakFace=int(size.argmax()),
        p95=float(percentile(size, shell.area)),
        overHalf=int((size > 0.5).sum()),
        peakAngleDeg=float(theta.max()),
        angleP99Deg=float(np.percentile(theta, 99)),
        maxAngleFaces=shell.hinges[theta.argmax()].tolist(),
        above120Deg=int((theta > 120).sum()),
        turnedPast90=int((turn <= 0).sum()),
        minAreaRatio=float(J.min()),
        movedMaxMm=float(drift.max()),
        movedP95Mm=float(percentile(drift, shell.mass)),
    )


def balance(shell, z):
    """True second derivative of the smooth branch, tested after equilibrium."""
    e, g, report, H = shell.ev(z, hessian=True, exact=True)
    require(
        np.isfinite(e) and min(report["bodyGapCapped"], report["selfGapCapped"]) > 0,
        "infeasible surface contact",
    )
    current = changes(shell, z)
    near(current["energyTerms"], report["components"][:3], "independent discrete shell", 1.0e-5)
    K = shell.config
    stats, forces, _ = shell.contact.query(z, [K.bodyMm, K.clothMm, K.barrier, shell.eps])
    reaction = -forces[0]
    near(stats[:, 1], report["components"][-2:], "contact energy")
    gravity = np.zeros_like(z)
    gravity[:, 1] = shell.load
    net = gravity - reaction
    near(g.sum(0), net.sum(0), "unaccounted applied forces", 1.0e-5)
    moment = np.cross(z - z.mean(0), net).sum(0)
    near(np.cross(z - z.mean(0), g).sum(0), moment, "unaccounted torque", 1.0e-4)
    weight = shell.load.sum()
    require(norm(reaction).sum() <= stats[0, 2] + 1.0e-5, "inconsistent component load")
    test = dict(passed=False, shift=None)
    sym = abs(H - H.T).max()
    require(sym <= 1.0e-5, "asymmetric mobile tangent")
    for shift in (1.0e-10, 1.0e-8, 1.0e-6, 1.0e-4, 0.01, 1.0, 100.0):
        try:
            delta = positive_solve(H + shift * shell.R, g)
        except ArithmeticError:
            continue
        peak = norm(delta).max()
        test = dict(
            passed=bool(shift <= 1.0e-6 and peak < 0.05),
            tangentAsymmetry=float(sym),
            shift=shift,
            incrementMaxMm=float(peak),
        )
        break
    restored = report["relativeToWeight"] < 0.01 and report["forceError"] <= 0.005
    report.update(
        weightN=float(weight / 1000.0),
        verticalReactionN=float(reaction[:, 1].sum() / 1000.0),
        resultantN=(reaction.sum(0) / 1000.0).tolist(),
        netMomentNmm=(moment / 1000.0).tolist(),
        hessian=test,
        balanced=bool(restored),
        stationary=bool(restored and test["passed"]),
    )
    return report, current, reaction


def sweep(shell, guard, start, end, *, counts_only=False):
    a, b = start[shell.t], end[shell.t]
    low = motion.orientation(a, b, normal(area(a)))
    test = motion.sweep(
        guard.lib, start, shell.t, end, shell.ax, guard, depth=18, counts_only=counts_only
    )
    good = bool(low.min() > 1.0e-10 and not any(q["unresolved"] for q in test.values()))
    return dict(passed=good, orientedDoubleAreaMin=float(low.min()), **test)


def compress(shell, guard, states):
    """Build a smaller independent path, never a time history."""
    output = [states[0]]

    def push(i, j):
        if sweep(shell, guard, states[i], states[j], counts_only=True)["passed"]:
            output.append(states[j])
        else:
            require(j - i > 1, "cannot certify a continuous release")
            mid = (i + j) // 2
            push(i, mid)
            push(mid, j)

    if len(states) > 1:
        push(0, len(states) - 1)
    return np.stack(output)


def geometry(shell, guard, z):
    garment = Shell(guard.lib, z, shell.t)
    inside = winding(guard.x[0], z, shell.t)
    require(
        garment.hits(guard) == garment.hits() == 0 and abs(inside - 1.0) < 1.0e-6,
        "released shell intersects or does not surround the mandrel",
    )
    return dict(
        bodyHits=0,
        selfHits=0,
        winding=float(inside),
        areasPositive=bool(norm(area(z[shell.t])).min() > 0),
    )


def patches(shell, z, force, source, model):
    """Scalar support force per deformed patch area, integrated by vertex.

    The support law acts on triangular features. Assigning its nodal loads
    back to skin zones is a discretization diagnostic, not skin pressure.
    """
    body = shell.contact.body
    ref = np.fromfile(model / "default.body", "<f4").astype(float) * 1000.0
    faces = np.fromfile(model / "tri.raw", "<u4")
    require(
        np.array_equal(ref, body.x.ravel()) and np.array_equal(faces, body.t.ravel()),
        "wrong reference",
    )
    labels = np.fromfile(model / "zones.raw", np.uint8)
    region = labels[body.nearest(z)[0]]
    f = norm(force)
    m = weights(z, shell.t)
    reaction = f / m
    support = np.asarray(source["closed"]["normalLoadKPaPerNode"])
    initial_m = weights(shell.initial, shell.t)

    def zone(ids):
        require(np.any(ids), "missing material region")
        return dict(
            areaMm2=float(m[ids].sum()),
            supportN=float(f[ids].sum() / 1000),
            meanKPa=float(f[ids].sum() / m[ids].sum()),
            p95KPa=percentile(reaction[ids], m[ids]),
            peakKPa=float(reaction[ids].max()),
            initialProxyP95KPa=percentile(support[ids], initial_m[ids]),
        )

    out = dict(
        whole=zone(m > 0),
        groups={key: zone(region == i) for i, key in enumerate(zones) if (region == i).any()},
    )
    ids = shell.t.ravel()
    neighbours = np.roll(shell.t, 1, axis=1).ravel()
    graph = sp.csr_matrix((norm(z[ids] - z[neighbours]), (ids, neighbours)), shape=(len(z), len(z)))
    hot = int(reaction.argmax())
    length = dijkstra(graph, indices=hot, limit=20.0)
    out.update(
        peakId=hot,
        peakZone=zones[region[hot]],
        peakXYZmm=z[hot].tolist(),
        patches={str(mm): zone(length <= mm) for mm in (5, 10, 20)},
    )
    return out, labels


def moving_skin_patches(body, labels, fields):
    """Find the worst mean, which need not surround the worst node."""
    widths = (5, 10, 20, 25)
    x, t = body.x, body.t
    field = fields[t]
    scan = windows(body, field, widths)
    nodes = weights(x, t)
    areas = norm(area(x[t]))
    a, b = t.ravel(), np.roll(t, 1, axis=1).ravel()
    graph = sp.csr_matrix((norm(x[a] - x[b]), (a, b)), shape=(len(x), len(x)))
    require(graph.nnz == t.size, "nonmanifold skin graph")
    measurements = {}
    for r, sample in zip(widths, scan.transpose(1, 0, 2)):
        values = sample[:, 1] / sample[:, 0]
        hot = int(values.argmax())
        # Independent all-face reconstruction of the maximizing disk.
        raw = dijkstra(graph, indices=hot)[t]
        order = np.argsort(raw, axis=1)
        d = np.take_along_axis(raw, order, axis=1)
        f = np.take_along_axis(field, order, axis=1)
        lo, mid, hi = d.T
        patch = np.where(mid <= r, areas, 0.0)
        integral = patch * f.mean(axis=1)
        for mask, i, j, sign in [
            ((lo < r) & (r < mid), 0, 2, 1.0),
            ((mid <= r) & (r < hi), 2, 0, -1.0),
        ]:
            a, b = d[mask], f[mask]
            u = (r - a[:, i]) / (a[:, 1] - a[:, i])
            v = (r - a[:, i]) / (a[:, j] - a[:, i])
            part = sign * areas[mask] * u * v
            patch[mask] += part
            integral[mask] += part * (
                b[:, i] + (u * (b[:, 1] - b[:, i]) + v * (b[:, j] - b[:, i])) / 3.0
            )
        near([patch.sum(), integral.sum()], sample[hot], "moving pressure patch", 1.0e-7)
        weight = np.bincount(labels, patch)
        measurements[str(r)] = dict(
            radiusMm=r,
            node=hot,
            xyzMm=x[hot].tolist(),
            region=zones[weight.argmax()],
            areaMm2=float(patch.sum()),
            scalarN=float(integral.sum() / 1000.0),
            maxKPa=float(values[hot]),
            p95KPa=percentile(values, nodes),
            centres=len(values),
        )
    return measurements


def skin_reactions(shell, z, labels):
    """Resolve the equal and opposite loads onto the actual mandrel.

    Forces are integrated on the contacting skin triangles, without
    transferring nearest cloth-vertex labels. Pressure units refer to
    support per undeformed rigid-mesh area, not to soft-tissue pressure.
    """
    body = shell.contact.body
    x, t = body.x, body.t
    K = shell.config
    stats, forces, _, applied = shell.contact.query(
        z, [K.bodyMm, K.clothMm, K.barrier, shell.eps], skin=True
    )
    require(len(labels) == len(t) and labels.max() < len(zones), "missing body regions")
    pressure = applied[:, :, 3]
    f = applied[:, :, :3]
    require(
        np.isfinite(applied).all()
        and np.all(pressure >= 0.0)
        and np.all(norm(f) <= pressure + 1.0e-6),
        "nonconservative contact",
    )
    totals = f.sum((0, 1))
    force_error = norm(totals - forces[0].sum(0))
    origin = x.mean(0)
    moment = np.cross(x[t] - origin, f).sum((0, 1)) - np.cross(z - origin, forces[0]).sum(0)
    near(pressure.sum(), stats[0, 2], "scalar reaction", 1.0e-5)
    require(force_error < 1.0e-5 and norm(moment) < 0.001, "mandrel action / reaction mismatch")
    m = norm(area(x[t]))
    # A contact point on an edge can have either incident face as its
    # storage address. Assemble onto vertices first, then divide by their
    # lumped areas. This makes patch and region integrals independent of
    # those addresses and keeps the total scalar support unchanged.
    scalar = np.bincount(t.ravel(), pressure.ravel(), minlength=len(x))
    vector = np.stack(
        [np.bincount(t.ravel(), f[:, :, i].ravel(), minlength=len(x)) for i in range(3)], axis=1
    )
    mass = weights(x, t)
    face_force = m * (scalar / mass)[t].mean(1)
    mean_vector = (vector / mass[:, None])[t].mean(1)
    inward = -m * dot(normal(area(x[t])), mean_vector)
    near((m[:, None] * mean_vector).sum(0), totals, "mandrel quadrature", 1.0e-6)

    def region(ids):
        F = face_force[ids]
        A = m[ids]
        require(len(F) > 0 and np.all(A > 0.0), "empty mandrel patch")
        cosine = inward[ids]
        return dict(
            areaMm2=float(A.sum()),
            scalarN=float(F.sum() / 1000.0),
            signedNormalN=float(cosine.sum() / 1000.0),
            loadedAreaFraction=float(A[F > 0].sum() / A.sum()),
            meanKPa=float(F.sum() / A.sum()),
            p95KPa=percentile(F / A, A),
            peakKPa=float((F / A).max()),
            normalMeanKPa=float(cosine.sum() / A.sum()),
        )

    out = dict(
        whole=region(m > 0),
        groups={key: region(labels == j) for j, key in enumerate(zones) if np.any(labels == j)},
        actionReactionErrorN=float(force_error / 1000.0),
        momentErrorNmm=float(norm(moment) / 1000.0),
        resultantN=(totals / 1000.0).tolist(),
        pressureVerified=False,
    )
    # Report nodal extrema as well as integrated support.
    hot = int(np.argmax(scalar / mass))
    u, v = t.ravel(), np.roll(t, -1, axis=1).ravel()
    graph = sp.csr_matrix((norm(x[u] - x[v]), (u, v)), shape=(len(x), len(x)))
    lengths = dijkstra(graph, indices=hot, limit=25.0)
    near(scalar.sum(), face_force.sum(), "skin quadrature")
    patches = {}
    for radius in (5, 10, 20, 25):
        nodes = lengths <= radius
        a = float(mass[nodes].sum())
        q = float(scalar[nodes].sum())
        patches[str(radius)] = dict(
            vertices=int(nodes.sum()), areaMm2=a, scalarN=q / 1000.0, meanKPa=q / a
        )
    touched = np.flatnonzero(np.any(t == hot, axis=1))
    out.update(
        movingWindows=moving_skin_patches(body, labels, scalar / mass),
        peakNode=hot,
        peakXYZmm=x[hot].tolist(),
        peakZone=zones[labels[touched[face_force[touched].argmax()]]],
        nodePeakKPa=float(scalar[hot] / mass[hot]),
        patches=patches,
    )
    return out


def proof(trial, case, shell, guard, states, model, *, replay=False):
    require(
        len(states) >= 2 and np.array_equal(states[0], shell.initial) and np.isfinite(states).all(),
        "stale release input",
    )
    z = states[-1]
    require(
        z.shape == shell.initial.shape and z.flags.c_contiguous and z.dtype == np.float64,
        "released coordinates",
    )
    path = [sweep(shell, guard, a, b) for a, b in zip(states, states[1:])]
    require(all(p["passed"] for p in path), "broken release path")
    matches = dict(T=shell.t, parents=np.arange(len(shell.t)), b=np.array([], np.int32))
    standing = case.with_suffix(".glb")
    asset = case.with_suffix(".release.glb")
    if not replay:
        table_asset.encode(trial, matches, z, standing, asset, release=True)
    packed, export = table_asset.verify(trial, matches, z, asset, standing, release=True)
    export["geometry"] = geometry(shell, guard, packed)
    shape = geometry(shell, guard, z)
    forces, change, load = balance(shell, z)
    readings, labels = patches(shell, z, load, trial, model)
    skin = skin_reactions(shell, z, labels)
    near(skin["resultantN"], -np.asarray(forces["resultantN"]), "unbalanced contact field", 1.0e-8)
    cover = clearance.enclose(Shell(guard.lib, z, shell.t), guard.x[guard.t], labels)
    cover.update(groups=dict(zip(zones, cover["groups"], strict=True)))
    before = sections.measure(trial)
    after = sections.measure(trial, additional_pose=z)
    rows = {}
    for name, q in after["sections"].items():
        minimum = 0.03 if name == "neck" or "-" in name else 0.05
        old = before["sections"][name]
        ankle = trial.get("format") in ("ZF-SEWN-3", "ZF-SEWN-4") and name in ("ankle-L", "ankle-R")
        rows[name] = dict(
            tightAnkle=bool(ankle and 0.18 < q["extension"] <= 0.5),
            minimum=minimum,
            initial=old["extension"],
            final=q["extension"],
            gauges=q["gauges"],
            skinMm=q["skinMm"],
            wornMm=q["wornMm"],
            relaxedMm=q["relaxedMm"],
            initialRestMm=old["relaxedMm"],
            maxInPlaneGapMm=q["maxInPlaneGapMm"],
            tensionNPerM=q["tensionNPerM"],
            passed=minimum <= q["extension"] <= (0.5 if ankle else 0.18),
        )
    issues = [k for k, u in rows.items() if not u["passed"]]
    routes = None
    if trial.get("format") == "ZF-SEWN-4":
        from route_audit import follow

        routes = follow(trial, guard.x, shell.t, shell.initial, z, shell=guard)
    return dict(
        routes=routes,
        path=path,
        geometry=shape,
        initial=changes(shell, shell.initial),
        after=change,
        forces=forces,
        contact=readings,
        skin=skin,
        coverage=cover,
        sections=rows,
        failedSections=issues,
        asset=export,
        assetSHA256=fingerprint(asset),
        equilibrium=forces["stationary"],
        boundedStretch=change["overHalf"] == 0,
        allGaugesInRange=not issues,
        fixedClothNodes=0,
        frozenBodyPlanes=0,
        friction=0.0,
        digitalPass=None,
        pressureVerified=False,
        productionReady=False,
    )


def save(path, states, data):
    target = path.with_suffix(".part")
    with target.open("wb") as handle:
        np.savez_compressed(
            handle, poses=states, trace=json.dumps(data, separators=(",", ":"), allow_nan=False)
        )
    target.replace(path)


def run(case, model, limit, replay, more):
    def file(suffix):
        return case.with_suffix("." + suffix)

    trial = json.loads(file("trial.json").read_text())
    r = trial["report"]
    require(
        r["fabric"] == "CL02"
        and r["mode"] == "balanced"
        and r["backingKPaPerMm"] == 0.0
        and not r["customBody"]
        and r["digitalPass"],
        "expected the previously checked contact-only state",
    )
    with tempfile.TemporaryDirectory() as folder:
        guardlib = motion.engine(folder)
        shell = Trial(trial, build(folder))
        guard = Shell(guardlib, *shell.mandrel)
        knobs = dict(
            inputs={k: fingerprint(file(k)) for k in ("trial.json", "glb")},
            template=r["template"],
            parameters=asdict(shell.config),
        )
        target = file("release.npz")
        if replay or more:
            with np.load(target, allow_pickle=False) as stored:
                states = stored["poses"]
                log = json.loads(str(stored["trace"]))
            require(
                log["controls"] == knobs and np.array_equal(states[0], shell.initial),
                "unrelated release",
            )
        else:
            log = dict(controls=knobs, steps=[])
            states = shell.initial[None]
        if not replay:
            write(file("release.json"), dict(status="incomplete", productionReady=False))
            batch = []

            def update(z, s, k):
                nonlocal states, batch
                batch.append(z)
                log["steps"].append(s)
                if len(batch) == 48:
                    span = compress(shell, guard, [states[-1], *batch])
                    states = np.concatenate((states, span[1:]))
                    batch = []
                    save(target, states, log)

            shell.relax(states[-1], limit, guard, update)
            if batch:
                states = np.concatenate((states, compress(shell, guard, [states[-1], *batch])[1:]))
            states = compress(shell, guard, states)
            save(target, states, log)
        trace = log["steps"]
        require(
            trace
            and all(
                s["motionChecks"] > 0
                and s["energyDecrease"] > 0
                and 0.0 < s["stageStep"] <= 1.0
                and 0.0 < s["smooth"] <= shell.config.smoothMm
                for s in trace
            ),
            "unverified release update",
        )
        shell.eps = trace[-1]["smooth"]
        report = proof(trial, case, shell, guard, states, model, replay=replay)
        for key in (
            "energy",
            "relativeToWeight",
            "forceError",
            "bodyGapCapped",
            "selfGapCapped",
            "motionMm",
        ):
            near(report["forces"][key], trace[-1][key], "inconsistent replay " + key, 1.0e-7)
        report.update(**knobs, iterations=len(trace), posesSHA256=fingerprint(target))
        write(file("release.json"), report)
        print("Released", case, report["equilibrium"], report["failedSections"], flush=True)
        return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prefix", type=Path)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--steps", type=int, default=620)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--audit-only", action="store_true")
    mode.add_argument("--continue-solve", action="store_true")
    cli = p.parse_args()
    result = run(cli.prefix, cli.model, cli.steps, cli.audit_only, cli.continue_solve)
    if not result["equilibrium"]:
        raise SystemExit("Free equilibrium not verified. See release.json.")

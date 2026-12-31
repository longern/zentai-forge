"""Local, double-condition shape optimization. Runs after a new unconstrained solve."""

import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
from scipy.sparse import eye

from bands import Bands
from calibration import Conditions, Paper
from equilibrium import Coupled, Settings, cases
from optimize import minim
from tape import Tape
from verify import build_native, require


def optimize(source, folder, dst, *, contact=False):
    """Predict material corrections using both backing conditions and both phases.

    Restrict the search direction, preconditioner and gradient to the same
    material support. Whole-garment elasticity and contact responses are
    retained. This leaves unrelated grading controls bit-for-bit identical.
    """
    p = Paper(Path(source))
    options = dict(
        shift=0.00135,
        goal=8.6,
        motion=0.095,
        slip_weight=420.0,
        slip_start=10.25,
        ridge=0.0013,
        peak=385.0,
        high_peak=456000.0,
        limit=1.342,
        seam=950.0,
        feed=0.07,
        smoothing=1.72,
        stretch_cost=150.0,
        iterations=86,
        band_mean=650.0,
        band_target=1.094,
        band_low=1.066,
        band_high=1.121,
        tape_weight=6800.0,
        tape_low=1.045,
        tape_high=1.127,
        margin_weight=1720.0,
        margin_mm=1.77,
        rim=1080.0,
        rim_span=21.0,
        rim_size=0.012,
        rim_fan=1.5,
        outline_goal=40.0,
        outline_weight=0.015,
        outline_peak=21.0,
        gap_weight=0.015,
        load_weight=0.082,
    )
    if contact:
        options.update(
            iterations=110,
            limit=1.323,
            peak=490,
            high_peak=622000,
            motion=0.10,
            slip_weight=330,
            slip_start=10.0,
            rim=1230,
            outline_goal=39,
            outline_weight=0.022,
            outline_peak=38,
        )
    cfg = Settings(**options)
    with tempfile.TemporaryDirectory() as work:
        lib = build_native(work, motion=False)
        data = Conditions(folder, p, lib)
        # Stop in the lower calf. The body and the pose are never optimization variables.
        mask = data.rest[p.weld, 1] < 0.212 * np.ptp(data.body.x[:, 1])
        selected = np.flatnonzero(np.repeat(mask, 2))
        ref = data.reference
        bands = Bands(data.body, p, data.poses[0], cfg)
        models = []
        for m, P, levels in cases(data, p, eye(len(p.xy), format="csr"), cfg, True, contact):
            if levels:
                m.tape = Tape(data.body, m.z, p)
            # Torso section residuals have no support down here. Keep the
            # actual ankle and calf measurements in the band and tape costs.
            models.append((m, P, []))
        cp = Coupled(p, models, cfg, ref, bands)

        def extend(u):
            v = np.zeros(p.xy.size)
            v[selected] = u
            return v

        def fn(u):
            value, g = cp.cost(extend(u))
            return value, g[selected]

        start = np.zeros(len(selected))
        old = fn(start)[0]
        changes, e = minim(
            fn,
            start,
            lambda g: cp.solve(extend(g))[selected],
            cfg.iterations,
            tol=1e-4,
            maxmem=25,
            verbose=True,
        )
        require(np.isfinite(e) and e <= old, "invalid equilibrium update")
        result = p.xy + extend(changes).reshape(-1, 2)
        return p.store(
            Path(dst),
            result,
            dict(
                source=data.files,
                settings=asdict(cfg),
                before=old,
                after=e,
                contact=contact,
                tape=True,
            ),
            p.block["header"]["id"],
        )


def balance_webs(source, level, dst):
    """Bring high local strain from a junction refinement back to its parent.

    Use both open and closed states for both support conditions. The inverse
    maps fine principal directions through the recorded midpoint operator.
    Only material inside geodesic hand regions is free to change. Contact
    planes, seam positions and vertex correspondences remain unchanged.
    """
    import json

    from accept import read, root
    from fit_digits import zone
    from relief import Inverse

    p = Paper(source)
    sample = read(level, "balanced")
    r = sample["report"]
    require(
        r["mode"] == "balanced" and r["fabric"] == "CL02" and not r["customBody"],
        "expected a neutral pair on the refined paper",
    )
    contact = sample["contact"]
    body = np.asarray(contact["bodyXYZ"]).reshape(-1, 3)
    faces = np.asarray(contact["bodyIndex"]).reshape(-1, 3)
    tips = json.loads((root / "src/engine/fingertips.json").read_text())
    weights = zone(p, body, faces, [tip["vertex"] for tip in tips], 0.62, 0.94)
    inverse = Inverse(p.block, [level], reach=9.0)
    candidate, history = inverse.propose(p.xy.copy(), target=1.36)
    displacement = (candidate - p.xy) * weights[:, None]
    return p.store(
        dst,
        p.xy + displacement,
        {"refinementHistory": history},
        p.block["header"]["id"],
    )

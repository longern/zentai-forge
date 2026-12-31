"""Develop a new fit on the original charts, then replay without CAD constraints."""

import gzip
import struct
from pathlib import Path

import numpy as np

from block import attached_position
from calibration import Paper
from relief import jacobian
from verify import Shell, norm, planar_audit, require

from .conform import lift, register_patch
from .foot import Foot
from .glove import targets
from .refit import balance, foot_weights


def store(p, body, y, z, q, dst):
    source = p.source
    require(source.resolve() != Path(dst).resolve(), "use a new file")
    b = p.block
    # Keep all chart addresses. Rebind displaced cloth nodes to
    # the new closest skin triangles before solving any contact trial.
    v = b["header"]["paperNodes"]
    n = b["header"]["sewnNodes"]
    changed = norm(y - z) > 1.0e-10
    idx, pos, w = body.nearest(z[changed])
    attach = b["triangleAndWeights"].reshape(-1, 3).copy()
    attach[changed] = np.c_[idx, w[:, 1:]]
    offset = b["offsetXYZ"].reshape(-1, 3).copy()
    offset[changed] = z[changed] - pos
    data = bytearray(gzip.decompress(source.read_bytes()))
    a = 12 + struct.unpack_from("<I", data, 8)[0] + 16 * v
    require(not b["header"].get("balancedBits"), "expected production mesh")
    data[a : a + 8 * v] = q.astype("<f4").tobytes()
    a += 8 * v
    data[a : a + 12 * n] = offset.astype("<f4").tobytes()
    data[a + 12 * n : a + 24 * n] = attach.astype("<f4").tobytes()
    Path(dst).write_bytes(gzip.compress(bytes(data), compresslevel=9, mtime=0))
    test = Paper(dst)
    for key in ["index", "referencePx", "local", "paperToSewn", "panelPerFace"]:
        require(np.array_equal(test.block[key], b[key]), key + " changed")
    require(
        np.array_equal(p.links, test.links) and b["header"] == test.block["header"],
        "changed seam graph",
    )
    placed = attached_position(test.block, body.x, body.t)
    require(norm(placed - z).max() < 1.0e-4, "bad stored registration")
    shell = Shell(body.lib, placed.astype(np.float32).astype(float), p.surface)
    require(not shell.hits() and not shell.hits(body), "crossed registration")
    owners = np.full(v, -1)
    owners[test.tri] = test.block["panelPerFace"][:, None]
    xy = test.xy
    _, area = jacobian(xy, test.tri)
    spacing = norm(xy[p.links[:, :, 0]] - xy[p.links[:, :, 1]])
    feed = (spacing.max(1) / spacing.min(1) - 1).max()
    topo = planar_audit(p.links.reshape(-1, 2), xy, owners)
    print("paper audit", topo, "max feed", feed, "area", area.sum(), flush=True)
    require(not any(topo.values()) and feed <= 0.15, "net not admissible")
    return test


def fit_feet(p, x, t, lib, cycles=3, *, show=False):
    """Alternate the initial placement and the inverse material fit."""
    body = Shell(lib, x, t)
    initial = attached_position(p.block, x, t)
    y = initial.copy()
    q = p.xy.copy()
    active = np.zeros(len(q))
    for side in "LR":
        f = Foot(x, t, side)
        active += foot_weights(p, initial, side, f.L)
        y = register_patch(lib, p, x, t, initial, side, start=y, show=show)
    for _ in range(cycles):
        q = balance(p, active, y, start=q, show=show)
        for side in "LR":
            y = register_patch(lib, p, x, t, initial, side, start=y, paper=q, steps=10, show=show)
    moved = norm(y - initial) > 1.0e-10
    y = lift(lib, body, p.surface, y, moved, show=show)
    q = balance(
        p, active, y, start=q, show=show, bar=33.0, floor=0.795, goal=0.943, feed=72.0, steps=150
    )
    return y, q


def fit_hands(p, body, y, show=False):
    """Turn each distal compartment as a unit and recover a local flat metric."""
    u, field = targets(p, body.x, body.t, y, show=show)
    v = lift(body.lib, body, p.surface, u, field > 0, show=show, clearance=0.20)
    q = balance(
        p,
        field[p.weld],
        v,
        goal=0.95,
        ridge=0.02,
        bar=20.0,
        floor=0.8,
        rim=1.1,
        reg=0.22,
        feed=37.0,
        rawtether=0.0,
        steps=85,
        show=show,
    )
    return v - y, q - p.xy


def wrap(source, model, out, lib, verbose=False):
    """Construct a registered draft. Retain all source stations and pairings."""
    out.mkdir(parents=True, exist_ok=True)
    p = Paper(source)
    x = np.fromfile(model / "default.body", "<f4").reshape(-1, 3).astype(float) * 1000
    t = np.fromfile(model / "tri.raw", "<u4").reshape(-1, 3).astype(int)
    body = Shell(lib, x, t)
    y = attached_position(p.block, x, t)
    shell, q = fit_feet(p, x, t, lib, show=verbose)
    # Read the stored precision back, to audit each local step separately.
    feet = store(p, body, y, shell, q, out / "feet.zfsew")
    position = attached_position(feet.block, x, t)
    spatial, flat = fit_hands(p, body, y, verbose)
    require(norm(position - y)[norm(spatial) > 0].max() < 1e-6, "overlap in spatial support")
    require(np.all(feet.xy[norm(flat) > 0] == p.xy[norm(flat) > 0]), "overlap in paper support")
    return store(p, body, y, position + spatial, feet.xy + flat, out / "registered.zfsew")

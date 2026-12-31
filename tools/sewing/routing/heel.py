"""Reduce conical folds formed by closing the two heel darts."""

import numpy as np
from scipy.spatial import cKDTree

from accept import compare, read
from block import validate_export
from calibration import Paper
from verify import dot, require

from .refit import balance


class DartAngles:
    """Penalize concentrated curvature at a dart without fixing its apex in 3D.

    The two oriented sides meet on the paper. The inside fabric angle is
    2*pi minus the missing sector. Closing a large sector makes a sharp
    cone even though lengths match. Use a soft target, leaving the actual
    angle to the membrane, rim, neighbour-clearance and feed objectives.
    """

    def __init__(self, xy, paths, target, weight):
        corners = []
        for path in paths:
            near, tip = path.reshape(-1, 2)[-2:]
            a, b = near
            o = tip[0]
            require(o == tip[1] and a != b, "expected a dart ending at a single apex")
            u, v = xy[[a, b]] - xy[o]
            cross = u[0] * v[1] - u[1] * v[0]
            require(abs(cross) > 1e-8, "degenerate dart")
            if cross < 0:
                a, b = b, a
            corners.append([o, a, b])
        self.c = np.asarray(corners)
        require(np.unique(self.c).size == self.c.size, "overlapping dart corners")
        self.target = np.deg2rad(target)
        self.weight = weight

    def __call__(self, q, grad):
        o, a, b = self.c.T
        u, v = (q[self.c[:, 1:]] - q[self.c[:, :1]]).transpose(1, 0, 2)
        angle = np.mod(np.arctan2(v[:, 0] * u[:, 1] - v[:, 1] * u[:, 0], dot(u, v)), 2 * np.pi)
        delta = angle - self.target
        force = self.weight * delta
        da = (u[:, ::-1] * [-1, 1]) * (force / dot(u, u))[:, None]
        db = (v[:, ::-1] * [1, -1]) * (force / dot(v, v))[:, None]
        grad[a] += da
        grad[b] += db
        grad[o] -= da + db
        return 0.5 * force @ delta


def ease_heels(source, pair, webs, dst):
    """Use the free trial for lift-off. Keep contact-tangential sliding.

    Web and heel adjustments are computed from the same parent. Their
    material supports must be disjoint. No cloth vertex is pinned in the
    subsequent complete trial, including both dart tips.
    """
    p, adjusted = Paper(source), Paper(webs)
    p.check_correspondence(adjusted)
    supported, free = (read(pair, key) for key in ("balanced", "free"))
    compare(supported, free)
    for case in (supported, free):
        validate_export(p.block, case)
        r = case["report"]
        require(
            r["mode"] == "balanced"
            and r["fabric"] == "CL02"
            and not r.get("adjustment")
            and not r["customBody"]
            and r["lineNPerMPerMm"] == 180,
            "expected two neutral trials on the base paper",
        )
    placed = np.asarray(free["contact"]["placedXYZ"]).reshape(-1, 3)
    normal = np.asarray(free["contact"]["tangentNormals"]).reshape(-1, 3)
    closed = np.asarray(free["closed"]["xyz"]).reshape(-1, 3)
    paths = [v for key, v in p.block["seams"] if key.startswith("heel-")]
    require(len(paths) == 2, "expected a pair of heel darts")
    settings = dict(target=295, weight=135)
    angles = DartAngles(p.xy, paths, **settings)
    tips = p.weld[angles.c[:, 0]]
    distance = cKDTree(placed[tips]).query(placed)[0]
    # Only the last centimetre is fully mobile. Blend into the existing net.
    u = np.clip((39 - distance[p.weld]) / (39 - 10), 0, 1)
    field = u * u * (3 - 2 * u)
    require(np.array_equal(p.xy[field > 0], adjusted.xy[field > 0]), "heel already edited")
    lift = dot(closed - placed, normal)
    goal = closed - np.maximum(lift, 0)[:, None] * normal
    q = balance(
        p,
        field,
        goal,
        goal=0.924,
        ridge=0.004,
        reg=0.066,
        rawtether=0,
        rim=2.0,
        bar=60,
        floor=0.792,
        steps=85,
        feed=60,
        dart_penalty=angles,
    )
    return adjusted.store(
        dst,
        adjusted.xy + (q - p.xy),
        dict(anglePenalty=settings, liftMm=lift[tips].tolist()),
        p.block["header"]["id"],
    )

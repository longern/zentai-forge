"""Put paired finger seams on the lateral faces by a smooth twist of
whole distal cross sections. Do not move an isolated sewing point."""

import json

import numpy as np
from scipy.ndimage import gaussian_filter1d

from accept import root
from finger_sections import frame
from fit_digits import tip_distances
from verify import norm, normal, require, section_segments


def smooth(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


def intersect(line, lv):
    a, b = line[:-1], line[1:]
    k = (a[:, 1] <= lv) != (b[:, 1] <= lv)
    require(k.sum() == 1, "ambiguous digit seam")
    a, b = a[k][0], b[k][0]
    return a + (b - a) * (lv - a[1]) / (b[1] - a[1])


def targets(p, x, t, y, amount=0.79, end=0.855, full=0.39, show=False):
    tags = json.loads((root / "src/engine/fingertips.json").read_text())
    tips = x[[v["vertex"] for v in tags]]
    skin = tip_distances(x, t, [v["vertex"] for v in tags])
    names = [(v["side"], v["finger"]) for v in tags]
    path = {k: p.weld[v.reshape(-1, 2)[:, 0]] for k, v in p.block["seams"]}
    ids = [
        path[("thumb" if j == 0 else "finger" + str(2 * (4 - j))) + "-" + s][-1] for s, j in names
    ]
    cloth = tip_distances(y, p.surface, ids)
    current = cloth.argmin(0)
    owner = np.partition(cloth, 1, axis=0)
    separation = owner[1] - owner[0]
    result = y.copy()
    field = np.zeros(len(y))
    for i, (s, j) in enumerate(names):
        # A self-closing thumb has a single seam and no opposing rails.
        if not j:
            continue
        tip = tips[i]
        lateral = tips[names.index((s, 1))] - tips[names.index((s, 4))]
        origin, R = frame(x[skin[i] < 47.0], tip)
        axis = R[:, 1]
        u = normal(lateral - axis * (axis @ lateral))
        M = np.column_stack((u, axis, np.cross(u, axis)))
        z = (y - origin) @ M
        paths = [z[path["finger" + str(2 * (4 - j) + k) + "-" + s]] for k in [0, 1]]
        depth = min(-paths[0][0, 1], -paths[1][-1, 1])
        require(depth > 34, "unresolved web")
        rows = []
        # Locate the connected sleeve around the finger, never a nearby finger.
        tr = p.surface
        # All triangles crossing the plane are needed to establish that a contour
        # is closed. No cut inside the narrow finger web is used.
        for h in np.linspace(5, 0.82 * depth, 11):
            _, segments, _ = section_segments(z, tr, z, tr, -h, through=[0, 0])
            a = segments[:, 0][:, [0, 2]]
            centre = (a.min(0) + a.max(0)) * 0.5
            size = (a.max(0) - a.min(0)) * 0.5
            require(size.min() > 1, "missing finger compartment")
            e = np.array([intersect(q, -h)[[0, 2]] for q in paths])
            unit = (e - centre) / size
            span = unit[1] - unit[0]
            ang = -np.arctan2(span[1], span[0])
            rows.append([h, *centre, *size, ang])
        rows = np.array(rows)
        rows[:, 5] = np.unwrap(rows[:, 5])
        rows[:, 1:] = gaussian_filter1d(rows[:, 1:], 1.3, axis=0, mode="nearest")
        active = (current == i) & (-z[:, 1] < depth * end) & (separation > 0)
        d = -z[active, 1]
        window = smooth((depth * end - d) / (depth * (end - full))) * smooth(
            separation[active] / 17.0
        )
        pars = np.stack([np.interp(d, rows[:, 0], a) for a in rows.T[1:]], axis=-1)
        ctr = pars[:, :2]
        radius = pars[:, 2:4]
        angle = pars[:, 4] * amount * window
        a, b = ((z[active][:, [0, 2]] - ctr) / radius).T
        out = np.column_stack(
            [a * np.cos(angle) - b * np.sin(angle), a * np.sin(angle) + b * np.cos(angle)]
        )
        q = z[active].copy()
        q[:, [0, 2]] = ctr + radius * out
        result[active] = q @ M.T + origin
        field[active] = window
        if show:
            print(
                "glove",
                s,
                j,
                "length",
                round(depth, 1),
                "deg",
                np.degrees(angle).mean().round(1),
                "mm",
                norm(result[active] - y[active]).max().round(2),
                flush=True,
            )
    return result, field

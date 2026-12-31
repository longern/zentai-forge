"""Anatomical candidates on an upright, Y-up mandrel (mm)."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from verify import norm, require


def section(x, t, axis, level):
    h = x[:, axis]
    a, b = t.ravel(), np.roll(t, -1, axis=1).ravel()
    cross = (h[a] <= level) & (h[b] > level)
    a, b = a[cross], b[cross]
    return x[a] + (x[b] - x[a]) * ((level - h[a]) / (h[b] - h[a]))[:, None]


def station(q, s):
    d = np.r_[0.0, np.cumsum(norm(np.diff(q, axis=0)))]
    return np.stack([np.interp(np.asarray(s) * d[-1], d, k) for k in q.T], axis=-1)


def proportional(q):
    d = np.r_[0.0, np.cumsum(norm(np.diff(q, axis=0)))]
    return d / d[-1]


def extreme(q, d, soft):
    """Smoothed extremal point, in mm, on a section of the skin."""
    require(len(q) > 0, "empty anatomical cross section")
    a = q @ np.array(d)
    return np.average(q, axis=0, weights=np.exp((a - np.max(a)) / soft))


class Foot:
    """Standing foot in a lateral, up, toe-facing orthonormal frame."""

    def __init__(self, x, t, side):
        s = 1 if side == "R" else -1
        H = np.ptp(x[:, 1])
        subset = x[s * x[:, 0] > 0]
        y0 = np.min(subset[:, 1])
        low = subset[subset[:, 1] < y0 + H * 0.017][:, [0, 2]]
        axis = np.linalg.eigh(np.cov(low.T))[1][:, -1]
        require(abs(axis[1]) > abs(axis[0]), "standing foot must point forward")
        axis *= np.sign(axis[1])
        self.R = np.array([[s * axis[1], 0, -s * axis[0]], [0, 1, 0], [axis[0], 0, axis[1]]]).T
        heel = subset[subset[:, 1] < y0 + H * 0.05] @ self.R
        self.L = np.ptp(heel[:, 2])
        self.origin = np.array([heel[:, 0].mean(), y0, heel[:, 2].min()])
        self.x = self.world(x)
        visible = (s * x[:, 0] > 0) & (x[:, 1] < y0 + 2 * self.L)
        self.t = t[visible[t].all(1)]

    def world(self, points):
        return points @ self.R - self.origin

    def back(self, p):
        return (p + self.origin) @ self.R.T

    def slice(self, axis, r):
        pts = section(self.x, self.t, axis, self.L * r)
        if axis == 2:
            pts = pts[pts[:, 1] < self.L * 0.315]
        return pts

    def rail(self, side, height=0.53, dip=0.19, back=-0.19, clearance=0.17):
        L = self.L
        soft = 0.0033 * L
        # Around the heel both borders divide at the inseam, leaving the
        # two lips of the dart to close along the Achilles.
        path = []
        for u in np.linspace(0, 1, 15):
            ang = back * (1 - u) + side * 1.32 * u
            q = self.slice(1, height * (1 - u) + 0.175 * u)
            path.append(extreme(q, [np.sin(ang), 0, -np.cos(ang)], soft))
        for r in np.linspace(0.185, 0.975, 50):
            q = self.slice(2, r)
            # Clearance measured against this section, never a fixed world y.
            # Only raise a rail close to the underside. Seek the first
            # support direction clearing the band, bounding the upward turn.
            minimum = q[:, 1].min() + clearance * np.ptp(q[:, 0])
            point = extreme(q, [side, -dip, 0], soft)
            if point[1] < minimum:
                low, high = -dip, 0.30
                for _ in range(12):
                    angle = 0.5 * (low + high)
                    point = extreme(q, [side, angle, 0], soft)
                    if point[1] < minimum:
                        low = angle
                    else:
                        high = angle
            path.append(point)
        tip = self.x[(self.x[:, 1] < 0.18 * L) & (self.x[:, 2] > 0.8 * L)]
        path.append(extreme(tip, [0, 0.12, 1], soft))
        samples = station(np.array(path), np.linspace(0, 1, 130))
        out = gaussian_filter1d(samples, 2.6, axis=0, mode="nearest")
        out[0] = path[0]
        out[-1] = path[-1]
        return self.back(out)

    def guides(self, paths, side, height=0.53, dip=0.19, back=-0.19, clearance=0.17):
        targets = {}
        for sign, k in [(1, "footOuter"), (-1, "footInner")]:
            a = paths[k + "-" + side]
            if sign < 0:
                a = a[::-1]
            rail = self.rail(sign, height, dip, back, clearance)
            targets[k] = (a, rail)
        if "heel-" + side in paths:
            rear = np.stack(
                [
                    extreme(
                        self.slice(1, height - r), [np.sin(back), 0, -np.cos(back)], 0.0033 * self.L
                    )
                    for r in np.linspace(0, 0.173, 16)
                ]
            )
            targets["heel"] = (paths["heel-" + side], self.back(rear))
        return targets

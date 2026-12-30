"""A scale-independent pose guide for flattening the sleeve.

The mean of a partial palm seam need not lie on the central axis of the
forearm. Fit that axis to the perimeter centroids of the solved garment.
Twist is a geometric prior for choosing the front/back fold. It does not
enter the resting paper, standing equilibrium, or contact approximation.
"""

from dataclasses import dataclass
import numpy as np


def check(ok, message):
    if not ok:
        raise ValueError(message)


def unit(x):
    size = np.linalg.norm(x)
    check(size > 1e-8, "undefined forearm axis")
    return x / size


def sections(triangles, points, origin, axis, stations):
    """Intersect planes orthogonal to axis with the closed sleeve tube.

    Integrate the first and second moments exactly along the polygon edges.
    A ring crossing the end of the chart is unusable. A missing or split
    section is never closed with an artificial chord.
    """
    d = (points - origin) @ axis
    edges = np.stack([triangles, np.roll(triangles, -1, axis=1)], axis=2)
    u, v = edges.transpose(2, 0, 1)
    centers = np.full((len(stations), 3), np.nan)
    length = np.zeros(len(stations))
    second = np.zeros(len(stations))
    for i, level in enumerate(stations):
        hit = (d[u] < level) != (d[v] < level)
        cut = edges[hit]
        if len(cut) < 6:
            continue
        # Every cut edge occurs twice. The hit edges of a face are paired
        # in face order. Confirm the intersection is a single component.
        _, labels, counts = np.unique(
            np.sort(cut, axis=1), axis=0, return_inverse=True, return_counts=True
        )
        if np.any(counts != 2):
            continue
        adj = [[] for _ in counts]
        for a, b in labels.reshape(-1, 2):
            adj[a].append(b)
            adj[b].append(a)
        seen = set()
        here, prev = 0, -1
        while here not in seen:
            seen.add(here)
            a, b = adj[here]
            here, prev = (b if a == prev else a), here
        if here != 0 or len(seen) != len(adj):
            continue
        a, b = cut.T
        x = points[a] + ((level - d[a]) / (d[b] - d[a]))[:, None] * (points[b] - points[a])
        start, end = x.reshape(-1, 2, 3).transpose(1, 0, 2)
        mid = (start + end) * 0.5
        h = np.linalg.norm(start - end, axis=1)
        if h.sum() < 1.0e-7:
            continue
        center = np.average(mid, axis=0, weights=h)
        centers[i] = center
        length[i] = h.sum()
        second[i] = h @ (((mid - center) ** 2).sum(1) + h**2 / 12)
    return centers, length, second


@dataclass
class Frame:
    origin: np.ndarray
    direction: np.ndarray
    stations: np.ndarray
    moment: np.ndarray
    guide: dict

    def twist(self, points):
        """Minimize integrated squared circumferential shear of a tube.

        For a rigid rotation of each section, the added tangential slope
        is radius times the derivative of twist. This quadratic surrogate
        gives d(theta)/ds proportional to the reciprocal polar moment.
        Hold moments constant beyond the first and last valid sections.
        """
        s = np.unique(np.r_[self.stations, 0.0, -self.guide["spanMm"]])
        inertia = np.interp(s, self.stations, self.moment)
        # Piecewise constant mean polar moment on each interval.
        cumulative = np.r_[0.0, np.cumsum(2 * np.diff(s) / (inertia[1:] + inertia[:-1]))]
        return np.interp((points - self.origin) @ self.direction, s, cumulative / cumulative[-1])


def frame(triangles, points, wrist, hand, span):
    check(np.isfinite(span) and span > 0, "invalid forearm span")
    axis = unit(hand)
    # Avoid entering the palm chart and the elbow. Use the same fraction
    # of the underarm seam chord at every size.
    station = -np.linspace(0.98, 0.13, 16) * span
    for iteration in range(5):
        q, h, m = sections(triangles, points, wrist, axis, station)
        ok = (h > 0) & (m > 0)
        check(ok.sum() >= 12 and ok[:3].any() and ok[-3:].any(), "incomplete forearm sections")
        x = q[ok]
        s = station[ok]
        slope, pivot = np.polyfit(s, x, 1)
        if not iteration:
            before = np.linalg.norm(x - wrist - s[:, None] * axis, axis=1)
        if iteration < 4:
            axis = unit(slope)
    after = np.linalg.norm(x - pivot - s[:, None] * axis, axis=1)
    check(abs((pivot - wrist) @ axis) < 1.0e-6, "axis moved longitudinally")
    meta = dict(
        sections=len(s),
        spanMm=float(span),
        stationsMm=s.tolist(),
        lengthsMm=h[ok].tolist(),
        momentMm3=m[ok].tolist(),
        priorOffsetMm=before.tolist(),
        axisResidualMm=after.tolist(),
        originMm=pivot.tolist(),
        axis=axis.tolist(),
    )
    return Frame(pivot, axis, s, m[ok], meta)

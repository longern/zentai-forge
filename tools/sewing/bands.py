"""Guide inverse grading by cloth perimeters around the body.

Use the supported trial to locate material paths, including intervals
straddling different pieces. Freeze only these correspondences for one
proposal. The next simulation finds its own intersections, including
without the backing. The target is the taut in-plane body hull plus an
allowance for the radial clearance, independent of wrinkles in this trial.
"""

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags, eye, kron, vstack

from sections import planes, outline
from verify import norm, require, section_segments


def stencil(z, t, flat, faces, height, n):
    """Map paper coordinates to signed 2-D spans cut through the triangles."""
    h = z[t[faces], 1]
    i, u = np.nonzero((h < height) != (np.roll(h, -1, axis=1) < height))
    v = (u + 1) % 3
    require(np.array_equal(i, np.arange(len(faces)).repeat(2)), "broken band")
    w = (height - h[i, u]) / (h[i, v] - h[i, u])
    rows = i.repeat(2)
    a = flat[faces[i]]
    cols = np.c_[a[np.arange(len(i)), u], a[np.arange(len(i)), v]].ravel()
    values = np.c_[1.0 - w, w]
    values[::2] *= -1.0
    return coo_matrix((values.ravel(), (rows, cols)), shape=(len(faces), n)).tocsr()


def gauges(body, pitch=18.0):
    # All paired limb guides come from the body. Interpolate intermediate
    # planes between neighbours. Extend past the narrow extremity until
    # the section widens into the hand/foot. Do not follow separate digits.
    guides = {name: (c, A) for name, c, A, _ in planes(body.x)}
    for suffix in ("-L", "-R"):
        for names in (
            ("wrist", "forearm", "elbow", "bicep"),
            ("ankle", "calf", "knee", "midThigh", "thigh"),
        ):
            path = [guides[key + suffix] for key in names]
            c, A = path[0]
            x = (body.x - c) @ A
            _, skin, _ = section_segments(x, body.t, x, body.t, 0.0, through=[0.0, 0.0])
            perimeter = outline(skin[:, 0][:, [0, 2]])[1]
            for i in range(1, 1 + int(0.32 * perimeter / pitch)):
                level = -pitch * i
                _, skin, _ = section_segments(x, body.t, x, body.t, level, through=[0.0, 0.0])
                if outline(skin[:, 0][:, [0, 2]])[1] > perimeter * 1.23:
                    break
                yield (c + A[:, 1] * level, A)
            for (c, A), (d, B) in zip(path, path[1:]):
                count = int(np.ceil(norm(c - d) / pitch))
                for u in np.arange(count) / count:
                    # Polar factor for a smoothly rotated, orthonormal frame.
                    U, _, V = np.linalg.svd(A + u * (B - A))
                    yield c + u * (d - c), U @ V
            yield path[-1]
    yield guides["neck"]


def matrices(body, p, points, clearance):
    bounds = []
    maps = []
    for c, A in gauges(body):
        x = (body.x - c) @ A
        z = (points - c) @ A
        _, bare, _ = section_segments(x, body.t, x, body.t, 0.0, through=[0.0, 0.0])
        faces, _, planar = section_segments(z, p.surface, p.xy, p.tri, 0.0, through=[0.0, 0.0])
        M = stencil(z, p.surface, p.tri, faces, 0.0, len(p.xy))
        require(
            np.max(np.abs(norm(M @ p.xy) - norm(planar[:, 0] - planar[:, 1]))) < 1.0e-7,
            "limb stencil",
        )
        maps.append(M)
        bounds.append(outline(bare[:, 0][:, [0, 2]])[1] + 2.0 * np.pi * clearance)
    offsets = np.r_[0, np.cumsum([m.shape[0] for m in maps])]
    N = offsets[-1]
    return (
        vstack(maps, format="csr"),
        csr_matrix((np.ones(N), np.arange(N), offsets), shape=(len(bounds), N)),
        np.array(bounds),
    )


class Bands:
    def __init__(self, body, p, points, settings):
        self.D, self.sum, self.length = matrices(body, p, points, settings.band_clearance)

    def fit(self, xy, s):
        e = self.D @ xy
        size = norm(e)
        b = self.sum @ size
        rest = b / self.length
        err = rest - 1.0 / s.band_target
        extra = rest - np.clip(rest, 1.0 / s.band_high, 1.0 / s.band_low)
        value = 0.5 * s.band_mean * self.length @ (err**2 + 3.0 * extra**2)
        gradient = self.sum.T @ (s.band_mean * (err + 3.0 * extra))
        return value, self.D.T @ (e * (gradient / np.maximum(size, 1.0e-10))[:, None])

    def metric(self, xy, s):
        # Local membrane approximation for the line integral. Use a
        # diagonal upper bound with no dense ring-to-ring couplings.
        weight = s.band_mean * 0.20 / np.maximum(norm(self.D @ xy), 1.0e-4)
        return kron(self.D.T @ diags(weight) @ self.D, eye(2), format="csr")


class Margins:
    """Conservative half-planes for nearby, disjoint paper edges.

    The closest line between two disjoint segments separates the whole
    pair in 2D. Penalize crossing this separator in relative coordinates.
    Common translations are free. Rebuild the axes after each full solve.
    This is a soft guide only. The independent intersection test still applies.
    """

    def __init__(self, p, width, reach=12.0):
        from scipy.spatial import cKDTree

        edge = p.links.reshape(-1, 2)
        x = p.xy
        u, v = x[edge].transpose(1, 0, 2)
        c = (u + v) * 0.5
        r = norm(u - v) * 0.5
        pairs = cKDTree(c).query_pairs(2 * r.max() + reach, output_type="ndarray")
        i, j = pairs.T
        a, b = edge[i].T
        h, k = edge[j].T
        keep = (norm(c[i] - c[j]) < reach + r[i] + r[j]) & (a != h) & (a != k) & (b != h) & (b != k)
        i, j = i[keep], j[keep]

        def closest(w, u, v):
            t = v - u
            q = w - u
            s = np.sum(q * t, axis=1) / np.sum(t * t, axis=1)
            return q - t * np.clip(s, 0.0, 1.0)[:, None]

        sep = np.stack(
            [
                closest(u[i], u[j], v[j]),
                closest(v[i], u[j], v[j]),
                -closest(u[j], u[i], v[i]),
                -closest(v[j], u[i], v[i]),
            ],
            axis=1,
        )
        d = sep[np.arange(len(i)), np.argmin(norm(sep), axis=1)]
        radius = norm(d)
        require((radius > 1.0e-6).all(), "touching input paper edges")
        axis = d / radius[:, None]
        a = edge[i][:, [0, 0, 1, 1]].ravel()
        b = edge[j][:, [0, 1, 0, 1]].ravel()
        row = np.repeat(np.arange(len(a)), 4)
        col = (2 * np.c_[a, b][:, :, None] + np.arange(2)).ravel()
        N = np.repeat(axis, 4, axis=0)
        data = np.c_[N, -N].ravel()
        A = coo_matrix((data, (row, col)), shape=(len(a), x.size)).tocsr()
        dist = A @ x.ravel()
        require(np.min(dist - radius.repeat(4), initial=0.0) > -1.0e-6, "no initial separating line")
        use = radius.repeat(4) < reach
        self.A = A[use]
        self.slack = (dist - np.minimum(width, 0.87 * radius.repeat(4)))[use]

    def cost(self, w, stiffness):
        deficit = np.minimum(0.0, self.slack + self.A @ w)
        return 0.5 * stiffness * (deficit @ deficit), stiffness * (self.A.T @ deficit)

    def metric(self, stiffness):
        n = self.A[self.slack < 1.25]
        return (n.T @ n) * (0.14 * stiffness)

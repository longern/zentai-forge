"""Material-design gradients for contact and large normal loads.

Clearance uses closest points, with no imposed anatomical region or vertex
IDs. A fixed active feature gives its one-sided derivative. The independent
test recomputes nearest points everywhere, including triangle interiors.
The normal force proxy is differentiated with fixed reference normals and
the actual deformed area. Neither objective defines a pressure safety test.
"""

import numpy as np
import scipy.sparse as sp

from tangent import block_diag, material_derivative
from verify import area, dot, norm, normal, membrane_stress, weights, Shell


def traction_tangent(F, law):
    """Exact 6 by 6 tangent of the reported tensile and shear stress.

    Unlike the guide to equilibrium this includes the indefinite shear
    term and excludes the numerical compression and fold terms.
    """
    kx, ky = law
    bias = min(law) * 0.08
    H = np.zeros((len(F), 6, 6))
    for k, w in zip(
        (kx, ky, bias, bias), np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, -1.0]])
    ):
        v = normal(w)
        x = F.transpose(0, 2, 1) @ v
        s = norm(x)
        inv = 1 / np.maximum(s, 1.0)
        h = (
            np.eye(3) * (1 - inv)[:, None, None]
            + x[:, :, None] * x[:, None, :] * (inv**3)[:, None, None]
        )
        h *= ((s > 1.0) * k)[:, None, None]
        H += (h[:, None, :, None, :] * (v[:, None] * v[None, :])[None, :, None, :, None]).reshape(
            -1, 6, 6
        )
    swap = np.roll(np.eye(6), 3, axis=0)
    V = F[:, ::-1].reshape(-1, 6)
    H += (25 * ky / 290) * (
        V[:, :, None] * V[:, None, :] + dot(F[:, 0], F[:, 1])[:, None, None] * swap
    )
    return H


def area_derivative(t, z):
    triangle = z[t]
    edge = np.roll(triangle, -1, axis=1) - np.roll(triangle, 1, axis=1)
    grad = np.cross(edge, normal(area(triangle))[:, None, :]) * 0.5
    rows = np.arange(len(t)).repeat(9)
    cols = (3 * t[:, :, None] + np.arange(3)).ravel()
    cells = sp.coo_matrix((grad.ravel(), (rows, cols)), shape=(len(t), z.size)).tocsr()
    return (
        sp.coo_matrix(
            (np.full(t.size, 1 / 3), (t.ravel(), np.arange(len(t)).repeat(3))), shape=(len(z), len(t))
        ).tocsr()
        @ cells
    )


def load_derivative(t, z, n, F, a, r, G, law=(395.0, 290.0)):
    """Return signed load and its spatial and paper Jacobians."""
    H = traction_tangent(F, law)
    P = membrane_stress(F, law)
    A = weights(z, t)
    component = block_diag(n[:, None, :]) @ r.T @ sp.diags(np.repeat(a, 6))
    load = (component @ P.ravel()) / A
    inv = sp.diags(1 / A)
    space = inv @ (component @ block_diag(H) @ r - sp.diags(load) @ area_derivative(t, z))
    paper = inv @ component @ block_diag(material_derivative(F, P, H)) @ G
    return load, space, paper


def gap_derivative(x, z, t, nearest):
    """Project the closest triangle velocity onto the shortest segment."""
    faces, p, weights = nearest
    d = p - x
    gap = norm(d)
    direction = d / np.maximum(1.0e-9, gap)[:, None]
    rows = np.arange(len(x)).repeat(9)
    cols = (t[faces, :, None] * 3 + np.arange(3)).ravel()
    derivative = (weights[:, :, None] * direction[:, None, :]).ravel()
    return gap, sp.coo_matrix((derivative, (rows, cols)), shape=(len(x), z.size)).tocsr()


class SurfaceCost:
    def __init__(self, body, t, z, n, F, a, r, G):
        layer = Shell(body.lib, z, t)
        self.bodyarea = weights(body.x, body.t)
        self.area = weights(z, t)
        self.gap, self.S = gap_derivative(body.x, z, t, layer.nearest(body.x))
        self.load, self.Z, self.Q = load_derivative(t, z, n, F, a, r, G)

    def eval(self, dz, dp, settings):
        x, y = dz.ravel(), dp.ravel()
        gap = np.maximum(self.gap + self.S @ x - settings.gap_goal, 0.0)
        load = np.maximum(self.load + self.Z @ x + self.Q @ y - settings.load_goal, 0.0)
        # A smooth linear tail avoids forcing a membrane into the deepest
        # concavities. Quadrature areas are fixed during one proposal.
        scale = np.sqrt(1.0 + (gap / 3.0) ** 2)
        gap_mass = settings.gap_weight * self.bodyarea
        wl = settings.load_weight * self.area * load
        energy = gap_mass @ ((gap**2) / (1 + scale)) + 0.5 * (wl @ load)
        dx = self.S.T @ (gap_mass * gap / scale) + self.Z.T @ wl
        dq = self.Q.T @ wl
        return energy, dx.reshape(dz.shape), dq.reshape(dp.shape)

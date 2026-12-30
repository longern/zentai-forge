"""Geometric second derivatives for the two-disc height experiment."""

import numpy as np
from verify import norm, dot


def skew(x):
    out = np.zeros((len(x), 3, 3))
    out[:, 0, 1] = -x[:, 2]
    out[:, 0, 2] = x[:, 1]
    out[:, 1, 2] = -x[:, 0]
    return out - out.transpose(0, 2, 1)


def elastic_curvature(table, F):
    """Part of the membrane and bending Hessian omitted in the PSD metric."""
    q = len(F)
    u, v = F.transpose(1, 0, 2)
    kx, ky = table.law
    k = 0.08 * min(kx, ky)
    # Geometric stiffness of the compressed fibres can be negative.
    blocks = np.zeros((q, 2, 2))
    for a, b, c in ((1.0, 0.0, kx), (0.0, 1.0, ky), (2**-0.5, 2**-0.5, k), (2**-0.5, -(2**-0.5), k)):
        S = 0.035 * c * np.minimum(0.0, 1.0 - 1.0 / norm(a * u + b * v))
        blocks += S[:, None, None] * np.array([[a * a, a * b], [a * b, b * b]])
    shear = (25.0 * ky / 290.0) * dot(u, v)
    blocks[:, 0, 1] += shear
    blocks[:, 1, 0] += shear
    unit = np.eye(3)
    H = (blocks[:, :, None, :, None] * unit[None, None, :, None, :]).reshape(q, 6, 6)
    if ky != 290.0:
        flip = F[:, ::-1].reshape(-1, 6)
        H += (25.0 * ky / 290.0 - 25.0) * flip[:, None, :] * flip[:, :, None]
    H *= table.area[:, None, None]
    # Differentiate the cross product in the signed area and crease terms.
    normal = np.cross(u, v)
    L = norm(normal)
    J = table.s * normal[:, 2] if table.s is not None else L
    dj = 750.0 * np.minimum(0.0, J - 0.28)
    delta = np.maximum(0.1 - J, 0.0)
    dj += 650.0 * delta * (2.0 * np.log(J / 0.1) - delta / J)
    n = normal / L[:, None]
    a, b = table.hinges.T
    delta = n[a] - n[b]
    if table.s is None:
        denom = 1.0 - 0.25 * dot(delta, delta)
        t = (table.k / denom**2)[:, None] * delta
    else:
        t = table.k[:, None] * delta
    G = np.zeros_like(n)
    np.add.at(G, a, t)
    np.add.at(G, b, -t)
    radial = dot(G, n)
    tang = G - n * radial[:, None]
    m = tang / L[:, None]
    if table.s is None:
        m += n * (table.area * dj)[:, None]
    else:
        m[:, 2] += table.area * table.s * dj
    U = skew(m)
    H[:, 3:, :3] += U
    H[:, :3, 3:] -= U
    # D2 [ G . (X/|X|) ] in area-vector space.
    K = (
        radial[:, None, None] * (unit - n[:, :, None] * n[:, None, :])
        + tang[:, None, :] * n[:, :, None]
        + tang[:, :, None] * n[:, None, :]
    )
    B = np.concatenate([-skew(v), skew(u)], axis=2) / L[:, None, None]
    if table.s is None:
        # Hessian of the unconstrained 3D area norm. B includes 1/L.
        K -= (table.area * dj * L)[:, None, None] * (unit - n[:, :, None] * n[:, None, :])
    H -= B.transpose(0, 2, 1) @ K @ B
    return H

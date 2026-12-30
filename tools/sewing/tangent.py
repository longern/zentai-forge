"""Stress and a positive semidefinite tangent for local design updates.

The tangent omits compressive and indefinite geometric curvature, which
are ill-conditioned in a membrane with no thickness. This approximation
is used only for material proposals, never for the nonlinear trial.
"""

import numpy as np
import scipy.sparse as sp
from verify import norm, dot


def block_diag(d):
    n = len(d)
    return sp.bsr_matrix(
        (d, np.arange(n), np.arange(n + 1)), shape=(n * d.shape[1], n * d.shape[2])
    ).tocsr()


def hessian(F, normals, kx=395.0, ky=290.0):
    """Stress and positive semi-definite tangent for the inverse update.

    Keep the actual axial, shear and area stress. Drop compressive
    curvature and indefinite geometric terms from the preconditioner.
    The outer loop re-solves the original nonlinear membrane.
    """
    Q = len(F)
    H = np.zeros((Q, 6, 6))
    P = np.zeros_like(F)
    I = np.eye(3)

    def add(dir, stiff):
        d = F.transpose(0, 2, 1) @ dir
        L = np.maximum(norm(d), 1.0e-6)
        coeff = stiff * np.where(L < 1.0, 0.035, 1.0)
        P[:] += dir[None, :, None] * d[:, None, :] * (coeff * (1 - 1 / L))[:, None, None]
        tang = (
            I[None, :, :] * (np.maximum(0, 1.0 - 1.0 / L))[:, None, None]
            + d[:, :, None] * d[:, None, :] / L[:, None, None] ** 3
        )
        A = coeff[:, None, None] * tang
        vec = dir[:, None] * dir[None, :]
        H[:] += (A[:, None, :, None, :] * vec[None, :, None, :, None]).reshape(-1, 6, 6)

    add(np.array([1.0, 0]), kx)
    add(np.array([0, 1.0]), ky)
    for sign in (-1, 1):
        add(np.array([1, sign]) / 2**0.5, min(kx, ky) * 0.08)
    V = F[:, ::-1].reshape(-1, 6)
    P += F[:, ::-1] * (25 * dot(F[:, 0], F[:, 1]))[:, None, None]
    H += 25.0 * V[:, :, None] * V[:, None, :]
    u, v = F.transpose(1, 0, 2)
    area = dot(np.cross(u, v), normals)
    active = area < 0.28
    g = np.stack((np.cross(v, normals), np.cross(normals, u)), 1)
    P += g * (750.0 * np.minimum(0, area - 0.28))[:, None, None]
    d = g.reshape(-1, 6)[active]
    H[active] += 750.0 * d[:, :, None] * d[:, None, :]
    return P, H


def material_derivative(F, P, H):
    """Derivative of the element force per unit original area.

    With E the gradient of the paper change, the area differential is
    tr(E), the variation of the shape gradient is -G E^T, and the
    variation of the deformation is -E F. H is the stress tangent.
    """
    U = np.empty((len(F), 6, 4))
    for k, J in enumerate(np.eye(4).reshape(-1, 2, 2)):
        v = np.trace(J) * P - J.T @ P
        U[:, :, k] = v.reshape(-1, 6) - (H @ (J @ F).reshape(-1, 6, 1))[:, :, 0]
    return U

"""Sparse search metric for the independent gravity and table check.

A tangent is never used to certify the result. It supplies a descent
direction to a line search on the full nonlinear table potential. This
avoids using stiff nodal pins to keep thin folds apart.
"""

import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from equilibrium import basis
from bed_curvature import elastic_curvature
from tangent import hessian, block_diag
from verify import dot, norm, require


def contact_rim(z, rim, exact=False):
    """Positive radial curvature of the 2D outline barrier."""
    h = 0.32
    p = z[rim, :2]
    q = np.roll(p, -1, axis=0)
    mid = (p + q) * 0.5
    reach = norm(p - mid)
    pairs = cKDTree(mid).query_ball_tree(cKDTree(p), reach.max() + h)
    lengths = np.fromiter(map(len, pairs), int, len(p))
    a = np.repeat(np.arange(len(p)), lengths)
    j = np.concatenate(pairs).astype(int)
    b = (a + 1) % len(p)
    keep = (j != a) & (j != b) & (norm(p[j] - mid[a]) < reach[a] + h)
    j, a, b = j[keep], a[keep], b[keep]
    edge = p[b] - p[a]
    u = p[j] - p[a]
    t = np.clip(dot(u, edge) / dot(edge, edge), 0.0, 1.0)
    r = u - t[:, None] * edge
    size = norm(r)
    small = size < h
    require(np.all(size > 0), "intersecting rim")
    L = size[small]
    v = r[small] / L[:, None]
    delta = (h - L) / L
    k = 8.0 * 275.0 * (-2.0 * np.log(L / h) + 4.0 * delta + delta**2)
    ids = rim[np.c_[j, a, b][small]]
    coeff = np.c_[np.ones(len(L)), t[small] - 1.0, -t[small]]
    indices = 3 * ids[:, :, None] + np.array([0, 1])
    if exact:
        if not len(k):
            return sp.csr_matrix((z.size, z.size))
        # The outline integral visits each pair of nonadjacent edges
        # once. Count both occurrences of a point-segment term unless
        # one incident edge was skipped because of adjacency.
        count = (
            2
            - ((j[small] + 1) % len(p) == a[small]).astype(int)
            - ((j[small] - 1) % len(p) == b[small])
        )
        slope = 8.0 * 275.0 * (h - L) * (2.0 * np.log(L / h) - delta)
        n = v[:, :, None] * v[:, None, :]
        H = k[:, None, None] * n + (slope / L)[:, None, None] * (np.eye(2) - n)
        blocks = (
            H[:, None, :, None, :] * coeff[:, :, None, None, None] * coeff[:, None, None, :, None]
        )
        blocks = blocks.reshape(-1, 6, 6)
        inner = (t[small] > 0.0) & (t[small] < 1.0)
        # Schur complement for a closest point sliding within the edge.
        e = edge[small]
        D = (
            r[small, None, :] * np.array([0.0, 1.0, -1.0])[None, :, None]
            - e[:, None, :] * coeff[:, :, None]
        ).reshape(-1, 6)
        ratio = np.where(inner, slope / L / dot(e, e), 0.0)
        blocks -= (D[:, :, None] * D[:, None, :]) * ratio[:, None, None]
        blocks *= count[:, None, None]
        idx = indices.reshape(-1, 6)
        return sp.coo_matrix(
            (blocks.ravel(), (np.repeat(idx, 6, axis=1).ravel(), np.tile(idx, (1, 6)).ravel())),
            shape=(z.size, z.size),
        ).tocsr()
    scale = np.sqrt(k)[:, None, None] * coeff[:, :, None] * v[:, None, :]
    return sp.csr_matrix(
        (scale.ravel(), indices.ravel(), np.arange(len(ids) + 1) * 6), shape=(len(ids), z.size)
    )


def hinge_response(F):
    """Derivative of normalized cross products. F has two row vectors."""
    n = np.cross(F[:, 0], F[:, 1])
    n /= norm(n)[:, None]
    reciprocal = np.linalg.solve(F @ F.transpose(0, 2, 1), F)
    return (-reciprocal[:, :, :, None] * n[:, None, None, :]).transpose(0, 2, 1, 3).reshape(-1, 3, 6)


def strains(table, z):
    t = table.t
    F = table.g.transpose(0, 2, 1) @ (z[t] - z[t[:, :1]])
    normal = np.cross(F[:, 0], F[:, 1])
    if table.s is None:
        J = norm(normal)
        d = normal / J[:, None]
    else:
        d = np.zeros((len(F), 3))
        d[:, 2] = table.s
        J = normal[:, 2] * table.s
    _, H = hessian(F, d, *table.law)
    small = J < 0.1
    ratio = (0.1 - J[small]) / J[small]
    coeff = 650.0 * (-2.0 * np.log(J[small] / 0.1) + 4.0 * ratio + ratio**2)
    S = F[small]
    D = d[small]
    delta = np.c_[np.cross(S[:, 1], D), np.cross(D, S[:, 0])]
    H[small] += coeff[:, None, None] * delta[:, :, None] * delta[:, None, :]
    return F, H


def elastic_response(table, z, bend=True, *, exact=False):
    """Common in-plane and bending stiffness of the shell and table studies."""
    F, H = strains(table, z)
    direction = sp.kron(basis(table.g, table.t), sp.eye(3), format="csr")
    blocks = H * table.area[:, None, None]
    if exact:
        require(bend, "curvature includes bending")
        blocks += elastic_curvature(table, F)
    A = direction.T @ block_diag(blocks) @ direction
    if bend:
        J = block_diag(hinge_response(F)) @ direction
        i = np.arange(len(table.k))
        if table.s is None:
            n = np.cross(F[:, 0], F[:, 1])
            n /= norm(n)[:, None]
            a, b = table.hinges.T
            delta = n[a] - n[b]
            denom = 1.0 - 0.25 * dot(delta, delta)
            weight = np.sqrt(table.k) / denom
        else:
            weight = np.sqrt(table.k)
        diff = sp.coo_matrix(
            (
                np.repeat(weight, 2) * np.tile([1.0, -1.0], len(i)),
                (np.repeat(i, 2), table.hinges.ravel()),
            ),
            shape=(len(i), len(F)),
        ).tocsr()
        B = sp.kron(diff, sp.eye(3), format="csr") @ J
        A += B.T @ B
        if table.s is None:
            # Second derivative in 1-cos(theta). The factor already
            # present in B is sqrt(k) / cos²(theta/2).
            V = (
                sp.csr_matrix(
                    (
                        (delta / np.sqrt(denom[:, None])).ravel(),
                        np.arange(3 * len(i)),
                        np.arange(len(i) + 1) * 3,
                    ),
                    shape=(len(i), 3 * len(i)),
                )
                @ B
            )
            A += V.T @ V
            del V
        del B, J
    return A


def metric(table, z, shift=0.004, bend=True, *, exact=False):
    """Positive search matrix or actual second variation on a smooth branch.

    Set exact=True and shift=0 to remove all numerical step terms.
    Contact switches and fibre tension transitions are one-sided.
    """
    A = elastic_response(table, z, bend, exact=exact)
    if exact:
        A += table.tangent(z, exact=True)
        A += contact_rim(z, table.rim, exact=True)
    else:
        rows = table.tangent(z)
        A += rows.T @ rows
        del rows
        S = contact_rim(z, table.rim)
        A += S.T @ S
    base = table.config.ground
    if table.fixture is not None:
        A += table.fixture.tangent
    core = base * table.config.minimum_fraction
    K = table.config.contact
    extra = np.zeros_like(z)
    extra[:, :2] = table.pins[:, None]
    for _ in range(12):
        if z[:, 2].min() > base:
            break
        extra[:, 2] += K * table.bottom * (z[:, 2] <= base + 1.0e-10)
        base = core + 0.5 * (base - core)
        K *= 32.0
    # The regularizer is applied to increments only. The free plate may
    # translate and rotate in the table plane. Stabilize these null modes
    # without adding loads or changing the equilibrium equations.
    A += sp.diags((extra + table.mass[:, None] * shift).ravel())
    A += sp.kron(table.L, sp.eye(3) * ((0.0 if exact else 0.08) + shift * 40.0), format="csr")
    return A

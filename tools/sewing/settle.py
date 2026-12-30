"""Optional low-support grading of a calibrated net (offline, in mm).

The forward states used here are additional loads, not the acceptance
run. They have no elastic position tether and impose only unilateral
body contact. The browser independently assembles the printed metric,
solves seam contact, and checks both stages.
"""

import numpy as np
from fem import apply, diag, dot, guide, laplacian, norm, setup, sla, sp, unit, varea
from grade import cert, guard, px, rows, s0, solve_grade, y0
from register import basis, factorized
from tangent import block_diag, hessian


def transport(s, y, z, xy, r=20, floor=3):
    """Estimate in-plane rest displacement from a moving triangle chart.

    A damped inverse avoids amplifying the least stretched direction.
    Spread the field by solving a screened Laplacian on each panel.
    """
    t = s.ft
    J = setup(xy, t)
    W = J[:, 4]
    M = varea(t, W)
    L = laplacian(len(xy), t, J)
    Z = z[s.w]
    R = y[s.w] - Z
    A = np.minimum(1, np.maximum(0, 1 - floor / np.maximum(1e-6, norm(R))))
    D = Z[t[:, 1:]] - Z[t[:, :1]]
    F = J[:, :4].reshape(-1, 2, 2).transpose(0, 2, 1) @ D
    U = F @ F.transpose(0, 2, 1)
    inverse = np.linalg.solve(U + 0.03 * np.eye(2), F)
    j = np.zeros_like(xy)
    for i in t.T:
        dd = np.einsum("fdk,fk->fd", inverse, R[i])
        np.add.at(j, i, dd * (W / 3 * A[i])[:, None])
    H = diag(M) + r**2 * L
    delta = factorized(H)(j) * [1, -1]
    return delta


def adjoint(s, y, z, xy, r=60, at=11, eps=0.002, step=6):
    """Approximate adjoint for excess travel of the relaxed shell.

    Use a quadratic penalty on currently active normal constraints in
    the adjoint system only. A large displacement in a concavity can
    be normal to the surface and have no useful tangential pull-back.
    In this case the derivative of force balance with respect to the
    paper metric still supplies a correction.
    """
    t = s.ft
    J = setup(xy, t)
    W = J[:, 4]
    M = varea(t, W)
    L = laplacian(len(xy), t, J)
    B = basis(J, t)
    C = basis(J, s.t)
    Z = C @ z
    F = Z.reshape(-1, 2, 3)
    n = s.project(y)[1]
    fn = unit(apply(s.t, n))
    P, H = hessian(F, fn)
    K = sp.kron(C, sp.eye(3), format="csr")
    Mz = varea(s.t, W)
    dist = z - y
    active = dot(dist, n) < 0.2
    support = 60 * n[:, :, None] * n[:, None, :] * active[:, None, None] + np.eye(3) * eps
    A = K.T @ block_diag((H + np.eye(6) * 0.025) * W[:, None, None]) @ K + block_diag(
        support * Mz[:, None, None]
    )
    shift = norm(dist)
    rhs = dist * Mz[:, None] * np.maximum(0.0, 1.0 - at / np.maximum(1.0e-5, shift))[:, None]
    print("hessian", A.nnz, flush=True)
    u = sla.spsolve(A.tocsc(), rhs.ravel()).reshape(-1, 3)
    G = (C @ u).reshape(-1, 2, 3)
    HG = (H @ G.reshape(-1, 6, 1)).reshape(-1, 2, 3)
    # Variation of area, virtual strain and material stress respectively.
    stress = (
        np.eye(2)[None, :, :] * (P * G).sum((1, 2))[:, None, None]
        - P @ G.transpose(0, 2, 1)
        - HG @ F.transpose(0, 2, 1)
    )
    g = B.T @ (stress * W[:, None, None]).reshape(-1, 2)
    smooth = L + diag(M / r**2)
    delta = factorized(smooth)(g) * [1, -1]
    scale = step / max(1e-6, norm(delta).max())
    print("adj", norm(g).max(), norm(delta).max(), scale)
    return delta * scale


def calibrate(steps=6):
    s, y = s0, y0
    original = np.load("pressure12.npz")["xy"]
    xy = original.copy()
    data = list(rows(s, y, original, guide))
    cons = np.stack([v[3].reshape(-1, 2) * [1, -1] for v in data])
    ct = (cons, np.array([v[2] for v in data]))
    fix = guard(s, original)
    # Five in-plane transport passes followed by a damped adjoint
    # correction. No panel-specific displacements or landmark edits.
    for iteration in range(5 + steps):
        print("low support", iteration, flush=True)
        a, z = cert(s, y, xy, px, [(395, 290, 0.0)], steps=1024, line=180.0)
        travel = norm(z - y)
        print(
            "travel", np.percentile(travel, [50, 95, 99, 100]), "nodes >=15mm", (travel >= 15).sum()
        )
        k = iteration - 5
        if k < 0:
            delta = transport(s, y, z, xy, 22.0, 3.0)
            alpha = 0.44
            options = dict(
                lo=[1.485, 1.425, 1.425], maxiter=52, reach=25, step=0.49, bend=0.08, fidelity=0.0004
            )
        else:
            delta = adjoint(s, y, z, xy, 80.0, 11.0, 0.002, 6.0 / (1 + 0.25 * k))
            delta += transport(s, y, z, xy, 19.0, 8.0) * 0.15
            alpha = 1.0
            options = dict(
                lo=[1.463, 1.408, 1.408], maxiter=70, reach=28, step=0.52, bend=0.05, fidelity=0.00015
            )
        while alpha > 0.001:
            candidate = xy + alpha * delta
            try:
                setup(candidate, s.ft)
                break
            except AssertionError:
                alpha *= 0.5
        else:
            raise RuntimeError("inverse update failed to preserve the material orientation")
        xy = solve_grade(
            s, [y, a, z], original, warm=candidate, modifier=fix, constraints=ct, **options
        )
        np.save(f"relaxed{iteration + 1}.npy", xy)
    return xy


if __name__ == "__main__":
    np.save("balanced.npy", calibrate())

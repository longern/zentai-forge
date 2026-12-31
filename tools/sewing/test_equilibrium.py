"""Analytic and directional checks of the coupled paper estimator."""

from types import SimpleNamespace
import unittest

import numpy as np
from scipy.sparse import eye, kron

from equilibrium import (
    Coupled,
    Equilibrium,
    Outline,
    Settings,
    material_derivative,
    maximum_cost,
    springs,
    basis,
)
from relief import jacobian
from surface_cost import load_derivative, gap_derivative, traction_tangent
from verify import membrane_stress, membrane_force, weights, normal, dot


class Linearization(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(38)
        xy = np.array([[0.0, 0.0], [0.1, 20.0], [20.0, 0.0], [8.0, 35.0], [8.0, 55.0], [28.1, 35.0]])
        self.p = SimpleNamespace(
            xy=xy,
            tri=np.array([[0, 1, 2], [3, 4, 5]]),
            weld=np.array([0, 1, 2, 3, 2, 1]),
            links=np.array([[[1, 2], [5, 4]]]),
        )
        self.p.surface = self.p.weld[self.p.tri]
        self.z = np.array([[0.0, 0.0, 0.0], [0.5, 23.0, 0.2], [30.0, 0.4, 0.0], [31.0, 24.0, 0.2]])
        self.n = np.tile([0.0, 0.0, 1.0], (4, 1))
        self.x = self.z - np.array(
            [[12.0, 2.0, 0.0], [12.0, -1.0, 0.2], [3.0, 11.0, 1.0], [-5.0, 13.0, 0.0]]
        )
        self.options = Settings()

    def test_rim_penalty_is_on_stations_and_uses_both_lips(self):
        xy = self.p.xy
        src = xy - 50.0 * self.rng.normal(size=xy.shape)
        cost = Outline(self.p, src)
        delta = self.rng.normal(size=xy.shape)
        value, g = cost.evaluate(delta, self.options)
        self.assertGreater(value, 0)
        np.testing.assert_allclose(g[[0, 3]], 0.0)
        self.assertTrue(np.any(np.linalg.norm(g[[1, 2]], axis=1)))
        self.assertTrue(np.any(np.linalg.norm(g[[5, 4]], axis=1)))
        v = self.rng.normal(size=xy.shape)
        step = 1.0e-5
        fd = (
            cost.evaluate(delta + step * v, self.options)[0]
            - cost.evaluate(delta - step * v, self.options)[0]
        ) / (2 * step)
        np.testing.assert_allclose((g * v).sum(), fd, rtol=1.0e-7)
        cost = Outline(self.p, xy)
        self.assertEqual(cost.evaluate(delta, self.options)[0], 0.0)

    def test_derivative_includes_area_and_shape_gradient(self):
        # Quadratic stress law gives an exact constitutive tangent.
        p, z = self.p, self.z
        q = p.xy
        u = self.rng.normal(size=q.shape)
        g, a = jacobian(q, p.tri)
        F = g.transpose(0, 2, 1) @ z[p.surface]
        N = self.rng.normal(size=(len(F), 6, 6))
        H = N @ N.transpose(0, 2, 1)
        P = self.rng.normal(size=F.shape)
        U = material_derivative(F, P, H)
        change = g.transpose(0, 2, 1) @ u[p.tri]
        grad = (U @ change.reshape(-1, 4, 1)).reshape(F.shape)
        analytic = (g @ grad) * a[:, None, None]

        def stress(q):
            G, A = jacobian(q, p.tri)
            ds = G.transpose(0, 2, 1) @ z[p.surface] - F
            return G @ (P + (H @ ds.reshape(-1, 6, 1)).reshape(F.shape)) * A[:, None, None]

        eps = 1e-5
        fd = (stress(q + eps * u) - stress(q - eps * u)) / (2 * eps)
        np.testing.assert_allclose(analytic, fd, rtol=2e-7, atol=1e-7)

    def test_adjoint_in_both_contact_states(self):
        for backing in (0.0, 1.5):
            solver = Equilibrium(self.p, self.z, self.x, self.n, backing, self.options)
            dp = self.rng.normal(size=self.p.xy.shape)
            dx = self.rng.normal(size=self.x.shape)
            self.assertAlmostEqual(
                (solver.response(dp) * dx).sum(), (solver.adjoint(dx) * dp).sum(), places=7
            )

    def test_common_paper_derivative(self):
        ops = [
            (Equilibrium(self.p, self.z, self.x, self.n, b, self.options), eye(6), [])
            for b in (0.0, 1.5)
        ]
        pair = Coupled(self.p, ops, self.options)
        w = 0.02 * self.rng.normal(size=12)
        u = self.rng.normal(size=12)
        cost, g = pair.cost(w)
        self.assertTrue(np.isfinite(cost) and cost > 0)
        eps = 1.0e-5
        finite = (pair.cost(w + eps * u)[0] - pair.cost(w - eps * u)[0]) / (2 * eps)
        np.testing.assert_allclose(finite, g @ u, rtol=1.0e-6, atol=1.0e-6)

    def test_peak_penalty(self):
        value = np.array([0.2, -3.0, 2.0, 12.0, 7.0, 15.0])
        cost, g = maximum_cost(value, 11.0, 2.5)
        self.assertGreater(cost, 0.0)
        self.assertAlmostEqual(g[0], 0.0)
        self.assertGreater(g[5], g[3])
        d = self.rng.normal(size=len(g))
        step = 1.0e-5
        val = lambda v: maximum_cost(v, 11.0, 2.5)[0]
        self.assertAlmostEqual(
            (val(value + step * d) - val(value - step * d)) / (2 * step), g @ d, places=6
        )
        self.assertEqual(val(value - 5), 0.0)
        self.assertEqual(val(np.array([])), 0.0)

    def test_interval_weights_and_derivatives_on_independent_lips(self):
        q = self.p.xy
        links = np.array([[[1, 2], [5, 4]], [[2, 0], [4, 0]], [[0, 1], [0, 5]]])
        z = self.z[self.p.weld] + self.rng.normal(size=(6, 3))
        line = 180.0
        K, C = springs(links, q, z, line)

        def evaluate(q, z):
            force = np.zeros_like(z)
            for a, b in links:
                k = (
                    0.25
                    * line
                    * (np.linalg.norm(q[a[1]] - q[a[0]]) + np.linalg.norm(q[b[1]] - q[b[0]]))
                )
                for i, j in zip(a, b):
                    force[i] += k * (z[i] - z[j])
                    force[j] -= k * (z[i] - z[j])
            return force.ravel()

        f = evaluate(q, z)
        np.testing.assert_allclose(K @ z.ravel(), f, atol=1e-9)
        np.testing.assert_allclose(f.reshape(-1, 3).sum(0), 0, atol=1e-10)
        eps = 1e-5
        u = self.rng.normal(size=q.shape)
        v = self.rng.normal(size=z.shape)
        fd = (evaluate(q + eps * u, z + eps * v) - evaluate(q - eps * u, z - eps * v)) / (2 * eps)
        np.testing.assert_allclose(C @ u.ravel() + K @ v.ravel(), fd, atol=1e-6, rtol=1e-7)

    def test_independent_edge_adjoint(self):
        w = self.p.weld
        z = self.z[w] + self.rng.normal(size=(6, 3))
        for backing in (0.0, 1.5):
            solver = Equilibrium(self.p, z, self.x[w], self.n[w], backing, self.options, line=180.0)
            dp = self.rng.normal(size=self.p.xy.shape)
            dx = self.rng.normal(size=z.shape)
            self.assertAlmostEqual(
                (solver.response(dp) * dx).sum(), (solver.adjoint(dx) * dp).sum(), places=7
            )
            self.assertEqual(len(solver.move), len(w))
            pair = Coupled(self.p, [(solver, eye(6), [])], self.options)
            base = 0.002 * self.rng.normal(size=dp.size)
            _, grad = pair.cost(base)
            h = 1e-6
            diff = (pair.cost(base + h * dp.ravel())[0] - pair.cost(base - h * dp.ravel())[0]) / (
                2 * h
            )
            np.testing.assert_allclose(grad @ dp.ravel(), diff, rtol=2e-6, atol=1e-5)

    def test_tensile_stress_and_shear_tangent(self):
        F = self.rng.normal(size=(50, 2, 3))
        delta = self.rng.normal(size=F.shape)
        for law in ((395.0, 290.0), (240.0, 360.0)):
            H = traction_tangent(F, law)
            eps = 1e-6
            analytic = np.einsum("nij,nj->ni", H, delta.reshape(-1, 6))
            finite = (
                membrane_stress(F + eps * delta, law) - membrane_stress(F - eps * delta, law)
            ) / (2 * eps)
            np.testing.assert_allclose(analytic, finite.reshape(-1, 6), atol=1.0e-6, rtol=1.0e-7)

    def test_joint_change_of_sewn_load_and_stretch_uses_the_same_material_on_both_lips(self):
        from relieve_load import Params, build
        from verify import membrane_load

        z, p = self.z, self.p
        t, q = p.surface, p.xy[p.tri]
        d = q[:, 1:] - q[:, :1]
        gradient = np.linalg.solve(d, z[t[:, 1:]] - z[t[:, :1]])
        n = normal(z - z.mean(0) + [0.5, 0.3, 2.2])
        load = membrane_load(d, gradient, z, t, n, (395.0, 290.0))[0]
        self.assertGreater(load.max(), 1.5)
        case = dict(
            closed=dict(xyz=z, normalLoadKPaPerNode=load),
            contact=dict(placedXYZ=self.x, tangentNormals=n),
            report=dict(backingKPaPerMm=1.5),
        )
        mask = np.array([1.0, 0.7, 0.85, 0.0])[p.weld]
        trial = self.rng.normal(size=p.xy.shape) * 0.04
        v = self.rng.normal(size=trial.shape)
        for backing in (1.5, 0.0):
            case["report"]["backingKPaPerMm"] = backing
            value, metric = build(p, case, mask, Params())
            s, ids, g = value(trial)
            step = 1.0e-6
            fd = (value(trial + step * v)[0] - value(trial - step * v)[0]) / (2 * step)
            self.assertGreater(s, 0.0)
            np.testing.assert_allclose(np.sum(g * v[ids]), fd, rtol=2e-7, atol=2e-7)
            self.assertGreaterEqual(v.ravel() @ metric @ v.ravel(), -1.0e-9)
        mask[-1] *= 0.5
        with self.assertRaisesRegex(ValueError, "unequal weights"):
            build(p, case, mask, Params())

    def test_signed_load_derivatives_include_current_area(self):
        q, z = self.p.xy, self.z
        n = normal(self.rng.normal(size=z.shape))
        t = self.p.surface
        p = self.p.tri
        g, a = jacobian(q, p)
        F = g.transpose(0, 2, 1) @ z[t]
        r = kron(basis(g, t), eye(3), format="csr")
        G = kron(basis(g, p), eye(2), format="csr")

        def evaluate(z, q):
            d = q[p[:, 1:]] - q[p[:, :1]]
            gradient = np.linalg.solve(d, z[t[:, 1:]] - z[t[:, :1]])
            force = membrane_force(d, gradient, z, t, [395.0, 290.0])
            return dot(force, n) / weights(z, t)

        signed, Z, Q = load_derivative(t, z, n, F, a, r, G)
        np.testing.assert_allclose(signed, evaluate(z, q), rtol=1.0e-8)
        dz = self.rng.normal(size=z.shape)
        dq = self.rng.normal(size=q.shape)
        eps = 1.0e-5
        fd = (evaluate(z + eps * dz, q + eps * dq) - evaluate(z - eps * dz, q - eps * dq)) / (2 * eps)
        np.testing.assert_allclose(Z @ dz.ravel() + Q @ dq.ravel(), fd, rtol=2.0e-6, atol=1.0e-7)

    def test_surface_gap_derivative(self):
        # Interior orthogonal projection moves in the face during the test.
        z = np.array([[1.0, 1.0, 1.0], [1.0, 2.0, 1.0], [2.0, 1.0, 1.0]])
        x = np.array([[1.25, 1.5, -2.0]])
        p = x.copy()
        p[0, 2] = 1.0
        t = np.arange(3).reshape(1, 3)
        v, D = gap_derivative(x, z, t, (np.array([0]), p, np.array([[0.25, 0.5, 0.25]])))

        def gap(z):
            n = normal(np.cross(z[1] - z[0], z[2] - z[0]))
            return abs((x - z[0]) @ n)

        np.testing.assert_allclose(v, gap(z))
        u = self.rng.normal(size=z.shape)
        eps = 1.0e-6
        diff = (gap(z + eps * u) - gap(z - eps * u)) / (2 * eps)
        np.testing.assert_allclose(D @ u.ravel(), diff, rtol=1.0e-6)


if __name__ == "__main__":
    unittest.main()

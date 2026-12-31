"""Numerical tests of material fairing, independent of the reference garment."""

import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

from equilibrium import Coupled, Settings
from fairing import build_form, surface_energy
from rim import FairRim, circuit


def strip():
    # Oblique parallel edges, two straight runs, four corners.
    x = np.array([0.0, 7.0, 17.0, 23.0, 36.0])
    xy = np.vstack([np.c_[x, 0.2 * x + d] for d in (0.0, 8.0)])
    tri = np.array([[i, i + 5, i + 6] for i in range(4)] + [[i, i + 6, i + 1] for i in range(4)])
    rim = np.array([0, 5, 6, 7, 8, 9, 4, 3, 2, 1])
    links = np.column_stack([rim, np.roll(rim, -1)]).reshape(-1, 2, 2)
    return SimpleNamespace(xy=xy, tri=tri, surface=tri, links=links)


class TestRim(unittest.TestCase):
    def setUp(self):
        self.p = strip()
        self.q = self.p.xy
        self.r = FairRim(self.p, self.q)
        self.rng = np.random.default_rng(31)

    def test_translation_rotation_uniform_scale_and_angle_wrap(self):
        for a in (0.0, 0.19, 2.0, 3.0, -3.0):
            mat = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            val, g = self.r.cost(1.4 * self.q @ mat + [120.0, 23.0])
            self.assertLess(abs(val), 1.0e-23)
            np.testing.assert_allclose(g, 0.0, atol=2.0e-12)

    def test_fixed_cohort_preserves_intended_corners(self):
        q = self.q.copy()
        q[2, 1] += 3.0
        before, after = self.r.summary(self.q), self.r.summary(q)
        for report in (before, after):
            self.assertEqual(report["turns"]["all"]["count"], 10)
            self.assertEqual(report["turns"]["gentle"]["count"], 6)
        self.assertEqual(before["turns"]["gentle"]["over15"], 0)
        self.assertGreater(after["turns"]["gentle"]["over15"], 0)
        self.assertGreater(after["fairness"], before["fairness"])

    def test_angular_excess_only_acts_at_joined_material_stations(self):
        self.p.weld = np.arange(len(self.q))
        separate = FairRim(self.p, self.q, fan=1.75)
        self.assertAlmostEqual(separate.cost(self.q)[0], 0.0)
        # Three smooth runs meeting at a joint sum to 540 degrees in
        # the reference. A two-run junction alone has no excess.
        self.p.weld[[7, 2]] = 2
        self.assertAlmostEqual(FairRim(self.p, self.q, fan=1.75).cost(self.q)[0], 0.0)
        self.p.weld[6] = 2
        join = FairRim(self.p, self.q, fan=1.75)
        value, grad = join.cost(self.q)
        self.assertGreater(value, 0.0)
        self.assertLess(join.cost(self.q - 0.2 * grad)[0], value)
        direction = self.rng.normal(size=self.q.shape)
        eps = 1.0e-6
        fd = (join.cost(self.q + eps * direction)[0] - join.cost(self.q - eps * direction)[0]) / (
            2 * eps
        )
        np.testing.assert_allclose(fd, (grad * direction).sum(), rtol=1e-7, atol=1e-8)
        with self.assertRaises(ValueError):
            FairRim(self.p, self.q, fan=-1.0)

    def test_energy_gradient_and_reference_hessian(self):
        v = self.rng.normal(size=self.q.shape)
        eps = 1.0e-6
        q = self.q + self.rng.normal(size=self.q.shape) * 0.35
        value, g = self.r.cost(q)
        self.assertGreater(value, 0)
        fd = (self.r.cost(q + eps * v)[0] - self.r.cost(q - eps * v)[0]) / (2 * eps)
        np.testing.assert_allclose(fd, (g * v).sum(), rtol=1.0e-7, atol=1.0e-8)
        h = self.r.metric(self.q)
        fd = (self.r.cost(self.q + eps * v)[1] - self.r.cost(self.q - eps * v)[1]) / (2 * eps)
        np.testing.assert_allclose(fd.ravel(), h @ v.ravel(), rtol=1.0e-7, atol=1.0e-8)
        self.assertGreaterEqual(v.ravel() @ (h @ v.ravel()), 0.0)

    def test_trust_barrier_has_a_consistent_gradient_and_rejects_large_steps(self):
        op = Coupled(self.p, [], Settings(rim=39.0), self.q)
        w = np.zeros_like(self.q)
        w[:, 0] = 0.4 * self.q[:, 0]
        v = self.rng.normal(size=self.q.size)
        w = w.ravel()
        eps = 1.0e-6
        value, g = op.cost(w)
        self.assertTrue(np.isfinite(value) and value > 0.0)
        fd = (op.cost(w + eps * v)[0] - op.cost(w - eps * v)[0]) / (2 * eps)
        np.testing.assert_allclose(fd, g @ v, rtol=1.0e-7, atol=1.0e-7)
        self.assertTrue(np.isinf(op.cost(1.6 * w)[0]))

    def test_mismatched_seam_or_collapsed_edge_is_rejected(self):
        with self.assertRaises(ValueError):
            circuit(self.p.tri, self.p.links[:-1])
        tri = self.p.tri.copy()
        tri[0] = tri[0, ::-1]
        with self.assertRaises(ValueError):
            circuit(tri, self.p.links)
        q = self.q.copy()
        q[1] = q[0]
        with self.assertRaises(ValueError):
            self.r.cost(q)
        with self.assertRaises(ValueError):
            FairRim(self.p, q)


class TestForm(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as tmp:
            cls.kernel = build_form(tmp)

    def setUp(self):
        # Two disconnected paper triangles sharing two 3D stations.
        self.q = np.array(
            [[0.0, 0.0], [0.0, 12.0], [10.0, 0.0], [14.0, 0.0], [14.0, 12.0], [24.0, 0.0]]
        )
        self.x = np.array([[0.0, 0.0, 0.0], [0.5, 10.0, 0.1], [11.0, 0.7, 0.4], [10.0, 11.0, 0.1]])
        self.p = SimpleNamespace(
            xy=self.q,
            tri=np.array([[0, 1, 2], [3, 4, 5]]),
            surface=np.array([[0, 1, 2], [3, 2, 1]]),
        )
        self.energy = surface_energy(self.kernel, self.p, self.x)

    def test_two_domains_and_welded_derivative(self):
        rng = np.random.default_rng(50)
        a = rng.normal(size=self.q.shape)
        b = rng.normal(size=self.x.shape)
        for i, j in [(1.0, 1.0), (0.72, 1.0), (1.0, 0.46)]:
            q = i * self.q
            x = j * self.x

            def fn(t):
                return self.energy(q + t * a, x + t * b, 1.34, 60.0, 2.0)

            val, dq, dx, stats = fn(0.0)
            self.assertTrue(np.isfinite(val) and val > 0.0)
            # Independent principal stretches from a direct 2x3 solve.
            y = q[self.p.tri]
            z = x[self.p.surface]
            u = np.linalg.solve(y[:, 1:] - y[:, :1], z[:, 1:] - z[:, :1])
            s = np.linalg.svd(u, compute_uv=False)
            np.testing.assert_allclose(stats[:2], [s.max(), s.min()], rtol=1.0e-8)
            np.testing.assert_allclose(dx.sum(axis=0), 0.0, atol=1.0e-10)
            np.testing.assert_allclose(dq.sum(axis=0), 0.0, atol=1.0e-10)
            eps = 1.0e-6
            fd = (fn(eps)[0] - fn(-eps)[0]) / (2 * eps)
            np.testing.assert_allclose(
                fd, (dq * a).sum() + (dx * b).sum(), rtol=1.0e-7, atol=1.0e-7
            )

    def test_both_orientations_and_invalid_indices(self):
        for q, x in [(self.q * [-1.0, 1.0], self.x), (self.q, self.x * [-1.0, 1.0, 1.0])]:
            self.assertTrue(np.isinf(self.energy(q, x, 1.34, 100.0, 2.0)[0]))
        self.p.surface = self.p.surface.copy()
        self.p.surface[1, 2] = 8
        with self.assertRaises(ValueError):
            surface_energy(self.kernel, self.p, self.x)

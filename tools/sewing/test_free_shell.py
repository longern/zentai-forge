"""Independent derivative probes for the free contact and 3D release."""

import tempfile
import unittest

import numpy as np

from free_shell import Trial, Secants
import scipy.sparse as sp
from shell_forces import build, Force, windows, tributaries
from verify import Shell


def tetra():
    x = np.array([[0.0, 0.0, 0.0], [7.0, 0.3, 0.4], [-0.1, 6.5, -0.2], [0.3, 0.8, 6.0]])
    t = np.array([[0, 2, 1], [1, 2, 3], [0, 1, 3], [2, 0, 3]])
    # One independent triangular chart per face, each clockwise on paper.
    raw = np.tile(np.array([[0.0, 0.0], [0.2, 6.3], [6.8, 0.3]]), (4, 1))
    return dict(
        closed=dict(xyz=x, index=t),
        paper=dict(xy=raw, index=np.arange(12)),
        contact=dict(bodyXYZ=x * 0.1 + 15.0, bodyIndex=t),
        report=dict(materialNPerM=[395.0, 290.0]),
    )


class ReleaseTests(unittest.TestCase):
    def test_secant_metric(self):
        B = sp.diags(np.arange(1.0, 7.0))
        model = Secants(3)
        # Compare to explicit dense BFGS inverse updates on the same metric.
        rng = np.random.default_rng(173)
        A = rng.normal(size=(6, 6))
        A = A.T @ A + np.eye(6)
        for _ in range(5):
            step = rng.normal(size=(2, 3))
            model.observe(step, (A @ step.ravel()).reshape(2, 3))
        model.observe(step, -step)
        self.assertEqual(len(model.history), 3)
        inv = np.linalg.inv(B.toarray())
        for s, y, rho in model.history:
            C = np.eye(6) - rho * np.outer(s, y)
            inv = C @ inv @ C.T + rho * np.outer(s, s)
        g = rng.normal(size=(2, 3))
        np.testing.assert_allclose(model.solve(B, g).ravel(), inv @ g.ravel(), rtol=1.0e-9)
        np.testing.assert_allclose(model.solve(B, y), s, rtol=1.0e-9)

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.lib = build(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def derivatives(self, x, ev, h=1.0e-6):
        energy, gradient, H = ev(x, True)
        self.assertTrue(np.isfinite(energy))
        self.assertLess(float(abs(H - H.T).max()), 1.0e-8)
        rng = np.random.default_rng(39)
        for _ in range(3):
            u = rng.normal(size=x.shape)
            upper, gu, _ = ev(x + h * u, False)
            lower, gl, _ = ev(x - h * u, False)
            np.testing.assert_allclose(
                (upper - lower) / (2 * h), np.sum(u * gradient), rtol=3.0e-6, atol=1.0e-5
            )
            np.testing.assert_allclose(
                ((gu - gl) / (2 * h)).ravel(), H @ u.ravel(), rtol=3.0e-5, atol=2.0e-5
            )

    def test_unfixed_normals(self):
        shell = Trial(tetra(), self.lib)
        z = shell.initial

        def value(u, want):
            e, g, info, H = shell.ev(u, hessian=want, exact=True)
            self.assertEqual(info["bodyPairs"] + info["selfPairs"], 0)
            return e, g, H

        self.derivatives(z, value)
        # Force the area norm into the low-area branch.
        small = z * 0.24
        self.derivatives(small, value, h=2.0e-7)
        d = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        energy, g, _ = shell.elastic(small)
        turned, h, _ = shell.elastic(np.ascontiguousarray(small @ d + [40.0, 1.0, -9.0]))
        self.assertAlmostEqual(energy, turned, places=6)
        np.testing.assert_allclose(h, g @ d, rtol=1.0e-7, atol=1.0e-7)
        np.testing.assert_allclose(g.sum(0), np.zeros(3), atol=1.0e-8)

    def test_free_pairs_and_mandrel(self):
        a = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        b = np.array([[0.25, 0.3, 0.18], [1.1, 0.0, 1.4], [0.05, 0.84, 1.3]])
        tri = np.array([[0, 1, 2]])
        for both in [False, True]:
            z = np.vstack([a, b]) if both else a
            target = b + 3.0 if both else b
            t = np.arange(len(z)).reshape(-1, 3)
            f = Force(self.lib, (target, tri), t, np.ones(len(t)))

            def ev(x, want):
                stat, g, H = f.query(x, [0.32, 0.52, 6.0, 0.006], want)
                self.assertEqual(stat[int(both), 4], 1)
                self.assertEqual(stat[int(not both), 4], 0)
                if both:
                    np.testing.assert_allclose(g[1].sum(0), np.zeros(3), atol=1.0e-10)
                return stat[:, 1].sum(), g.sum(0), H

            self.derivatives(z, ev)
            stat, force, A = f.query(z, [0.32, 0.52, 6.0, 0.006], True, False)
            full, gradient, K = f.query(z, [0.32, 0.52, 6.0, 0.006], True, True)
            np.testing.assert_allclose(stat, full)
            np.testing.assert_allclose(force, gradient)
            # A radial mode and up to four material witness coordinates.
            values = np.linalg.eigvalsh(A.toarray())
            self.assertGreater(values[-1], 0.001)
            self.assertGreater(values[0], -1.0e-8)
            self.assertLessEqual(int(np.sum(values > 1.0e-8)), 5)
            self.assertAlmostEqual(stat[int(both), 5], stat[int(both), 0], delta=0.001)
            stat, g, _, skin = f.query(z, [0.32, 0.52, 6.0, 0.006], skin=True)
            np.testing.assert_allclose(skin[:, :, :3].sum((0, 1)), g[0].sum(0), atol=1.0e-9)
            np.testing.assert_allclose(
                np.cross(target[tri], skin[:, :, :3]).sum((0, 1)),
                np.cross(z, g[0]).sum(0),
                atol=1.0e-8,
            )
            self.assertAlmostEqual(skin[:, :, 3].sum(), stat[0, 2])
            self.assertEqual(bool(np.any(skin)), not both)
            stat, _, _ = f.query(z, [0.32, 0.52, 0.0, 1.0e-5])
            self.assertAlmostEqual(stat[int(both), 0], 0.18, places=11)

    def test_moving_patch_integrates_partial_faces_and_ignores_opposite_surfaces(self):
        a = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 4.0, 0.0]])
        tri = np.arange(6).reshape(2, 3)
        s = Shell(self.lib, np.vstack([a, a + [0.0, 0.0, 0.1]]), tri)
        # At the origin, radius two clips the edges at fractions 2/3 and 1/2.
        # p(x,y)=x+y thus has mean 4/3 within the corner patch.
        density = np.array([[0.0, 3.0, 4.0], [100.0, 100.0, 100.0]])
        result = windows(s, density, [2.0, 3.5, 7.0])
        np.testing.assert_allclose(result[0, 0], [2.0, 8.0 / 3.0])
        np.testing.assert_allclose(result[0, 1], [5.625, 14.0 - 0.375 * (4.0 + 3.5 + 3.5) / 3.0])
        np.testing.assert_allclose(result[0, 2], [6.0, 14.0])
        np.testing.assert_allclose(result[3:, :, 1] / result[3:, :, 0], 100.0)
        with self.assertRaises(ValueError):
            windows(s, density, [-1.0])

    def test_skin_feature_ownership_and_derivatives(self):
        x = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.1, 1.0, 0.024]])
        t = np.array([[0, 1, 2], [1, 3, 2]])
        areas = np.array([1.0, 2.0])
        cells = tributaries(t, areas)
        for u, n in [(cells[:, :3], 4), (cells[:, 3:], 5)]:
            self.assertEqual(np.count_nonzero(u), n)
            self.assertAlmostEqual(u.sum(), 3.0)
        # Both sides have shared edges, and the diagonals cross in
        # projection. Reverse both face arrays and rotate their corners.
        y = np.array([[0.10, 0.12, 0.14], [0.94, 0.21, 0.19], [0.18, 0.94, 0.22], [0.86, 1.0, 0.18]])
        q = np.array([[0, 1, 3], [0, 3, 2]])
        f = Force(self.lib, (y, q), t, areas, features=True)
        params = [0.32, 0.5, 6.0, 0.01]

        def ev(z, want):
            stats, g, H = f.query(z, params, want)
            self.assertGreater(stats[0, 4], 6)
            return stats[0, 1], g[0], H

        self.derivatives(x, ev, h=1.0e-7)
        other = Force(
            self.lib,
            (y, np.roll(q[::-1], 1, axis=1)),
            np.roll(t[::-1], -1, axis=1),
            areas[::-1],
            features=True,
        )
        a, g, H, u = f.query(x, params, True, skin=True)
        b, h, K = other.query(x, params, True)
        np.testing.assert_allclose(a, b, rtol=1.0e-10)
        np.testing.assert_allclose(g, h, atol=1.0e-9)
        np.testing.assert_allclose(H.toarray(), K.toarray(), atol=1.0e-8)
        np.testing.assert_allclose(u[:, :, :3].sum((0, 1)), g[0].sum(0), atol=1.0e-9)
        np.testing.assert_allclose(
            np.cross(y[q], u[:, :, :3]).sum((0, 1)), np.cross(x, g[0]).sum(0), atol=1.0e-9
        )
        self.assertAlmostEqual(u[:, :, 3].sum(), a[0, 2])
        for row in np.random.default_rng(37).normal(0, 0.015, (30, *x.shape)):
            z = x + row
            lower = f.query(z, [0.32, 0.5, 0.0, 0.01])[0][0, 0]
            stat = f.query(z, params)[0][0]
            self.assertGreaterEqual(stat[5] + 1.0e-12, lower)
            self.assertLessEqual(stat[5] ** 2, lower**2 + 2 * 0.01**2 + 1.0e-12)

    def test_coincident_parallel_projections(self):
        a = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        b = a + [0.0, 0.0, 0.19]
        tri = np.array([[0, 1, 2]])
        f = Force(self.lib, (b, tri), tri, [1.0])

        def ev(x, want):
            stat, g, H = f.query(x, [0.32, 0.52, 6.0, 0.024], want)
            return stat[0, 1], g[0], H

        self.derivatives(a, ev, h=1.0e-7)
        _, u, _ = ev(a, False)
        np.testing.assert_allclose(u[:, 2], u[0, 2], rtol=1.0e-8)
        self.assertGreater(float(u[0, 2]), 0.0)

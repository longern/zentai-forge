"""Controlled contacts with/without a topological join and moving faces."""

import tempfile
import unittest
import numpy as np
from motion import engine, sweep, minima, orientation, Shell, limit_waypoint


class MotionTests(unittest.TestCase):
    def test_delay_fibre_limit(self):
        seed = self.x.copy()
        seed[1, 0] = 1.7
        z = limit_waypoint(seed, self.t, np.eye(2)[None, :, :])
        np.testing.assert_allclose(z.sum(0), seed.sum(0))
        self.assertEqual(seed[1, 0], 1.7)
        self.assertLessEqual(np.linalg.svd(z[1:] - z[0], compute_uv=False)[0], 1.5)
        np.testing.assert_allclose(limit_waypoint(z, self.t, np.eye(2)[None, :, :]), z)

    @classmethod
    def setUpClass(cls):
        cls.work = tempfile.TemporaryDirectory()
        cls.lib = engine(cls.work.name)
        cls.t = np.arange(3).reshape(1, 3)
        cls.x = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        cls.away = Shell(cls.lib, cls.x + np.array([0, 0, 15.0]), cls.t)
        cls.body = Shell(cls.lib, cls.x, cls.t)

    @classmethod
    def tearDownClass(cls):
        cls.work.cleanup()

    def test_trial_step_can_reject_more_crossings_than_witness_capacity(self):
        x = np.vstack((self.x - [0, 0, 0.2], self.x - [0, 0, 0.6]))
        args = (self.lib, x, np.arange(6).reshape(2, 3), x + [0, 0, 1], np.arange(6), self.body)
        with self.assertRaisesRegex(ValueError, "too many unresolved"):
            sweep(*args, capacity=1)
        result = sweep(*args, capacity=1, counts_only=True)
        self.assertEqual(result["body"]["unresolved"], 2)
        self.assertEqual(result["self"]["unresolved"], 0)
        self.assertEqual(result["body"]["pairs"], [])
        self.assertEqual(sweep(*args)["body"]["unresolved"], result["body"]["unresolved"])

    def test_midstep(self):
        rng = np.random.default_rng(50)
        for t in rng.uniform(0.00001, 0.99999, 64):
            x = self.x - [0.1, 0.1, t]
            y = x + [0.0, 0.0, 1.0]
            a = sweep(self.lib, x, self.t, y, np.arange(3), self.body)
            self.assertEqual(a["body"]["unresolved"], 1)
            self.assertLess(abs(a["body"]["time"][0] - t), 0.5**13)
            z = sweep(self.lib, x, self.t, y, np.arange(3), self.away)
            self.assertEqual(z["body"]["unresolved"], 0)

    def test_moving_edge(self):
        x = np.array(
            [
                [0.0, 0.1, 0.0],
                [1.0, 0.1, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, -0.1, 0.0],
                [0.0, -0.1, 0.0],
                [0.0, -1.0, 0.0],
            ]
        )
        y = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]])
        w = np.array([0, 1, 2, 1, 0, 3])
        t = np.arange(6).reshape(2, 3)
        near = y[w]
        for k in [0.0, 0.6, 1.1]:
            c, s = np.cos(k), np.sin(k)
            ref = y @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
            r = sweep(self.lib, x, t, ref, w, self.away)
            self.assertEqual(r["self"]["unresolved"], 0)
            r = sweep(self.lib, y, w[t], ref, np.arange(4), self.away)
            self.assertEqual(r["self"]["unresolved"], 0)
        r = sweep(self.lib, x, t, near, np.arange(6), self.away)
        self.assertEqual(r["self"]["unresolved"], 1)
        y[3, 1] = 0.5
        self.assertEqual(sweep(self.lib, x, t, y, w, self.away)["self"]["unresolved"], 1)

    def test_skew_lips(self):
        x = np.array([[4.0, 1, 0], [5, -1, 0], [6, 1, 0], [0, 0, 0], [1, 2, 0], [0, -1, 0]])
        y = np.array([[2.0, 1.0, 0.0], [3, 0, 0], [3, 4, 0], [-1, -2, 0]])
        t = np.array([[0, 1, 2], [4, 3, 5]])
        w = np.array([0, 1, 2, 0, 1, 3])
        result = sweep(self.lib, x, t, y, w, self.away)["self"]
        self.assertGreater(result["deepest"], 0)
        self.assertEqual(result["unresolved"], 0)
        y[3] = [3, 3, 0]
        self.assertEqual(sweep(self.lib, x, t, y, w, self.away)["self"]["unresolved"], 1)

    def test_malformed(self):
        for q in [[0, 1, 2, 3], [0, 0, 1], [-1, 1, 0], [0, 1, 3]]:
            with self.assertRaises(ValueError):
                sweep(self.lib, self.x, self.t, self.x, np.array(q), self.body)
        with self.assertRaises(ValueError):
            sweep(self.lib, self.x, self.t, self.x * np.nan, np.arange(3), self.body)

    def test_interior_orientation(self):
        p = self.x[None, :, :]
        n = np.array([[0.0, 0.0, 1.0]])
        a = orientation(p, -p, n)
        np.testing.assert_allclose(a, 0.0)
        self.assertLess(orientation(p, p * [-3.0, -0.5, 1.0], n)[0], 0)
        rng = np.random.default_rng(77)
        x, y, z = rng.normal(size=(3, 200))
        exact = minima(x, y, z)
        u = np.linspace(0.0, 1.0, 2001)[:, None]
        sampled = ((1.0 - u) ** 2 * x + 2 * u * (1.0 - u) * y + u**2 * z).min(0)
        self.assertTrue(np.all(exact < sampled + 1.0e-13))
        np.testing.assert_allclose(exact, sampled, atol=2.0e-6)


from opening import closing_gaps, relative_gradient


class OpeningTests(unittest.TestCase):
    def test_between_stations(self):
        # Both endpoints close monotonically but the middle moves the
        # other way. An endpoint-only check must not approve the path.
        x = np.array([[0.0, 1.0, 1.0], [0.0, 0.0, 0.0], [0.0, -1.0, 1.0], [0.0, 0.0, 0.0]])
        shift = np.array([[0.0, 2.0, -1.0], [0.0, 0.0, 0.0], [0.0, -2.0, -1.0], [0.0, 0.0, 0.0]])
        s = [dict(pairedPaperIds=[0, 1, 2, 3])]
        stats = closing_gaps(s, x, x + shift)
        self.assertGreater(stats["minDirectionalMm"], 0)
        self.assertLess(stats["worstDotMm2"], -0.9)
        self.assertEqual(stats["reversingIntervals"], 1)
        stats = closing_gaps(s, x, 2 * x)
        self.assertEqual(stats["reversingIntervals"], 0)
        self.assertGreater(stats["minGainMm"], 1)
        self.assertEqual(closing_gaps([dict(pairedPaperIds=[1, 1, 2, 3])], x, 2 * x)["stations"], 1)

    def test_opening_gradient_invariant_to_chart(self):
        rng = np.random.default_rng(21)
        original = rng.normal(size=(17, 2, 3))
        moved = original + 0.035 * rng.normal(size=original.shape)
        transform = rng.normal(size=(17, 2, 2))
        np.testing.assert_allclose(
            relative_gradient(original, moved),
            relative_gradient(transform @ original, transform @ moved),
            atol=1.0e-8,
        )

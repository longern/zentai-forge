"""Small synthetic tests independent of the full garment."""

from types import SimpleNamespace
import unittest

import numpy as np
from scipy.sparse import eye

from roles import budget
from sliding import Weights, tangents, predict, excess


class Capacity(unittest.TestCase):
    def test_rim_extremum(self):
        # Min x+2y with x+y >= 3 and |x|<=2, |y|<=4. x=2,y=1.
        c = np.array([1.0, 2.0])
        A = np.array([[-1.0, -1.0]])
        b = np.array([-3.0])
        r = np.array([2.0, 4.0])
        low, p, m = budget(c, A, b, r)
        self.assertAlmostEqual(low, 4)
        np.testing.assert_allclose(p, [2, 1])
        np.testing.assert_allclose(m, [2])
        self.assertAlmostEqual(-m @ b - np.abs(c + m @ A) @ r, 4)

    def test_infeasible_capacity(self):
        with self.assertRaisesRegex(ValueError, "no common solution"):
            budget(np.ones(1), np.ones((1, 1)), np.array([-2.0]), np.ones(1))


class Transport(unittest.TestCase):
    def setUp(self):
        # Two triangles forming a square with a sewn diagonal. Distinct
        # material origins and orientations for the two paper copies.
        q = np.array([[0.0, 0.0], [0.0, 20.0], [20.0, 0.0], [6.0, 35.0], [6.0, 55.0], [26.0, 35.0]])
        self.p = SimpleNamespace(
            xy=q,
            tri=np.array([[0, 1, 2], [3, 4, 5]]),
            weld=np.array([0, 1, 2, 3, 2, 1]),
            links=np.array([[[1, 2], [5, 4]]]),
        )
        self.p.surface = self.p.weld[self.p.tri]
        self.x = np.array([[0.0, 0.0, 0.0], [0.0, 20.0, 0.0], [20.0, 0.0, 0.0], [20.0, 20.0, 0.0]])

    def test_chart_tangents(self):
        B, m = tangents(self.p, self.x)
        d = np.tile([3.0, 2.0], (6, 1))
        predicted = (B @ d.ravel()).reshape(-1, 3)
        np.testing.assert_allclose(predicted[:3], np.tile([3, 2, 0], (3, 1)))
        np.testing.assert_allclose(predicted[3:], np.tile([-3, -2, 0], (3, 1)))
        self.assertAlmostEqual(m.sum(), 400.0)

    def test_gradient(self):
        B, m = tangents(self.p, self.x)
        rng = np.random.default_rng(54)
        shifts = rng.normal(size=self.p.xy.shape)
        objective = excess(B, rng.normal(size=(6, 3)), m, 1.4, eye(12))
        v = shifts.ravel()
        u = rng.normal(size=v.shape)
        _, g = objective(v)
        eps = 1.0e-5
        finite = (objective(v + u * eps)[0] - objective(v - u * eps)[0]) / (2 * eps)
        self.assertAlmostEqual(finite, g @ u, places=6)

    def test_no_movement_inside_trust_region(self):
        d, r = predict(self.p, self.x, self.x + np.array([0.0, 1.0, 0.0]), Weights())
        self.assertEqual(r["objective"], 0.0)
        np.testing.assert_array_equal(d, np.zeros_like(d))

    def test_moves_consistently_across_seam(self):
        d, r = predict(self.p, self.x, self.x + np.array([0.0, 10.0, 0.0]), Weights())
        self.assertLess(r["objective"], r["objectiveBefore"])
        self.assertLess(r["maxJointDifferenceMm"], 1.0e-5)
        self.assertGreater(d[1, 1], 1.0)
        self.assertAlmostEqual(d[1, 1], -d[5, 1], places=5)


class Backtrack(unittest.TestCase):
    def setUp(self):
        self.triangles = np.array([[0, 1, 2], [3, 4, 5]])
        self.owners = np.repeat(np.array([0, 1]), 3)
        self.edges = np.stack((self.triangles.T, np.roll(self.triangles.T, -1, 0)), axis=2)
        first = np.array([[0.0, 0.0], [0.0, 2.0], [2.0, 0.0]])
        self.xy = np.vstack((first, first + [5.0, 0.0]))

    def step(self, proposal):
        from calibration import safe_fraction

        return safe_fraction(self.xy, proposal, self.triangles, self.edges, self.owners)

    def test_overlap_without_local_inversion(self):
        target = self.xy.copy()
        target[3:, 0] -= 5.0
        step, trace = self.step(target)
        self.assertEqual(trace[0]["flips"], 0)
        self.assertGreater(trace[0]["rims"]["between"], 0)
        self.assertEqual(trace[-1]["fraction"], 0.5)
        np.testing.assert_allclose(step, (target + self.xy) * 0.5)

    def test_maximum_feed(self):
        target = self.xy.copy()
        target[3:] += self.xy[:3] * 0.42
        step, trace = self.step(target)
        self.assertEqual(trace[-1]["fraction"], 0.25)
        self.assertAlmostEqual(trace[-1]["maxFeed"], 0.105, places=6)
        np.testing.assert_allclose(step, 0.25 * target + 0.75 * self.xy)

    def test_fold_and_collapse(self):
        target = self.xy.copy()
        target[[1, 4], 1] *= -1.0
        _, trace = self.step(target)
        self.assertEqual([v["flips"] for v in trace], [2, 2, 0])


if __name__ == "__main__":
    unittest.main()

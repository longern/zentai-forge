import unittest
import numpy as np

from joins import minimax, residual, windows


def lips(x):
    return np.stack([np.column_stack([x, np.full(len(x), y)]) for y in [0, 10]], axis=1)


class JoinTest(unittest.TestCase):
    def test_tangent_disks(self):
        a = lips([0, 20, 40])
        obs = np.array([[7.0, 0], [17, 10]])
        self.assertEqual(minimax(obs, a), (0, 0.6, 5.0))
        bounds = windows(obs, a, np.array([0.0, 30, 77]), 5.0)
        self.assertTrue(bounds["possibleCoincidence"])
        # The far reading crosses a knot, so 2px of travel uses 47/20.
        self.assertAlmostEqual(bounds["minOffsetMm"], 3.0 - (30.0 + 2 * 47 / 20))
        self.assertAlmostEqual(bounds["maxOffsetMm"], 0.0)
        self.assertAlmostEqual(windows(obs, a, np.array([0.0, 30, 77]), 4)["nearestMm"], 3.0)

    def test_missing_disk(self):
        arc = lips([0, 10])
        obs = np.array([[0.0, 4], [0, 10]])
        self.assertIsNone(windows(obs, arc, np.array([0, 1]), 3))
        self.assertEqual(minimax(obs, arc), (0, 0.0, 4.0))

    def test_nonconvex_preimage(self):
        poly = lips([0.0, 10.0, 20.0, 30.0])
        poly[:, 0, 1] = [0.0, 20.0, 20.0, 0.0]
        obs = np.array([[15.0, 0.0], [15.0, 10.0]])
        poly[:, 1, 0] = [-75, -15, 45, 105]
        bounds = windows(obs, poly, np.arange(4), 15.0)
        self.assertTrue(bounds["minOffsetMm"] < 0 < bounds["maxOffsetMm"])
        self.assertFalse(bounds["possibleCoincidence"])
        self.assertGreater(bounds["nearestMm"], 0.1)

    def test_arc_not_chord(self):
        poly = lips([0.0, 10.0, 30.0])
        points = np.array([[5.0, 0.0], [20.0, 10.0]])
        stations = np.array([[0.0, 0.0, 1.0], [10, 0.0, 1.0], [10.0, 20.0, 1.0]])
        parted = np.stack([stations, stations + [0.0, 0.0, 0.8]], axis=1)
        result = residual(points, poly, poly * 2, parted, stations)
        self.assertAlmostEqual(result["signedArcOffsetMm"], -15.0)
        self.assertAlmostEqual(result["closedChordMm"], np.sqrt(125.0))
        self.assertAlmostEqual(result["openStraightMm"], np.sqrt(125.64))
        self.assertTrue(np.array_equal(result["netMm"], points * 2))

    def test_minimax_against_dense_sampling(self):
        rng = np.random.default_rng(790)
        u = np.linspace(0.0, 1.0, 5001)
        for _ in range(25):
            abc = rng.normal(size=(5, 2, 2))
            obs = rng.normal(size=(2, 2))
            i, t, r = minimax(obs, abc)
            value = np.linalg.norm((1 - t) * abc[i] + t * abc[i + 1] - obs, axis=1).max()
            self.assertAlmostEqual(value, r)
            d = abc[:-1, None] + u[None, :, None, None] * np.diff(abc, axis=0)[:, None]
            upper = np.linalg.norm(d - obs, axis=-1).max(-1).min()
            self.assertLessEqual(value, upper + 1.0e-12)
            self.assertLess(upper - value, 0.002)

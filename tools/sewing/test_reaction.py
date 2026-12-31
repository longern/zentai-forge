import unittest
import numpy as np

from reaction import bending, energy, reaction
from verify import read_guards


class Forces(unittest.TestCase):
    def test_directional(self):
        # A bias-loaded triangle, a folded one, the active secondary area
        # barrier, line springs with 3-way stations and elastic backing.
        t = np.array([[0, 1, 2], [1, 3, 2]])
        xy = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, -2.0], [2.0, -2.0]])
        z = np.array([[0.0, 0.0, 0.1], [2.2, 0.1, -0.1], [0.15, 1.8, 0.4], [0.8, 1.6, 0.5]])
        normals = np.tile([0.0, 0.0, 1.0], (4, 1))
        chart = {"xy": xy.ravel(), "seams": [dict(pairedPaperIds=[0, 1, 2, 3, 1, 1])]}
        settings = dict(
            bendingRigidityMicroNm=4.0,
            materialNPerM=[395.0, 290.0],
            lineNPerMPerMm=180.0,
            backingKPaPerMm=1.5,
        )
        dual = (np.asarray([0]), np.array([[0.0, 1.0, 0.0]]))
        origin = z + 0.05
        rng = np.random.default_rng(442)
        for parted in [False, True]:

            def evaluate(x):
                return energy(x, origin, normals, t, chart, t, settings, dual, parted)

            v, g, f = evaluate(z)
            self.assertTrue(v > 0 and f == 2)
            for _ in range(6):
                d = rng.normal(size=z.shape)
                val = (evaluate(z + 1.0e-6 * d)[0] - evaluate(z - 1.0e-6 * d)[0]) / 2.0e-6
                self.assertAlmostEqual(val, float((g * d).sum()), places=5)

    def test_joined_moment(self):
        paper = np.array([[0, 2, 1], [4, 5, 3]])
        sewn = np.array([[0, 2, 1], [0, 1, 3]])
        # Independent material frames, with dissimilar lengths on the seam.
        xy = np.array(
            [[0.0, 0.0], [1.0, 0.0], [0.38, -1.0], [7.0, -6.62], [6.0, -5.0], [6.0, -7.0]]
        )
        z = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.38, -1.0, 0.0], [0.81, 0.0, 1.0]])
        a, g = bending(z, xy, paper, sewn, 4.0)
        self.assertAlmostEqual(a, 9.0)
        np.testing.assert_allclose(g[2], [0.0, -9.0, 9.0], atol=1.0e-12)
        value, grad = bending(z[[0, 1, 2, 3, 0, 1]], xy, paper, paper, 4.0)
        self.assertEqual(value, 0)
        self.assertFalse(grad.any())

    def test_cone(self):
        n = np.tile([1.0, 0.0, 0.0], (4, 1))
        d = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.3, 0.0, 0.0]])
        g = np.array([[1.0, 0.0, 0.0], [-1.0, 2.0, 0.0], [1.0, -1.0, 5.0], [2.0, 0.0, 0.5]])
        guards = read_guards(
            [1, 0.0, 1.0, 0.0, 0.0, 2, 0.0, -1.0, 0.0, 1.0, 2, 0.0, 0.0, 1.0, -0.03], 5, 4
        )
        x, r = reaction(g, d, n, guards, 0.001)
        np.testing.assert_allclose(
            x, [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [1.0, -1.0, 0.0], [0.0, 0.0, 0.0]], atol=1.0e-9
        )
        self.assertEqual(r["extraActive"], 2)
        self.assertEqual(r["minSlackMm"], 0)
        x, r = reaction(g, d, n, guards, 0.04)
        np.testing.assert_allclose(x[2], g[2], atol=1.0e-9)
        self.assertEqual(r["extraNodes"], 2)

    def test_guards(self):
        for bad in (
            [1.5, 0.0, 1.0, 0.0],
            [0, 0.0, 3.0, 0.0],
            [4, 1.0, 0.0, 0.0],
            [3, 1.0, 0.0, 0.0, 3, 0.0, 1.0, 0.0],
            [0, float("nan"), 0.0, 0.0],
        ):
            with self.assertRaises(ValueError):
                read_guards(bad, 4, 4, True)

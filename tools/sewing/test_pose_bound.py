"""Geometric lower bounds should hold even if a placement sees the targets."""

import unittest

import numpy as np

from pose_bound import certify, distances, minimum_miss, sampled


class PoseBound(unittest.TestCase):
    def test_exact_similarity(self):
        p = np.array([[1.0, 2.0], [0.0, 0.0], [1.0, 0.3], [0.8, 2.0]])
        q = p @ np.array([[0.7, 0.4], [-0.4, 0.7]]) + [94.0, 140.0]
        result = minimum_miss(p, q)
        self.assertLess(result["upperPx"], 1.0e-6)
        self.assertAlmostEqual(result["lowerPx"], 0.0)
        self.assertAlmostEqual(result["fittedScalePxPerMm"], 0.65**0.5)
        self.assertGreater(minimum_miss(p, q * [-1, 1])["lowerPx"], 0.3)

    def test_bent_middle(self):
        p = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
        q = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 0.0]])
        result = minimum_miss(p, q)
        self.assertAlmostEqual(result["upperPx"], 1.0, places=5)
        self.assertAlmostEqual(result["lowerPx"], 1.0, places=5)
        with self.assertRaises(ValueError):
            certify(p, q, np.array(result["estimate"]), np.array(result["dual"]) * 1.2)
        with self.assertRaises(ValueError):
            minimum_miss(np.zeros_like(p), q)

    def test_cropped_paths(self):
        paths = [np.array([[0.0, 0.0], [1.0, 0.0]]), np.array([[3.0, 0.0], [3.0, 2.0]])]
        # The gap between the paths is not an observed edge.
        d = distances(paths, np.array([[2.0, 0.0], [0.4, 0.2], [3.4, 0.7]]))
        np.testing.assert_allclose(d, [1.0, 0.2, 0.4])
        q = sampled(paths, 0.5)
        self.assertEqual(len(q), 8)
        np.testing.assert_allclose(distances(paths, q), 0.0, atol=1.0e-12)

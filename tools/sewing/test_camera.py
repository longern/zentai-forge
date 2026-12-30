"""Independent replay of positive depth, kernel and error bounds."""

import copy
import unittest
import numpy as np

from camera import search, lower, upper


class CameraTests(unittest.TestCase):
    def fixture(self):
        rng = np.random.default_rng(116)
        x = rng.normal(size=(18, 3)) * [400.0, 230.0, 20.0]
        X = np.c_[x, np.ones(len(x))]
        h = np.array(
            [[1.3, 0.05, 0.5, 440.0], [0.02, 1.17, 0.2, 599.0], [0.0002, -0.0003, 0.003, 1.0]]
        )
        y = X @ h.T
        u = y[:, :2] / y[:, 2, None]
        return x, X, u

    def test_positive_depth_and_oblique_projection(self):
        x, X, u = self.fixture()
        check = search(x, u)
        self.assertEqual(check["lowerPx"], 0.0)
        self.assertLess(check["upperPx"], 0.025)
        upper(X, u, check["upperPx"], check["camera"])
        with self.assertRaises(ValueError):
            upper(X, u, 10000.0, -np.array(check["camera"]))

    def test_rational_certificate_rejects_modified_evidence(self):
        x, X, u = self.fixture()
        u[:3] += [72.0, 51.0]
        a = search(x, u)
        self.assertGreater(a["lowerPx"], 1.0)
        lower(X, u, a["lowerPx"], a["witness"])
        upper(X, u, a["upperPx"], a["camera"])
        with self.assertRaises(ValueError):
            lower(X, u, a["upperPx"] + 0.01, a["witness"])
        with self.assertRaises(ValueError):
            upper(X, u, a["lowerPx"], a["camera"])
        q = copy.deepcopy(a["witness"])
        q["null"][0][0] += 0.1
        with self.assertRaises(ValueError):
            lower(X, u, a["lowerPx"], q)
        q["basis"][0] = q["basis"][1]
        with self.assertRaises(ValueError):
            lower(X, u, a["lowerPx"], q)

    def test_rank_required(self):
        x, _, u = self.fixture()
        with self.assertRaises(ValueError):
            search(x * [[1, 1, 0]], u)

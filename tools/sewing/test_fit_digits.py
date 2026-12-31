import unittest
from types import SimpleNamespace

import numpy as np

from fit_digits import derivative, potential, straight, zone


class FingerSizing(unittest.TestCase):
    def test_oriented_metric_affine_patch(self):
        vertices = np.array([[1.0, 1.0, 0.0], [1.0, 4.0, 0.0], [1.0, 4.0, -2.0]])
        face = np.array([[0, 1, 2]])
        g, area = straight(vertices, face)
        self.assertAlmostEqual(area[0], 3.0)
        # Same triangle in physical paper coordinates with a translation.
        q = np.array([[4.0, 5.0], [7.0, 5.0], [7.0, 3.0]])
        f = derivative(q, face, g)
        np.testing.assert_allclose(f[0], np.eye(2), atol=1e-12)
        reflected = derivative(q, face[:, [0, 2, 1]], g)
        self.assertEqual(potential(reflected, area, 0.92, 72.0, 0.82)[0], np.inf)
        angle = 0.517
        c, s = np.cos(angle), np.sin(angle)
        z = f @ np.array([[c, -s], [s, c]])
        self.assertAlmostEqual(
            potential(z, area, 0.92, 72.0, 0.82)[0], potential(f, area, 0.92, 72.0, 0.82)[0]
        )

    def test_inverse_stretch_gradient_including_short_axis_barrier(self):
        f = np.array(
            [
                [[1.13, 0.22], [-0.007, 0.99]],
                [[0.73, -0.19], [0.315, 1.28]],
                [[0.96, 0.0], [0.0, 0.96]],
            ]
        )

        def value(a):
            return potential(a, np.array([2.0, 1.27, 1.85]), 0.92, 72.0, 0.82)

        energy, gradient = value(f)
        self.assertGreater(energy, 0.0)
        for i in np.ndindex(f.shape):
            d = np.zeros_like(f)
            d[i] = 1e-6
            self.assertAlmostEqual(
                gradient[i], (value(f + d)[0] - value(f - d)[0]) / (2e-6), places=7
            )

    def test_both_lips_receive_the_same_weight_and_the_palm_tapers_off(self):
        # Opposite poles on an octahedron, attached at vertices on two
        # faces. The equator is half a tip-to-tip geodesic away.
        x = np.array(
            [
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [-1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, -1.0],
            ]
        )
        t = np.array(
            [[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1], [5, 2, 1], [5, 3, 2], [5, 4, 3], [5, 1, 4]]
        )
        p = SimpleNamespace(
            block=dict(
                triangleAndWeights=np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [4.0, 0.0, 0.0]])
            ),
            weld=np.array([0, 1, 2, 1]),
        )
        mask = zone(p, x, t, [0, 5], 0.25, 0.75)
        np.testing.assert_allclose(mask, [1.0, 0.5, 1.0, 0.5], atol=1e-12)
        np.testing.assert_allclose(zone(p, x * 2.7 + 4.0, t, [5, 0], 0.25, 0.75), mask, atol=1e-12)
        np.testing.assert_allclose(
            zone(p, x, t, [0, 5], 0.25, 0.49), [1.0, 0.0, 1.0, 0.0], atol=1e-12
        )

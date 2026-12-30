import unittest
import numpy as np
from photo_regions import boundaries, capsule_intervals, radius, robust_length
from lines import reverse_strokes, segments


class PanelBoundary(unittest.TestCase):
    def setUp(self):
        self.faces = np.array([[0, 1, 2], [2, 3, 0]])
        self.p = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]])

    def test_same_panel_and_different_panels(self):
        a, e = boundaries(self.faces, self.p, np.array(["M", "M"]))
        self.assertEqual(len(e), 4)
        self.assertTrue(e.all())
        d, q, i = radius([7.0, 1.0], a)
        self.assertAlmostEqual(d, 1.0)
        np.testing.assert_allclose(q, [7.0, 0.0])
        b, rim = boundaries(self.faces, self.p, np.array(["M", "A"]))
        self.assertEqual(len(rim), 5)
        d, q, i = radius([7.0, 5.0], b)
        self.assertFalse(rim[i])
        np.testing.assert_allclose(q, [6.0, 6.0])
        self.assertAlmostEqual(d, 2**0.5)

    def test_circle_can_change_label_between_probes(self):
        # A cross of radius one at (5.55,4.45) fits in the lower region.
        # The full disc also samples the upper region.
        b, _ = boundaries(self.faces, self.p, np.array(["a", "b"]))
        p = np.array([5.55, 4.45])
        q = p + np.array([[0, 0], [1.0, 0], [0, -1.0], [-1.0, 0.0], [0.0, 1.0]])
        self.assertTrue((q[:, 0] > q[:, 1]).all())
        self.assertLess(radius(p, b)[0], 1.0)

    def test_both_sides_of_shared_photo_feature(self):
        border, _ = boundaries(self.faces, self.p, np.array([0, 1]))

        def inspect(curve):
            return reverse_strokes(
                segments(curve), self.p[self.faces], np.array([True, False]), border, 1.0
            )

        r = inspect([[0, 0], [10, 10]])
        self.assertAlmostEqual(r["matching"], 0.0)
        self.assertAlmostEqual(r["shared"], 1.0)
        self.assertAlmostEqual(r["robust"], 0.0)
        r = inspect([[-1.0, 5.0], [11.0, 5.0]])
        self.assertAlmostEqual(r["matching"], 5 / 12)
        self.assertAlmostEqual(r["outside"], 1 / 6)
        self.assertAlmostEqual(r["other"], 5 / 12)
        self.assertAlmostEqual(r["robust"], (4.0 - 2**0.5) / 12)


class Intervals(unittest.TestCase):
    def test_cap_and_axis_and_reversed(self):
        v = segments([[0.0, 0.0], [5.0, 0.0]])
        for a, b, width in [
            ([-2, 0], [7, 0], 2.0),
            ([-2, 0.6], [7, 0.6], 2.4),
            ([2.0, -3.0], [2.0, 4.0], 5.0),
            ([6.0, -4.0], [6.0, 2.0], 6.0),
            ([4.0, 1.0], [1.0, 1.0], 0.0),
        ]:
            for q in [(a, b), (b, a)]:
                self.assertAlmostEqual(robust_length(np.array([q], float), v, 1), width)

    def test_capsule_union(self):
        a, b = np.array([-2.0, 0.0]), np.array([8.0, 0.0])
        v = segments([[0.0, 1.0], [0.0, -1.0], [1.0, -1.0], [1.0, 1.0]])
        v = np.concatenate([v, v + [5.0, 0.0]])
        np.testing.assert_allclose(capsule_intervals(a, b, v, 1.0), [[0.1, 0.4], [0.6, 0.9]])
        self.assertAlmostEqual(robust_length(np.array([[a, b]]), v, 1.0), 4.0)

    def test_random_raster_agrees_to_quadrature_bound(self):
        rng = np.random.default_rng(421)
        z = (np.arange(1001) + 0.5) / 1001
        for _ in range(36):
            a, b = rng.normal(size=(2, 2))
            v = rng.normal(size=(6, 2, 2))
            q = a + (b - a) * z[:, None]
            axis = v[:, 1] - v[:, 0]
            u = q[:, None] - v[:, 0]
            s = ((u * axis).sum(2) / (axis * axis).sum(1)).clip(0, 1)
            r = rng.uniform(0.03, 0.54)
            d = np.linalg.norm(u - axis * s[:, :, None], axis=2).min(1)
            estimate = np.mean(d > r)
            exact = robust_length(np.array([[a, b]]), v, r) / np.linalg.norm(b - a)
            self.assertLess(abs(estimate - exact), len(v) / len(z) + 1.0e-9)

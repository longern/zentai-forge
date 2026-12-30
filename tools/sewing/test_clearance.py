"""Analytic checks of adaptive distance bounds over triangle interiors."""

import unittest

import numpy as np

from clearance import enclose, quarter
from verify import area, norm


class Plane:
    def nearest(self, x):
        y = x.copy()
        y[:, 2] = 0.0
        return np.zeros(len(y), int), y, None


class Points:
    def __init__(self, points):
        self.points = points

    def nearest(self, x):
        k = norm(x[:, None] - self.points).argmin(1)
        return k, self.points[k], None


class Coverage(unittest.TestCase):
    def setUp(self):
        self.face = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])

    def test_quarter_preserves_area_and_order(self):
        t = np.array([self.face, 2 * self.face])
        q = quarter(t)
        labels = [0, 0, 0, 1, 1, 1, 0, 1]
        np.testing.assert_allclose(area(q), 0.25 * area(t)[labels])
        np.testing.assert_allclose(area(q).sum(0), area(t).sum(0))

    def test_inclined_triangle_and_multiple_regions(self):
        # x <= 1/2 covers exactly 3/4 of the sloped triangle.
        t = np.array([self.face, self.face + [0, 0, 2]])
        r = enclose(Plane(), t, np.arange(2), radius=0.5, tolerance=0.015, extent=0.02)
        for row, v, largest in zip([*r["groups"], r["whole"]], [0.75, 0, 0.375], [1.0, 3.0, 3.0]):
            self.assertLessEqual(row["nearLower"], v + 1.0e-9)
            self.assertGreaterEqual(row["nearUpper"], v - 1.0e-9)
            self.assertLessEqual(row["nearUpper"] - row["nearLower"], 0.015)
            self.assertLessEqual(row["maxLowerMm"], largest)
            self.assertGreaterEqual(row["maxUpperMm"], largest)
            self.assertLessEqual(row["maxUpperMm"] - row["maxLowerMm"], 0.02)

    def test_worst_point_interior_despite_zero_at_every_vertex(self):
        tri = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 3**0.5 / 2, 0.0]])
        r = enclose(Points(tri), tri[None], np.array([0]), radius=0.25, tolerance=0.015, extent=0.004)
        maximum = 1 / np.sqrt(3)
        actual = np.pi / (8 * np.sqrt(3))
        whole = r["whole"]
        self.assertLessEqual(whole["nearLower"], actual)
        self.assertGreaterEqual(whole["nearUpper"], actual)
        self.assertTrue(whole["maxLowerMm"] <= maximum <= whole["maxUpperMm"])
        self.assertGreater(whole["maxLowerMm"], 0.5)
        with self.assertRaisesRegex(ValueError, "not attained"):
            enclose(Points(tri), tri[None], np.array([0]), radius=0.25, max_depth=0)


if __name__ == "__main__":
    unittest.main()

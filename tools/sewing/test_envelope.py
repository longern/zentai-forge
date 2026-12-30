"""Simple analytic distances and bounds for the fixed layout check."""

import unittest
import numpy as np
from envelope import boundary, closest, envelope
from cutstock import plan


class Envelope(unittest.TestCase):
    def test_translate_without_scaling_or_rotation(self):
        p = dict(
            panels=["a", "b"],
            panelPerFace=[0, 0, 1, 1],
            xy=[
                0.0,
                0.0,
                10.0,
                0.0,
                10.0,
                30.0,
                0.0,
                30.0,
                11.0,
                5.0,
                14.0,
                5.0,
                14.0,
                9.0,
                11.0,
                9.0,
            ],
            index=[0, 1, 2, 2, 3, 0, 4, 5, 6, 6, 7, 4],
        )
        original = list(p["xy"])
        result = plan(p, [15.0, 25.0], 4.0, 2.0)
        self.assertEqual(original, p["xy"])
        a, b = result["widths"]
        self.assertFalse(a["feasible"])
        self.assertFalse(a["infeasibilityProved"])
        self.assertTrue(b["feasible"])
        self.assertGreaterEqual(b["gapMm"], 4.0 - 1.0e-6)
        self.assertEqual(b["lengthMm"], 34.0)
        self.assertAlmostEqual(b["borderMm"], 2.0)
        self.assertFalse(any(b["contours"].values()))
        inside = dict(p, xy=original[:8] + [2.0, 5.0, 5.0, 5.0, 5.0, 9.0, 2.0, 9.0])
        with self.assertRaises(ValueError):
            plan(inside, [25.0], 4.0, 2.0)

    def test_nonvertex_minimum(self):
        x = np.array(
            [[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0], [4.5, 1.17], [6.0, 0.5], [6.0, 3.0]]
        )
        t = np.array([[0, 1, 2], [2, 3, 0], [4, 5, 6]])
        borders = [boundary(t[:2], len(x)), boundary(t[2:], len(x))]
        self.assertEqual(len(borders[0]), 4)
        result = envelope(x, t, borders, ["front", "rear"], np.array([6.0, 4.0]))
        self.assertEqual(result["widthMm"], 6.0)
        self.assertEqual(result["lengthMm"], 4.0)
        self.assertTrue(result["withinFrame"])
        self.assertAlmostEqual(result["netAreaMm2"], 16 + 1.5 * 2.5 / 2.0)
        self.assertAlmostEqual(result["fixedLayoutMinIntervalMm"], 0.5)
        link = result["pairs"][0]
        self.assertEqual(link["start"], "rear")
        self.assertEqual(link["edge"], [1, 2])
        self.assertAlmostEqual(link["fraction"], 1.17 / 4)
        np.testing.assert_allclose(link["toMm"], [4.0, 1.17])

    def test_offset_along_edge_is_not_shape_error(self):
        a = np.array([[0.0, 1.0], [1.0, 1.0], [3.0, 1.0]])
        b = np.array([[0.0, 1.0], [2.0, 1.0], [3.0, 1.0]])
        edges = np.array([[0, 1], [1, 2]])
        self.assertEqual(closest(a, [1], b, edges)["gapMm"], 0.0)
        self.assertEqual(np.linalg.norm(a[1] - b[1]), 1.0)
        with self.assertRaises(ValueError):
            closest(a, [1], b, np.array([[0, 0]]))

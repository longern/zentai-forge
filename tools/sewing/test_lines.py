"""Analytic controls for the independent line comparison."""

import unittest
import numpy as np

from lines import clip_stroke, compare, directed, segments


class FeatureTests(unittest.TestCase):
    square = np.array([[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]], [[0.0, 0.0], [1.0, 1.0], [0.0, 1.0]]])

    def test_clips_once_and_preserves_parent_barycentrics(self):
        s = segments([[-1, 0.25], [2, 0.25]])
        ids, w, r = clip_stroke(s, self.square, np.array([1, 1]))
        self.assertAlmostEqual(r["visibleFraction"], 1 / 3)
        self.assertAlmostEqual(r["outsideFraction"], 2 / 3)
        self.assertAlmostEqual(r["hiddenFraction"], 0.0)
        self.assertEqual(ids.tolist(), [1, 0])
        predicted = w @ self.square[ids]
        np.testing.assert_allclose(
            predicted, [[[0, 0.25], [0.25, 0.25]], [[0.25, 0.25], [1, 0.25]]], atol=1e-10
        )
        np.testing.assert_allclose(w.sum(2), 1.0)

    def test_back_is_occluded(self):
        s = segments([[0, 0.25], [1, 0.25]])
        ids, w, r = clip_stroke(s, self.square, np.array([-1, 1]))
        self.assertEqual(ids.tolist(), [1])
        self.assertAlmostEqual(r["visibleFraction"], 0.25)
        self.assertAlmostEqual(r["hiddenFraction"], 0.75)
        self.assertAlmostEqual(r["outsideFraction"], 0.0)
        self.assertAlmostEqual(float((w @ self.square[ids])[0, 1, 0]), 0.25)
        ids, w, r = clip_stroke(s, self.square, np.array([-1, -1]))
        self.assertEqual(len(ids), 0)
        self.assertIsNone(compare(w @ self.square[ids], s, np.array([1.0, 0.0])))

    def test_shared_edge_and_reverse(self):
        for pts in [[[0.0, 0.0], [1.0, 1.0]], [[1.0, 1.0], [0.0, 0.0]]]:
            s = segments(pts)
            ids, w, r = clip_stroke(s, self.square, np.array([-1, 1]))
            self.assertEqual(len(ids), 1)
            self.assertAlmostEqual(r["visibleFraction"], 1.0)
            self.assertAlmostEqual(r["sourceLength"], 2**0.5)
            np.testing.assert_allclose(w @ self.square[ids], s, atol=1e-10)

    def test_bidirectional_coverage_and_arclength(self):
        a = segments([[0, 0], [3, 0], [8, 0]])
        b = segments([[8, 4], [0, 4]])
        axis = np.array([0.0, 1.0])
        result = compare(b, a, axis)
        for item, sign in [("photoToVisible", 1), ("visibleToPhoto", -1)]:
            self.assertAlmostEqual(result[item]["medianPx"], 4.0)
            self.assertAlmostEqual(result[item]["p95Px"], 4.0)
            self.assertAlmostEqual(result[item]["longitudinalPx"], sign * 4)
            self.assertAlmostEqual(result[item]["orientationMedianDeg"], 0.0)
        tiny = segments([[3, 0], [4, 0]])
        self.assertAlmostEqual(directed(tiny, a, axis)["p95Px"], 0.0)
        self.assertGreater(directed(a, tiny, axis)["p95Px"], 3.0)

    def test_bad_data(self):
        for pts in [[[0, 0]], [[0, 0], [0, np.nan]], [[0, 0], [0, 0]]]:
            with self.assertRaises(ValueError):
                clip_stroke(segments(pts), self.square, np.array([1, 1]))


if __name__ == "__main__":
    unittest.main()

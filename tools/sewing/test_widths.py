import unittest
import numpy as np

from trace_arcs import chart, coverage, subarc, walk
from pattern import Rim
from widths import certificate, norm
from chords import lower_bound


class WidthTests(unittest.TestCase):
    def test_equal_seams_can_require_local_easing_in_opposite_directions(self):
        pair = [[[0, 0], [6, 0], [6, 8]], [[0, 0], [0, 14]]]
        check = walk(pair, [(0, "stripe", [[7, 1], [1, 8]])])
        self.assertTrue(check["ordered"])
        self.assertAlmostEqual(check["lengthMismatch"], 0)
        self.assertEqual(check["spansPx"], [[7, 8], [7, 6]])
        self.assertTrue(np.allclose(check["spanMismatch"], [1/7, 1/6]))
        self.assertEqual(check["marks"][0]["uniformFeedOffsetOnBPx"], -1)
        self.assertEqual(check["marks"][0]["distanceToCurvePx"], [1, 1])

    def test_walk_reports_crossed_marks_and_handles_unmarked_curves(self):
        pair = [[[0, 0], [0, 10]], [[0, 1], [20, 1]]]
        a = walk(pair, [])
        self.assertEqual(a["spansPx"], [[10, 20]])
        self.assertEqual(a["spanMismatch"], [1])
        b = walk(pair, [(0, "a", [[0, 8], [2, 1]]), (1, "b", [[0, 2], [8, 1]])])
        self.assertFalse(b["ordered"])
        self.assertEqual([m["group"] for m in b["marks"]], ["b", "a"])
        self.assertIsNone(b["spanMismatch"])

    def test_boundary_displacement_with_short_chords(self):
        values = [9.0, 8.0, 285.0]
        result = lower_bound(values, 218.0)
        self.assertEqual(result["radiusMm"], 33.5)
        self.assertEqual(result["active"], 1)
        wide = lower_bound(values, 299.0)
        self.assertEqual(wide["radiusMm"], 0.5)
        self.assertEqual(wide["active"], 3)
        self.assertEqual(lower_bound(values, 303.0)["radiusMm"], 0.0)

    def test_chord_certificate_for_translated_and_rotated_panels(self):
        g = np.random.default_rng(3412)
        for _ in range(100):
            n = int(g.integers(1, 8))
            a = g.normal(size=(n, 2, 2)) * 160
            delta = g.normal(size=a.shape) * 5
            c = a + delta
            radius = norm(delta).max()
            lengths = norm(c[:, 0] - c[:, 1])
            path = lengths.sum() + g.uniform(0, 5)
            r = lower_bound(norm(a[:, 0] - a[:, 1]), path)
            self.assertLessEqual(r["radiusMm"], radius + 1.0e-8)

    def test_known_shear_cannot_be_excluded(self):
        g = np.random.default_rng(27)
        for _ in range(10):
            v = [g.normal(size=(22, 2)) for _ in range(6)]
            h = g.normal(size=(2, 2))
            lengths = np.array([norm(a @ h).sum() for a in v])
            result = certificate([v], [lengths * g.uniform(1.05, 1.18, size=6)])
            self.assertFalse(result["excluded"])
            self.assertAlmostEqual(result["relaxedErrorLowerMm"], 0.0)

    def test_homothetic_curves_have_exact_bound(self):
        v = np.array([[10.0, 1.0], [0.0, 2.0], [-3.0, 4.0]])
        a = certificate([[v, 2 * v]], [[118.0, 105.0]])
        # Need length >=100 and double the length <=100. An equal
        # expansion of the two admissible intervals requires 100/3.
        self.assertTrue(a["excluded"])
        self.assertAlmostEqual(a["relaxedErrorLowerMm"], 100 / 3, places=6)
        self.assertAlmostEqual(a["chestToHip"]["highestProjectionRatio"], 0.5)
        self.assertAlmostEqual(a["chestToHip"]["errorLowerMm"], 100 / 3)
        for angle in np.arange(0, 2 * np.pi, 0.03):
            r = np.array([np.cos(angle), np.sin(angle)])
            x = np.array([abs(t @ r).sum() for t in [v, 2 * v]])
            self.assertLessEqual(x @ a["weights"], 1.0e-7)

    def test_track_choices_are_a_relaxation(self):
        v = np.eye(2)
        tracks = [[v, 2 * v], [3 * v, 4 * v]]
        angles = certificate(tracks, [[118, 105]] * 2)
        # The two cases separately imply incompatible targets. Mixing
        # numerator and denominator from two trials admits more ratios.
        self.assertTrue(all(certificate([q], [[118, 105]])["excluded"] for q in tracks))
        self.assertFalse(angles["excluded"])


class TraceTests(unittest.TestCase):
    def setUp(self):
        self.rim = Rim([[0, 0], [4, 0], [4, 4], [0, 4], [0, 0]])

    def test_wrapping_both_ways(self):
        for a, b in [(14.0, 2.0), (2.0, 14.0)]:
            u, d, chord, err = chart(self.rim, self.rim([a, b]))
            self.assertEqual(abs(d[0]), 4.0)
            q, points = subarc(self.rim, u[0], d[0])
            self.assertTrue(np.allclose(points[1], [0.0, 0.0]))
            self.assertEqual(q[1], 0.5)
            self.assertAlmostEqual(chord[0], np.sqrt(8.0))
            self.assertEqual(err, 0.0)

    def test_bisected_chord_requires_both_sides(self):
        c = np.array([[0.0, 2.0], [1.0, 1.0], [2.0, 0.0]])
        mate = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]])
        u, d, _, err = chart(self.rim, c, paired=(self.rim, mate))
        self.assertTrue(np.allclose(d, [2.0, 2.0]))
        self.assertAlmostEqual(u[1], 0.0)
        self.assertAlmostEqual(err, np.sqrt(2.0))
        mate[1, 0] += 0.2
        with self.assertRaises(ValueError):
            chart(self.rim, c, paired=(self.rim, mate))
        with self.assertRaises(ValueError):
            chart(self.rim, c)
        with self.assertRaises(ValueError):
            chart(self.rim, np.array([[0, 0], [3, 0], [2, 0]]))

    def test_total_length_cannot_hide_a_duplicate(self):
        coverage([(2.0, -4.0), (2.0, 12.0)], 16.0)
        with self.assertRaises(ValueError):
            coverage([(2.0, -4.0), (1.9, 12.0)], 16.0)

import copy
import unittest
import numpy as np

from loop_bound import strip, solve_period, check_period, check_path


class BeltTests(unittest.TestCase):
    def cylinder(self, n=12):
        # Unroll one cut in a prism. The duplicate rim has two material
        # addresses but the azimuth of one sewn vertex, even at the cut.
        k = np.arange(n)
        phase = 2 * np.pi * k / n + 0.08
        y = np.array([[8 * np.cos(v), h, 8 * np.sin(v)] for h in (-7.0, 7.0) for v in phase])
        t = np.array(
            [r for i in k for r in ([i, (i + 1) % n, i + n], [(i + 1) % n + n, i + n, (i + 1) % n])]
        )
        q = np.array([[3.0 * i, h] for h in (0.0, 9.0) for i in range(n + 1)])
        w = np.array([r for i in k for r in ([i, i + 1, i + n + 1], [i + n + 2, i + n + 1, i + 1])])
        return y, t, q[w]

    def test_one_turn_bound_holds_when_cut_changes(self):
        n = 12
        y, t, q = self.cylinder(n)
        for angle in (0.0, 0.84, 1.42, 3.11):
            a, b = np.sin(angle), np.cos(angle)
            A = np.array([[b, 0.0, -a], [0.0, 1.0, 0.0], [a, 0.0, b]])
            ids, jump, sep = strip(np.zeros(3), A, y, t, 2.0)
            self.assertGreater(sep, 7.0)
            self.assertEqual(len(ids), 2 * n)
            result = solve_period(t, q, jump)
            L = check_period(t, q, jump, result)
            self.assertAlmostEqual(L, 3 * n, places=4)
            # A sloping belt crosses several different faces.
            lengths = np.hypot(
                3.0,
                np.sin(np.arange(n + 1) * 2 * np.pi / n)[1:]
                - np.sin(np.arange(n + 1) * 2 * np.pi / n)[:-1],
            )
            self.assertGreater(lengths.sum(), L)
            bad = copy.deepcopy(result)
            bad["periodMm"] *= 1.005
            with self.assertRaisesRegex(ValueError, "gradient"):
                check_period(t, q, jump, bad)
            bad = copy.deepcopy(result)
            bad["potentialMm"][0] += 5.0
            with self.assertRaisesRegex(ValueError, "gradient"):
                check_period(t, q, jump, bad)

    def test_axis_crossing_has_no_certificate(self):
        y, t, q = self.cylinder()
        self.assertLess(strip(np.array([7.0, 0.0, 0.0]), np.eye(3), y, t, 2.0)[-1], 2.0)
        x = np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 2.0], [-1.0, 0.0, -2.0]])
        self.assertEqual(strip(np.zeros(3), np.eye(3), x, np.arange(3)[None], 0.1)[-1], 0.0)

    def test_chain_checks_both_sides_and_rejects_shortcuts(self):
        t = np.array([[0, 1, 2], [2, 1, 3], [2, 3, 0], [0, 3, 1]])
        y = np.array([[0.0, 0.0, 0.0], [9.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        q = np.tile(np.array([[0.0, 0.0], [3.0, 0.0], [0.0, 4.0]]), (4, 1))
        w = np.arange(12).reshape(4, 3)
        a = check_path(q, w, y, t, [1, 0], 1.0, 1.5)
        self.assertAlmostEqual(a["minScale"], 7.0 / 4.5)
        with self.assertRaises(ValueError):
            check_path(q, w, y, t, [1, -1], 1.0, 1.5)
        with self.assertRaises(ValueError):
            check_path(q, w, y, t, [1, 0, 1], 1.0, 1.5)

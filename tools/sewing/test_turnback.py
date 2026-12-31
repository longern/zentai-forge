"""Keep both the turn toward the upper and the fold onto the sole visible."""

from unittest import TestCase

import numpy as np

from turnback import bound_strip, floor_grid, strip


class ProjectedMargin(TestCase):
    def setUp(self):
        # The material is a single 20 by 10 rectangle split along a diagonal.
        self.q = np.array([[0.0, 0.0], [20.0, 0.0], [20.0, 10.0], [0.0, 10.0]])
        self.t = np.array([[0, 3, 1], [1, 3, 2]])
        self.line = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]])
        floor = np.array(
            [[[0.0, 0.0, -1.0], [0.0, 0.0, 11.0]], [[0.0, 0.0, 11.0], [0.0, 0.0, 22.0]]]
        )
        self.grid = floor_grid(floor, 4.0, 16.0)

    def test_allowance_toward_sole_counts_the_stretched_distance(self):
        for dy, lower in [(-1.3, 1.2), (0.9, 9.0)]:
            # The stitch itself lies 9 mm up. On one lip it slopes up,
            # on the opposite lip it slopes down over both triangles.
            v = np.c_[np.zeros(len(self.q)), 9.0 + dy * self.q[:, 1], self.q[:, 0]]
            for path in [self.line, self.line[::-1]]:
                p, ids = strip(self.q[self.t], v[self.t], path, 6.0)
                result = bound_strip(p, ids, self.grid)
                self.assertAlmostEqual(result["lowerMm"], lower, places=4)

    def test_inside_round_tip_and_oblique_corners(self):
        # Fully interior, so all edges of the cap come from the strip.
        q = np.array([[-30.0, -30.0], [0.0, 30.0], [30.0, -30.0]])
        line = np.array([[-3.0, -4.0], [3.0, 4.0]])
        v = np.c_[q, np.ones(3)]
        p, ids = strip(q[None], v[None], line, 6.0)
        u = p.reshape(-1, 3)[:, :2]
        axis = (line[1] - line[0]) / 10
        unit = np.arange(0.0, 2 * np.pi, 0.01)
        d = np.stack([np.cos(unit), np.sin(unit)])
        delta = (u @ d).max(0) - (line @ d).max(0)
        self.assertGreaterEqual(delta.min(), 6.0 - 1.0e-7)
        self.assertLessEqual(delta.max(), 6.03)
        self.assertAlmostEqual((u @ axis).max(), 11.0, places=5)
        self.assertTrue((ids == 0).all())

    def test_exclude_remote_endpoints_and_cover_both_corners(self):
        # Both clipped segment ends contribute at constant z. The strip
        # dips at the beginning of the second slab only.
        lines = np.array(
            [
                [[0.0, 8.0, 0.0], [0.0, 5.0, 19.0]],
                [[0.0, 6.0, 11.0], [0.0, 3.0, 11.0]],
                [[0.0, 0.0, 21.0], [0.0, 0.2, 22.0]],
            ]
        )
        result = bound_strip(lines, np.arange(3), self.grid)
        self.assertAlmostEqual(result["lowerMm"], 3.0, places=4)
        self.assertEqual(result["segment"], 1)

    def test_degenerate_path_or_flipped_cells_rejected(self):
        v = np.c_[self.q, np.ones(4)]
        for t, line in [(self.t, self.line[[0, 0]]), (self.t[:, ::-1], self.line)]:
            with self.assertRaises(ValueError):
                strip(self.q[t], v[t], line, 6.0)

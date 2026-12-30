"""Independent tubular geometry with no Zentai example or photograph."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from forearm import frame, sections


def tube(sides=8, narrow=1.0):
    a = 2 * np.pi * np.arange(sides) / sides
    xy = np.column_stack([np.cos(a), np.sin(a)])
    x = np.vstack(
        [np.column_stack((r * xy, np.full(sides, z))) for z, r in ((-1.25, 1.0), (0.15, narrow))]
    )
    u = np.arange(sides)
    v = (u + 1) % sides
    t = np.vstack([np.c_[u, v, v + sides], np.c_[v + sides, u + sides, u]])
    return t, x


class Tube(unittest.TestCase):
    def test_moments_are_exact_for_a_square(self):
        t, x = tube(4)
        axis = np.array([0.0, 0.0, 1.0])
        q, h, I = sections(t, x, np.zeros(3), axis, np.array([-0.8, -0.1, 0.0]))
        np.testing.assert_allclose(q[:, 2], [-0.8, -0.1, 0.0], atol=1.0e-13)
        np.testing.assert_allclose(q[:, :2], 0.0, atol=1.0e-12)
        np.testing.assert_allclose(h, 4 * np.sqrt(2))
        np.testing.assert_allclose(I, 4 * np.sqrt(2) * 2 / 3)
        # Opening the seam and adding a second disjoint component both
        # invalidate the section, even if a centroid could be computed.
        for tri, pts in ((t[:-1], x), (np.vstack([t, t + len(x)]), np.vstack([x, x + [0, 4, 0]]))):
            with self.assertRaisesRegex(ValueError, "incomplete"):
                frame(tri, pts, np.zeros(3), axis, 1.0)

    def test_recovers_axis_and_transfers_between_scales(self):
        t, x = tube(12)
        R = Rotation.from_rotvec([-0.37, 0.16, 0.42]).as_matrix()
        axis = R[:, 2]
        O = np.array([30.0, -12.0, 100.0])
        for scale in (1.0, 37.0, 285.0):
            pts = x @ R.T * scale + O
            hand = O + 0.55 * scale * R[:, 0]
            guide = frame(t, pts, hand, axis, scale)
            np.testing.assert_allclose(guide.direction, axis, atol=1.0e-9)
            np.testing.assert_allclose(guide.origin, O, atol=1.0e-9)
            u = np.linspace(-1.5, 0.5, 21)
            turn = guide.twist(O + (scale * u[:, None]) * axis)
            np.testing.assert_allclose(turn, np.clip(u + 1, 0, 1), atol=1.0e-12)
            np.testing.assert_allclose(guide.guide["priorOffsetMm"], 0.55 * scale)
            np.testing.assert_allclose(guide.guide["axisResidualMm"], 0.0, atol=1.0e-9)

    def test_narrow_end_turns_faster(self):
        t, x = tube(20, 0.5)
        guide = frame(t, x, np.zeros(3), np.array([0, 0, 1]), 1.0)
        a = guide.twist(np.array([[0.0, 0.0, s] for s in (-1.0, -0.75, -0.5, -0.25, 0.0)]))
        np.testing.assert_allclose(a[[0, -1]], [0.0, 1.0], atol=1.0e-12, rtol=0.0)
        self.assertTrue((np.diff(a) > 0).all())
        self.assertTrue((np.diff(a, 2) > 0).all())


if __name__ == "__main__":
    unittest.main()

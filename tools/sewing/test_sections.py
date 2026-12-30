"""Small analytic shells with a disconnected limb in the same plane."""

from types import SimpleNamespace
import unittest

import numpy as np
import scipy.sparse as sp

from bands import Bands, Margins, stencil
from equilibrium import Settings
from sections import chamber, frame
from tape import circuit, windows
from verify import section_segments, norm


def square_column(offset, scale):
    loop = np.array([[-1.0, -1], [1, -1], [1, 1], [-1, 1]]) * scale + offset
    x = np.vstack((loop, loop))
    vertices = np.c_[x[:, 0], np.repeat([-1.0, 1.0], 4), x[:, 1]]
    faces = []
    for i in range(4):
        j = (i + 1) % 4
        faces.extend([[i, j, j + 4], [i, j + 4, i + 4]])
    return vertices, np.array(faces)


class Circuits(unittest.TestCase):
    def test_wraparound_and_both_moving_stations(self):
        a = np.array([10.0, 16.0, 24.0, 13.0, 21.0])
        b = np.array([12.0, 18.0, 22.0, 14.0, 13.0])
        starts = np.array([0.01, 0.21, 0.45, 0.66, 0.74, 0.92, 0.98])
        w = 25.0
        p, A, B = windows(a, b, starts, w)
        L = a.sum()
        x = np.r_[0.0, np.cumsum(np.tile(a, 2))]
        y = np.r_[0.0, np.cumsum(np.tile(b, 2))]
        np.testing.assert_allclose(
            p, (np.interp(starts * L + w, x, y) - np.interp(starts * L, x, y)) / w
        )
        rng = np.random.default_rng(57)
        u, v = rng.normal(size=(2, len(a)))

        def eval_at(t):
            return windows(a + u * t, b + v * t, starts, w)[0]

        step = 1.0e-5
        np.testing.assert_allclose(
            (eval_at(step) - eval_at(-step)) / (2 * step), A @ u + B @ v, atol=1.0e-8
        )

    def test_oblique_angular_velocity_includes_axial_slip(self):
        x, t = square_column([0.0, 0.0], 12.0)
        # Keep the plane fixed while oblique edge intersections slide.
        axis = 0.11
        c = np.cos(axis)
        s = np.sin(axis)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
        x[:, 1] *= 10.0
        x[:4, 0] *= 0.9
        q = np.arange(t.size).reshape(-1, 3)
        rng = np.random.default_rng(259)
        p = x[t.ravel()][:, [0, 2]] + 0.15 * rng.normal(size=(t.size, 2))
        x += rng.normal(size=x.shape)
        u = rng.normal(size=x.shape)
        v = rng.normal(size=p.shape)

        def evaluate(h):
            return circuit(x + h * u, t, p + h * v, q, np.zeros(3), R, width=14.3, pitch=3.4)

        _, Z, Q, _ = evaluate(0.0)
        step = 1.0e-5
        d = (evaluate(step)[0] - evaluate(-step)[0]) / (2 * step)
        np.testing.assert_allclose(d, Z @ u.ravel() + Q @ v.ravel(), atol=1.0e-8)

    def test_small_component_by_interior_point(self):
        a, t = square_column([2.0, 1.0], 1.0)
        b, u = square_column([-9.0, -5.0], 4.0)
        x = np.vstack([a, b])
        T = np.vstack([t, 8 + u])
        q = x[:, [0, 2]] * 1.5

        def perimeter(points):
            return norm(points[:, 1] - points[:, 0]).sum()

        _, y, _ = section_segments(x, T, q, T, 0.25)
        self.assertAlmostEqual(perimeter(y), 32.0)
        ids, z, v = section_segments(x, T, q, T, 0.25, through=[2.0, 1.0])
        self.assertTrue(max(ids) < 8)
        np.testing.assert_allclose(z[:, 1], np.roll(z[:, 0], -1, axis=0))
        self.assertAlmostEqual(perimeter(z), 8.0)
        self.assertAlmostEqual(perimeter(v), 12.0)
        D = stencil(x, T, T, ids, 0.25, len(q))
        np.testing.assert_allclose(norm(D @ q), norm(v[:, 1] - v[:, 0]))
        np.testing.assert_allclose(D @ np.ones(len(x)), 0.0)
        with self.assertRaises(ValueError):
            section_segments(x, T, q, T, 0.25, through=[-1.0, 0.0])
        with self.assertRaises(ValueError):
            section_segments(x, T[1:], q, T[1:], 0.25, through=[2.0, 1.0])

    def test_no_arbitrary_choice_for_ambiguous_loop(self):
        x, t = square_column([0.0, 0.0], 1.0)
        q = np.vstack((x, x * 2.0))
        T = np.vstack((t, 8 + t))
        with self.assertRaises(ValueError):
            section_segments(q, T, q, T, 0.0, through=[0.0, 0.0])

    def test_plane_is_orthogonal_and_gap_distinguishes_chord(self):
        a = np.array([[-4.0, -4.0], [4.0, -4.0], [4.0, 4.0], [0.0, 2.0], [-4.0, 4.0]])
        b = np.delete(a, 3, axis=0)
        q = np.c_[a[:, 0], 0.4 * a[:, 0] + 0.9 * a[:, 1], a[:, 1]] + np.array([30.0, -50.0, 200.0])
        c, A = frame(q)
        self.assertGreater(np.linalg.det(A), 0.999999)
        np.testing.assert_allclose(A.T @ A, np.eye(3), atol=1.0e-9)
        np.testing.assert_allclose(((q - c) @ A)[:, 1], 0.0, atol=1.0e-9)
        y = chamber(a, b)
        self.assertAlmostEqual(y["meanSupportExcessMm"], 0.0)
        self.assertTrue(y["bodyHullInside"])
        self.assertAlmostEqual(y["maxHullBridgeMm"], y["maxInPlaneGapMm"])
        self.assertLessEqual(abs(y["maxInPlaneGapMm"] - 2.0), y["maxPlanarGapErrorBoundMm"])
        self.assertAlmostEqual(chamber(a, b * 1.25)["meanSupportExcessMm"], 4 / np.pi)
        self.assertFalse(chamber(a, b * 0.99)["bodyHullInside"])

    def test_material_perimeter_gradient(self):
        x, t = square_column([0.0, 0.0], 12.0)
        # Every cut triangle gets separate material nodes.
        p = SimpleNamespace(xy=x[t.ravel()][:, [0, 2]], tri=np.arange(t.size).reshape(t.shape))
        d = stencil(x, t, p.tri, np.arange(len(t)), 0.35, len(p.xy))
        op = Bands.__new__(Bands)
        op.D = sp.vstack([d, d], format="csr")
        op.length = np.array([105.0, 82.0])
        op.sum = sp.kron(sp.eye(2), np.ones((1, len(t))), format="csr")
        s = Settings()
        rng = np.random.default_rng(442)
        dp = rng.normal(size=p.xy.shape)
        xy = p.xy + 0.02 * rng.normal(size=p.xy.shape)
        score, g = op.fit(xy, s)
        self.assertGreater(score, 0)
        eps = 1.0e-5
        fd = (op.fit(xy + eps * dp, s)[0] - op.fit(xy - eps * dp, s)[0]) / (2 * eps)
        np.testing.assert_allclose((g * dp).sum(), fd, rtol=1.0e-6)
        self.assertGreater(dp.ravel() @ (op.metric(xy, s) @ dp.ravel()), 0.0)
        np.testing.assert_allclose(g.sum(0), 0.0, atol=1.0e-9)

    def test_paper_gap_differential_and_rigid_translation(self):
        p = SimpleNamespace(
            xy=np.array([[0.0, 0.0], [4.0, 0.0], [1.0, 2.0], [7.0, 2.0], [12.0, 4.0]]),
            links=np.array([[0, 1], [1, 4], [2, 3]]),
        )
        barrier = Margins(p, 1.4)
        move = np.tile([140.0, 32.0], 5)
        self.assertEqual(barrier.cost(move, 1800.0)[0], 0.0)
        move[5] -= 1.25
        value, g = barrier.cost(move, 1800.0)
        self.assertGreater(value, 0.0)
        np.testing.assert_allclose(g.reshape(-1, 2).sum(0), 0.0, atol=1.0e-9)
        d = np.random.default_rng(887).normal(size=move.shape)
        eps = 1.0e-6
        fd = (barrier.cost(move + d * eps, 1800.0)[0] - barrier.cost(move - d * eps, 1800.0)[0]) / (
            2 * eps
        )
        self.assertAlmostEqual(fd, g @ d, delta=1.0e-5)
        p.xy[2] = [0.7, -1.0]
        with self.assertRaises(ValueError):
            Margins(p, 1.0)

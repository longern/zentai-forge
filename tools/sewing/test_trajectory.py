"""Directional checks of the inverse solve on synthetic shapes with independent UVs."""

import tempfile
import unittest

import numpy as np

from arcs import perimeters, slice_cost
from trajectory import LocalPatch, compile_library


class ArcTests(unittest.TestCase):
    def test_cyclic_windows(self):
        # Nonuniform intervals. Some samples wrap the cut, others cover
        # only part of one interval. Both lengths are allowed to change.
        space = np.array([8.3, 43.5, 18.0, 4.0, 25.0])
        flat = np.array([8.0, 39.0, 13.0, 4.1, 28.0])
        rng = np.random.default_rng(42)
        for k in range(6):
            a, b = rng.normal(size=(2, len(space)))
            _, gx, gq = perimeters(space, flat)
            eps = 1.0e-6
            values = [perimeters(space + i * a, flat + i * b)[0] for i in (eps, -eps)]
            fd = (values[0] - values[1]) / (2 * eps)
            np.testing.assert_allclose(gx @ a + gq @ b, fd, rtol=1.0e-6, atol=1.0e-5)
        for args in [(space, np.zeros_like(flat)), (space * 0.1, flat), (-space, flat)]:
            with self.assertRaises(ValueError):
                perimeters(*args)

    def test_sliding_cross_section_on_independent_charts(self):
        shell = np.array([[0.0, 0.0, 0.0], [7.0, 84.0, 7.0], [68.0, -3.0, 0.0], [0.0, 3.0, 51.0]])
        t = np.array([[2, 1, 3], [0, 3, 2], [0, 1, 3], [2, 0, 1]])
        q = shell[t].reshape(-1, 3)[:, [0, 2]] * np.array([0.91, 0.83])
        q += np.repeat(np.arange(4), 3)[:, None] * 100.0
        flat = np.arange(12).reshape(4, 3)
        levels = [22.0, 36.0]
        rng = np.random.default_rng(88)

        def loss(x, p):
            return slice_cost(x, t, p, flat, levels)

        val, dx, dq = loss(shell, q)
        self.assertGreater(val, 0.0)
        for k in range(5):
            z = rng.normal(size=shell.shape)
            p = rng.normal(size=q.shape)
            eps = 1.0e-6
            y = [loss(shell + i * z, q + i * p)[0] for i in (eps, -eps)]
            expect = (y[0] - y[1]) / (2 * eps)
            np.testing.assert_allclose(
                (dx * z).sum() + (dq * p).sum(), expect, rtol=2.0e-6, atol=1.0e-4
            )
        np.testing.assert_allclose(dq.reshape(4, 3, 2).sum(1), 0.0, atol=1.0e-8)


class TrajectoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as temp:
            cls.lib = compile_library(temp)

    def experiment(self, scale, extra=False):
        q = np.array(
            [[0.0, 0.0], [10.0, 0.0], [0.0, -10.0], [32.0, 0.0], [33.0, -10.0], [22.0, -10.0]]
        )
        target = np.array([[0.0, 0.0, 0.0], [11.0, 0.2, 0.0], [1.0, 10.0, 0.0], [12.0, 10.5, 0.0]])
        target[:, 1] *= scale
        t = np.array([[0, 1, 2], [1, 3, 2]])
        uv = np.arange(6).reshape(2, 3)
        normals = np.tile([0.0, 0.0, 1.0], (4, 1))
        locked = np.array([True, False, False, False])
        frames = np.zeros((4, 4))
        if extra:
            frames[3] = np.array([0.8, 0.0, -0.6, 0.14])
        model = LocalPatch(
            self.lib, t, uv, target, normals, normals[:2], locked, frames, [395.0, 290.0]
        )
        z = target.copy()
        z[1:, 2] = [0.1, -0.1, 0.3]
        return model, z, q

    def test_adjoint_momentum_contacts_and_area_barrier(self):
        rng = np.random.default_rng(54)
        for scale, extra in [(1.06, False), (0.83, True), (0.13, True)]:
            m, z, q = self.experiment(scale, extra)
            direction = rng.normal(size=q.shape)
            force = rng.normal(size=z.shape)
            for steps, backing in [(1, 1.5), (8, 0.0), (36, 1.5)]:

                def run(a):
                    return m.forward(q + a * direction, z, backing, steps)

                x, adj = run(0.0)
                self.assertTrue(np.all(np.isfinite(x)))
                eps = 1.0e-6
                fd = ((run(eps)[0] - run(-eps)[0]) * force).sum() / (2 * eps)
                grad = adj(force)
                np.testing.assert_allclose((grad * direction).sum(), fd, rtol=3.0e-6, atol=3.0e-7)
                # Each chart can be translated separately on paper.
                np.testing.assert_allclose(grad.reshape(2, 3, 2).sum(1), 0.0, atol=1.0e-9)
                np.testing.assert_allclose(adj(2.0 * force), grad * 2.0, atol=1.0e-12)

    def test_bad_contacts_and_paper_ids_are_rejected(self):
        m, z, q = self.experiment(1.0)
        for paper in (q[:5], q[::-1], q * 0):
            with self.assertRaises(ValueError):
                m.forward(paper, z, 1.5, 10)
        with self.assertRaises(ValueError):
            m.forward(q, z, np.inf, 4)
        with self.assertRaises(ValueError):
            m.forward(q, z, 0.0, -1)


if __name__ == "__main__":
    unittest.main()

"""Checks specific to the unsupported-turn material fit."""

from types import SimpleNamespace
from unittest import TestCase

import numpy as np
from relief import jacobian
from rim import FairRim, angle, wrap
from routing.seat import MetricGuard, FoldCost, TurnLimit, Ridge, Settings, support


class SeatTest(TestCase):
    def test_distance_crosses_seams_but_not_another_limb(self):
        # Coincident chart addresses on two separate, closed tetrahedra.
        # The first and second faces are joined only by paperToSewn.
        t = np.array([[0, 2, 1], [1, 2, 3], [0, 1, 3], [0, 3, 2]])
        weld = np.vstack([t, t + 4]).ravel()
        v = np.array([[0, 0], [9, 0], [0, 9], [21, 14]], float)
        p = SimpleNamespace(weld=weld, tri=np.arange(24).reshape(-1, 3), xy=v[weld % 4])
        y = np.c_[np.tile(v[:, 0], 2), [0, 1, 2, 4, 0, 1, 2, 1000], np.tile(v[:, 1], 2)]
        n = np.tile([0.0, 1.0, 0.0], (len(y), 1))
        self.assertFalse(support(p, y, y, n, 0.05).any())
        z = y.copy()
        z[[0, 7], 1] += 6.0
        s = support(p, y, z, n, 0.05)
        self.assertEqual(s[0], 1.0)
        self.assertGreater(s[3], 0.0)
        self.assertFalse(s[4:].any())
        s = support(p, y, z, n, 0.011)
        self.assertEqual(s[3], 0.0)

    def test_material_and_pose_gradient_with_contact_and_in_plane_movement(self):
        q = np.array([[0.0, 0.0], [0.0, 10.0], [10.0, 0.0]])
        t = np.array([[0, 1, 2]])
        x = np.c_[q[:, 0], np.zeros(3), q[:, 1]]
        y = x + np.array([[0.0, 1.0, 0.0], [1.0, 1.5, -2.0], [11.0, 8.0, 2.0]])
        n = np.tile([0.0, 1.0, 0.0], (3, 1))
        sub = SimpleNamespace(t=t, y=x, ids=np.arange(3))
        plane = SimpleNamespace(nearest=lambda v: (None, v * [1, 0, 1]))
        data = SimpleNamespace(body=plane, normals=n)
        _, area = jacobian(q, t)
        ridge = Ridge(sub, data, area, np.ones(3), Settings())

        def ev(q, y):
            return ridge.cost(y, 0.0, jacobian(q, t)[0])

        s, dy, dq = ev(q, y)
        self.assertGreater(s, 0.0)
        self.assertGreater(np.linalg.norm(dq), 0.0)
        for a, b in [(q, dq[0]), (y, dy)]:
            for ij in np.ndindex(a.shape):
                value = a[ij]
                a[ij] = value + 1.0e-5
                plus = ev(q, y)[0]
                a[ij] = value - 1.0e-5
                minus = ev(q, y)[0]
                a[ij] = value
                self.assertAlmostEqual((plus - minus) / 2.0e-5, b[ij], delta=0.0002)

    def test_new_crease_counted_once_with_pose_gradient(self):
        ref = np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
        tri = np.array([[0, 2, 1], [1, 2, 3]])
        hinge = FoldCost(ref, tri, np.ones(2), np.ones(2))
        self.assertEqual(len(hinge.i), 1)
        self.assertEqual(hinge.cost(ref)[0], 0)
        for degrees in (32, 55, 70, 110, 130):
            phi = np.radians(degrees)
            y = ref.copy()
            y[3] = [(1 + np.cos(phi)) / 2, (1 + np.cos(phi)) / 2, np.sqrt(0.5) * np.sin(phi)]
            energy, grad = hinge.cost(y)
            self.assertEqual(energy > 0, degrees > 50)
            # A crease already present on the underlying form is allowed.
            self.assertEqual(FoldCost(y, tri, np.ones(2), np.ones(2)).cost(y)[0], 0)
            for ij in np.ndindex(y.shape):
                z = y.copy()
                z[ij] += 1.0e-6
                plus = hinge.cost(z)[0]
                z[ij] -= 2.0e-6
                minus = hinge.cost(z)[0]
                self.assertAlmostEqual((plus - minus) / 2.0e-6, grad[ij], delta=1.0e-7)

    def test_limit_regular_arc_not_pattern_corner_or_dart(self):
        ref = np.array([[0.0, 0.0], [8.0, 0.0], [16.0, 0.0], [8.0, 10.0]])
        p = SimpleNamespace(
            xy=ref,
            tri=np.array([[0, 1, 3], [1, 2, 3]]),
            links=np.array([[0, 1], [1, 2], [2, 3], [3, 0]]),
        )
        rim = FairRim(p, ref)
        guard = TurnLimit(rim, ref, ref, np.ones(len(rim.b), bool), 5.0)

        def evaluate(q, cost):
            vec, _, _, G = rim.derivatives(q)
            value, d = cost.cost(wrap(rim.L @ angle(vec)))
            return value, rim.D.T @ (G * (rim.L.T @ d)[:, None])

        self.assertEqual(evaluate(ref, guard)[0], 0.0)
        q = ref.copy()
        q[1, 1] = -3.0
        val, g = evaluate(q, guard)
        self.assertGreater(val, 0.0)
        dart = TurnLimit(rim, ref, ref, rim.b != 1, 5.0)
        self.assertEqual(evaluate(q, dart)[0], 0.0)
        for ij in np.ndindex(q.shape):
            z = q.copy()
            z[ij] += 1.0e-6
            plus = evaluate(z, guard)[0]
            z[ij] -= 2.0e-6
            minus = evaluate(z, guard)[0]
            self.assertAlmostEqual((plus - minus) / 2.0e-6, g[ij], delta=1.0e-7)
        self.assertLess(np.max(abs(g.sum(axis=0))), 1.0e-10)

    def test_reject_slivers_before_sheet_collapses(self):
        q = np.array([[0.0, 0.0], [0.0, 7.0], [10.0, 0.0], [11.0, 8.0]])
        tri = np.array([[0, 1, 2], [1, 3, 2]])
        fit = MetricGuard(q, tri, 1.0)
        r = 0.64
        R = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
        self.assertEqual(fit.cost(q @ R + 6.0)[0], 0.0)
        self.assertEqual(fit.cost(q * 1.3)[0], 0.0)
        for a, b in [(0.47, 1.6), (0.24, 1.24), (1.09, 1.85), (0.42, 0.42), (2.0, 2.0)]:
            v = (q * [a, b]) @ R + 2.0
            value, g = fit.cost(v)
            self.assertGreater(value, 0)
            for ij in np.ndindex(v.shape):
                z = v.copy()
                z[ij] += 1.0e-5
                plus = fit.cost(z)[0]
                z[ij] -= 2.0e-5
                minus = fit.cost(z)[0]
                self.assertAlmostEqual((plus - minus) / 2.0e-5, g[ij], delta=1.0e-6)
        self.assertGreater(fit.cost(q * [0.01, 1])[0], fit.cost(q * [0.2, 1])[0] * 100)

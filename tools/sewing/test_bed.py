"""Table contact and membrane tests on two triangulations of a square."""

import tempfile
import importlib.util
import contextlib
import io
import unittest
import numpy as np
from bed import MobileLay, MobileParameters, library
from bed_check import nonpenetration, oblique
from bed_tangent import hinge_response, metric
from reaction import membrane


def fan(size=2.0):
    # CCW upper fan, CW rear fan. No glued interior vertices.
    x = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5], [0.5, 0.5]]) * size
    a = np.array([[i, (i + 1) % 4, 4] for i in range(4)])
    b = np.array([[(i + 1) % 4, i, 5] for i in range(4)])
    faces = np.vstack([a, b])
    side = np.r_[np.ones(4), -np.ones(4)]
    raw = x[faces] * [1.0, -1.0]
    raw[4:, :, 1] *= -1
    return dict(T=faces, s=side, U=raw, b=np.arange(4), x=x)


class HeightField(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.lib = library(cls.folder.name)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def setUp(self):
        self.data = fan()
        self.config = MobileParameters(layer_gap=0.3, minimum_fraction=0.0, radial_strength=0.0)
        self.table = MobileLay(self.data, (395.0, 290.0), self.config, self.lib)
        self.x = np.c_[self.data["x"], np.array([0.0, 0.0, 0.0, 0.0, 0.2, 0.0])]

    def test_axis_fixture_is_separate_and_reports_its_own_load(self):
        from arrange import Fixture

        table = self.table
        frame = {"armL": np.array([[0.0, 1.0], [2.0, 1.0]])}
        observed = {"armL": np.array([[0.0, 0.0], [2.0, 1.0]])}
        f = Fixture(self.x[:, :2], table.mass, frame, observed, radius=2.0)
        z = self.x.copy()
        z[:, 2] += 0.4
        z[4, 2] += 0.18
        first = table.objective(z)
        before = metric(table, z, 0.0, exact=True)
        self.assertTrue(np.isfinite(first[0]))
        self.assertNotIn("directionalGuide", first[2])
        table.fixture = f
        second = table.objective(z)
        self.assertGreater(second[0], first[0])
        record = f.diagnose(z)
        self.assertAlmostEqual(second[0] - first[0], record["energyMilliNmm"])
        dz = np.random.default_rng(877).normal(size=z.shape)
        e, p = f.energy(z)
        np.testing.assert_allclose(p, second[1] - first[1], atol=1.0e-8)
        K = metric(table, z, 0.0, exact=True) - before
        a, g = f.energy(z + 0.0001 * dz)
        b, h = f.energy(z - 0.0001 * dz)
        np.testing.assert_allclose(K @ dz.ravel(), ((g - h) / 0.0002).ravel(), atol=1.0e-8)
        self.assertAlmostEqual((a - b) / 0.0002, float(np.sum(p * dz)), places=7)
        self.assertAlmostEqual(e, f.energy(z + [3.0, 7.0, 4.0])[0])
        self.assertGreater(record["maxForceN"], 0.0)
        np.testing.assert_allclose(p[:, 2], 0.0)

    @unittest.skipUnless(importlib.util.find_spec("cvxopt"), "requires the offline table solver")
    def test_free_support_relaxation(self):
        from bed_solve import run, measure
        from table import balance

        for size in (6.0, 10.0, 40.0):
            data = fan(size)
            table = MobileLay(data, (395.0, 290.0), MobileParameters(), self.lib)
            x = np.c_[data["x"], [0.52, 0.49, 0.5, 0.47, 0.72, 0.24]]
            self.assertEqual(measure(table, x)["tableN"], 0.0)
            with contextlib.redirect_stdout(io.StringIO()):
                z, trace = run(table, x, 60)
            self.assertTrue(np.all(np.diff([q["energyMilliNmm"] for q in trace]) <= 0.0))
            self.assertTrue(any(q["curvature"] for q in trace))
            self.assertTrue(balance(table, z)[0]["passed"])
            self.assertGreater(oblique(table, z)["minimumFractionCapped"], 0.25)
            unsupported = z.copy()
            unsupported[:, 2] += 0.3
            self.assertFalse(balance(table, unsupported)[0]["passed"])
            table.pins[:] = 2.0
            with self.assertRaises(ValueError):
                run(table, x, 2)

    def test_closed_form_integral(self):
        table = self.table
        val, g = table.contact(self.x, True)
        # g = 0.1*w with w the barycentric coordinate of the centre.
        self.assertAlmostEqual(table.cover[4], 4.0)
        self.assertAlmostEqual(table.cover[3], 4.0)
        self.assertAlmostEqual(val, 0.5 * self.config.contact * 0.1**2 * 4.0 / 6.0)
        self.assertAlmostEqual(g[4, 2], -self.config.contact * 0.1 * 4.0 / 6.0)
        self.assertAlmostEqual(table.cover[1], self.config.contact * 0.1 * 4.0 / 3.0)
        self.assertAlmostEqual(table.cover[2], 0.0)
        self.assertAlmostEqual(table.cover[5], self.config.contact * 0.1)
        d = np.zeros_like(self.x)
        d[4, 2] = 1.0
        j = table.tangent(self.x)
        self.assertAlmostEqual(np.linalg.norm(j @ d.ravel()) ** 2, self.config.contact * 4.0 / 6.0)
        # The search metric must not stiffen a common translation.
        np.testing.assert_allclose(j @ np.tile([1.0, 2.0, 3.0], len(d)), 0.0, atol=1.0e-13)
        self.x[4, 2] = -0.12
        self.assertFalse(np.isfinite(table.contact(self.x, True)[0]))
        table.contact(self.x, True, strict=False)
        self.assertAlmostEqual(table.cover[2], -0.12)
        self.x[4, 2] = 0.7
        val, g = table.contact(self.x, True)
        self.assertAlmostEqual(val, 0.0)
        np.testing.assert_allclose(g, 0.0, atol=1.0e-12)

    def test_nonmatching_intersections_and_horizontal_traction(self):
        x = self.x
        x[4] = [0.73, 1.21, 0.37]
        x[5] = [1.44, 0.33, 0.08]
        x[:4, 2] = [0.06, 0.02, 0.14, 0.01]
        val, g = self.table.contact(x, True, strict=False)
        self.assertAlmostEqual(self.table.cover[4], 4.0)
        self.assertGreater(self.table.cover[6], 4.0)
        self.assertGreater(val, 0.0)
        np.testing.assert_allclose(g.sum(0), 0.0, atol=1.0e-13)
        self.assertAlmostEqual(np.cross(x, g).sum(0)[2], 0.0)
        self.assertGreater(np.linalg.norm(g[:, :2]), 1.0e-3)
        self.check_derivative(lambda v: self.table.contact(v, strict=False), x)

    def test_contact_barrier(self):
        x = self.x
        x[4] = [0.85, 1.11, 0.174]
        x[5] = [1.07, 0.92, 0.079]
        x[:4, 2] = [0.11, 0.063, 0.139, 0.102]
        value, g = self.table.contact(x, True)
        self.assertTrue(np.isfinite(value))
        self.assertGreater(self.table.cover[7], 0.0)
        self.assertLess(self.table.cover[7], 0.5)
        J = self.table.tangent(x)
        np.testing.assert_allclose(J @ np.tile([1.0, 2.0, 3.0], len(x)), 0.0, atol=1.0e-12)
        np.testing.assert_allclose(g.sum(0), 0.0, atol=1.0e-12)
        self.check_derivative(self.table.contact, x)
        self.check_derivative(lambda v: self.table.objective(v)[:2], x)
        e = np.linalg.eigvalsh(metric(self.table, x).toarray())
        self.assertGreater(e.min(), 0.0)
        check = nonpenetration(
            x, self.table.t, self.table.s, self.table.thickness, self.config.ground
        )
        self.assertTrue(check["passed"])
        self.assertAlmostEqual(check["minGapFraction"], self.table.cover[7], places=6)
        x[5, 2] = -0.001
        self.assertFalse(np.isfinite(self.table.objective(x)[0]))

    def test_crease_tangent(self):
        r = np.random.default_rng(65)
        F = r.normal(size=(11, 2, 3))
        d = r.normal(size=F.shape)

        def normals(u):
            n = np.cross(u[:, 0], u[:, 1])
            return n / np.linalg.norm(n, axis=1)[:, None]

        fd = (normals(F + 1.0e-6 * d) - normals(F - 1.0e-6 * d)) / 2.0e-6
        np.testing.assert_allclose(
            fd, (hinge_response(F) @ d.reshape(-1, 6, 1))[:, :, 0], atol=1.0e-8
        )

    def test_second_variation(self):
        # Neither the positive search matrix nor its stabilization is
        # used in this test. Include compressed and oblique facets, the
        # sliding closest point on a short rim, and contact and free areas.
        rng = np.random.default_rng(3829)
        for strength, sigma in [(0.0, 0.0), (12.0, 0.0), (12.0, 0.016)]:
            cfg = MobileParameters(
                layer_gap=0.3, minimum_fraction=0.0, radial_strength=strength, witness_radius=sigma
            )
            table = MobileLay(self.data, (355.0, 280.0), cfg, self.lib)
            for size in (0.14, 0.23, 0.53, 0.86, 1.23):
                x = self.x.copy()
                x[:, :2] += 0.18 * (rng.random((6, 2)) - 0.5)
                x[:, :2] *= size
                x[:, 2] = [0.191, 0.23, 0.215, 0.186, 0.268, 0.152]
                h = metric(table, x, 0.0, exact=True)
                np.testing.assert_allclose(h.toarray(), h.toarray().T, rtol=1.0e-10, atol=1.0e-7)
                d = rng.normal(size=x.shape)
                delta = 2.0e-7
                fd = (table.objective(x + delta * d)[1] - table.objective(x - delta * d)[1]) / (
                    2.0 * delta
                )
                analytic = (h @ d.ravel()).reshape(x.shape)
                self.assertLess(np.linalg.norm(fd - analytic) / np.linalg.norm(fd), 2.0e-7)
                self.assertLess(np.max(abs(h @ np.tile([1.0, -2.0, 0.0], len(x)))), 1.0e-6)

    def test_oblique_guard(self):
        z = self.x.copy()
        z[4] = [0.85, 1.11, 0.174]
        z[5] = [1.07, 0.92, 0.079]
        z[:4, 2] = [0.11, 0.063, 0.139, 0.102]
        cfg = MobileParameters(layer_gap=0.3, minimum_fraction=0.0)
        t = MobileLay(self.data, (395.0, 290.0), cfg, self.lib)

        def difference(v):
            val, g = t.contact(v, True)
            base, h = self.table.contact(v, True)
            return val - base, g - h

        val, g = difference(z)
        self.assertGreater(val, 0.0)
        self.assertAlmostEqual(val, t.cover[9])
        # High stiffness near a closing fold. Fourth-order differences
        # separate a gradient bug from truncation error in that regime.
        for index in np.ndindex(z.shape):
            d = np.zeros_like(z)
            d[index] = 1.0e-5
            fm2, fm, fp, fp2 = [difference(z + t * d)[0] for t in (-2, -1, 1, 2)]
            self.assertAlmostEqual((fm2 - 8 * fm + 8 * fp - fp2) / 12.0e-5, g[index], delta=1.0e-6)
        np.testing.assert_allclose(g.sum(0), 0.0, atol=1.0e-8)
        np.testing.assert_allclose(np.cross(z, g).sum(0), 0.0, atol=1.0e-8)
        J = t.tangent(z)
        np.testing.assert_allclose(J @ np.tile([1.0, 2.0, 3.0], len(z)), 0.0, atol=1.0e-8)
        cert = oblique(t, z)
        self.assertGreater(cert["active"], 0)
        self.assertAlmostEqual(cert["energyMilliNmm"], val)
        self.assertAlmostEqual(cert["minimumFractionCapped"], t.cover[10])
        # Rigid rotation changes the projected-layer potential. The
        # additional radial potential must remain the same.
        a = 0.17
        y = z @ np.array([[np.cos(a), 0.0, np.sin(a)], [0.0, 1.0, 0.0], [-np.sin(a), 0.0, np.cos(a)]])
        self.assertAlmostEqual(difference(y)[0], val)
        self.assertAlmostEqual(oblique(t, y)["energyMilliNmm"], val)

    def test_radial_witnesses(self):
        # Nonmatching tessellations, varying thickness and oblique creases.
        cfg = MobileParameters(layer_gap=0.3, minimum_fraction=0.0, radial_reach=0.94)
        t = MobileLay(self.data, (395.0, 290.0), cfg, self.lib)
        rng = np.random.default_rng(104)
        count = 0
        for _ in range(56):
            z = self.x.copy()
            z[4:, :2] = rng.uniform(0.12, 1.88, (2, 2))
            z[:4, 2] = rng.uniform(0.12, 0.18, 4)
            z[4, 2] = rng.uniform(0.19, 0.28)
            z[5, 2] = rng.uniform(0.01, 0.08)
            t.thickness[4:] = rng.uniform(0.07, 0.22, 2)
            t.contact(z, True)
            cert = oblique(t, z)
            self.assertAlmostEqual(cert["energyMilliNmm"], t.cover[9], places=7)
            self.assertAlmostEqual(cert["minimumFractionCapped"], t.cover[10], places=8)
            count += cert["active"]
        self.assertGreater(count, 100)

    def test_finite_clearance_and_free_table(self):
        config = MobileParameters(layer_gap=0.3, radial_strength=0.0)
        table = MobileLay(self.data, (395.0, 290.0), config, self.lib)
        x = self.x.copy()
        x[:, 2] += 0.3
        x[4, 2] = 0.36
        self.assertFalse(np.isfinite(table.objective(x)[0]))
        with self.assertRaises(ValueError):
            nonpenetration(x, table.t, table.s, table.thickness, 0.24, config.minimum_fraction)
        x[4, 2] = 0.448
        x[:4, 2] = [0.144, 0.136, 0.171, 0.139]
        self.assertTrue(np.isfinite(table.objective(x)[0]))
        self.check_derivative(lambda y: table.objective(y)[:2], x)
        x[:, 2] = -0.3
        y, steps = table.lift(x)
        self.assertTrue(steps > 0)
        self.assertTrue(np.array_equal(y[:, :2], x[:, :2]))
        self.assertTrue(np.all(x[:, 2] == -0.3))
        check = nonpenetration(y, table.t, table.s, table.thickness, 0.24, config.minimum_fraction)
        self.assertGreater(check["minGapFraction"], 0.8)
        self.assertTrue(np.isfinite(table.objective(y)[0]))

    def test_crossing_diagonals_without_any_contained_vertex_violation(self):
        # All four interior vertices on each layer have 0.4 mm clearance.
        # The crossing diagonals nevertheless penetrate by 0.3 mm.
        ring = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])
        x = np.vstack([2 * ring, ring, ring])
        z = np.c_[x, np.r_[np.ones(4), [0.7, 1.4, 0.7, 1.4], [0.3, 1.0, 0.3, 1.0]]]

        def square(k):
            t = []
            for i in range(4):
                j = (i + 1) % 4
                t.extend([(i, j, k + j), (i, k + j, k + i)])
            return t

        upper = square(4) + [(4, 5, 6), (4, 6, 7)]
        lower = square(8) + [(8, 9, 11), (9, 10, 11)]
        T = np.vstack([upper, np.array(lower)[:, ::-1]])
        sign = np.repeat([1.0, -1.0], 10)
        U = x[T].copy()
        U[:, :, 1] *= -sign[:, None]
        info = dict(x=x, T=T, s=sign, U=U, b=np.arange(4))
        table = MobileLay(info, (395.0, 290.0), self.config, self.lib)
        self.assertFalse(np.isfinite(table.contact(z)[0]))
        table.contact(z, True, strict=False)
        self.assertAlmostEqual(table.cover[2], -0.3)
        with self.assertRaises(ValueError):
            nonpenetration(z, T, sign, table.thickness, 0.24)
        lifted, _ = table.lift(z)
        self.assertTrue(np.array_equal(lifted[:, :2], z[:, :2]))
        proof = nonpenetration(lifted, T, sign, table.thickness, 0.24)
        self.assertGreater(proof["minGapFraction"], 0.8)
        z[4:8, 2] += 0.4
        proof = nonpenetration(z, T, sign, table.thickness, 0.24)
        self.assertGreaterEqual(proof["edgeIntersections"], 1)
        self.assertAlmostEqual(proof["minGapFraction"], 0.1 / 0.3)

    def test_gravity_and_support(self):
        t = self.table
        z = self.x.copy()
        z[:, 2] += 0.25
        e, g, components = t.objective(z)
        # Two square sheets, 8 mm² total.
        gravity = 8 * self.config.gsm * self.config.gravity * 1.0e-6
        np.testing.assert_allclose(g.sum(0), [0.0, 0.0, gravity], atol=1.0e-10)
        self.assertAlmostEqual(components["ground"], 0.0)
        z[:, 2] -= 0.02
        _, g, _ = t.objective(z)
        self.assertAlmostEqual(g[:, 2].sum(), gravity - 0.01 * 4 * self.config.contact)

    def test_membrane_gradient_and_reference(self):
        z = self.x.copy()
        z[4] = [0.57, 1.12, 0.43]
        z[5] = [1.03, 0.82, 0.071]
        # Avoid kinks in the second derivative at .06 and .12 mm.
        z[:4, 2] = [0.16, 0.08, 0.124, 0.13]
        table = self.table
        self.check_derivative(table.membrane, z)
        self.check_derivative(lambda x: table.objective(x)[:2], z)
        t = table.t
        data = self.data
        mats = data["U"] * [1.0, -1.0]
        # Check against the discrete force energy used in the standing audit.
        # Give each face distinct normals to allow for the fold orientation.
        flat = t.ravel()
        block = np.arange(t.size).reshape(-1, 3)
        directions = np.zeros_like(z[flat])
        directions[:, 2] = np.repeat(data["s"], 3)
        E, f, _, _ = membrane(
            z[flat], block, mats, directions, table.law, (np.array([], int), np.empty((0, 3)))
        )
        table.k[:] = 0.0
        cost, g = table.membrane(z)
        expected = np.zeros_like(z)
        np.add.at(expected, flat, f)
        self.assertAlmostEqual(E, cost)
        np.testing.assert_allclose(g, expected, atol=1.0e-10)

    def check_derivative(self, cost, z):
        value, g = cost(z)
        self.assertTrue(np.isfinite(value))
        for index in np.ndindex(z.shape):
            delta = np.zeros_like(z)
            delta[index] = 1.0e-6
            fd = (cost(z + delta)[0] - cost(z - delta)[0]) / 2e-6
            self.assertAlmostEqual(fd, g[index], delta=1.0e-6)

    def test_fold_inversion_rejected(self):
        self.x[4, 0] = -1
        self.assertFalse(np.isfinite(self.table.objective(self.x)[0]))

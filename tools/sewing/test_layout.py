"""Independent checks of the layout energies, fold and reverse query.

Run: python3 tools/sewing/test_layout.py
No trial fixture or reference illustrations are used.
"""

import ctypes as c
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np

from layout import (
    cut_fractions,
    determinant,
    material,
    release_crossings,
    simple_boundary,
    smooth_operator,
    unfold,
)
from turn import fold_segments, nearest
from reverse import invert
from photo import hip_axes


class SplitQuality(unittest.TestCase):
    def test_section_independent_of_camera_and_triangulation(self):
        torso = np.array([[0.0, -470.0], [0.0, 0.0]])
        edge = np.array([[-125.0, -150.0], [125.0, -150.0], [125.0, -45.0], [-125.0, -45.0]])
        expected = np.array([[-62.5, -77.5], [62.5, -77.5]])
        for k in (-2.7, -0.9, 0.15, 1.21):
            c, s = np.cos(k), np.sin(k)

            def move(x):
                return x @ np.array([[c, -s], [s, c]]) + [740.0, -1055.0]

            for triangles in [[[0, 1, 2], [0, 2, 3]], [[0, 1, 3], [3, 1, 2]]]:
                np.testing.assert_allclose(
                    hip_axes(move(torso), move(edge[triangles])), move(expected)
                )

    def test_minimum_area_bound_on_both_diagonals(self):
        # Edges CD are shared across triangles of very different size.
        n = np.array([1.0, -60.0, -1.0, 40.0])
        u = np.array([0, 0, 2])
        v = np.array([1, 2, 3])
        parent = np.array([1, 2])
        area = np.array([1.0, 6.0, 24.0])
        hits = np.array([0, 1, 1, 2])
        old = cut_fractions(n, u, v, hits, parent, area, 0.22, 0.0)
        np.testing.assert_allclose(old, [0.22, 0.5, 0.22])
        size = 2.25
        q = cut_fractions(n, u, v, hits, parent, area, 0.22, size)
        np.testing.assert_allclose(q, [0.5, 0.5, np.sqrt(size / 24.0)])
        for flip1 in [False, True]:
            for flip2 in [False, True]:
                a, b = q[hits].reshape(2, 2)
                if flip1:
                    a = 1 - a
                if flip2:
                    b = 1 - b
                for case in [(a * b, 1.0 - a, a * (1.0 - b)), (a * b, 1.0 - b, b * (1.0 - a))]:
                    actual = area[parent] * np.array(case)
                    np.testing.assert_allclose(actual.sum(0), area[parent])
                    self.assertTrue(np.all(actual >= np.minimum(size, area[parent] * 0.25) - 1.0e-9))
        with self.assertRaises(ValueError):
            cut_fractions(n, u, v, hits, parent, area, 0.55, size)


class Distortion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        path = Path(directory.name) / "test.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                Path(__file__).with_name("layout.cpp"),
                "-o",
                path,
            ],
            check=True,
        )
        cls.lib = c.CDLL(str(path))
        p = c.c_void_p
        cls.lib.layer.argtypes = [c.c_int] + [p] * 6 + [c.c_double, c.c_double, p, c.c_double]
        cls.lib.layer.restype = c.c_double
        cls.lib.outlineBarrier.argtypes = [c.c_int, p, p, p]
        cls.lib.outlineBarrier.restype = c.c_double
        cls.uv = np.array([[0.7, -0.5], [2.1, -0.75], [1.3, -1.33], [0.22, -1.45]], float)
        cls.tri = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
        cls.area, cls.basis = material(cls.uv, cls.tri)
        cls.basis = np.ascontiguousarray(cls.basis)

    def layer(self, x, side, penalty, floor, tensile):
        result = np.zeros_like(x)
        det = np.zeros(2)
        s = np.full(2, side, dtype=float)
        args = (self.tri, self.basis, self.area, s, x, result)
        self.assertTrue(all(v.flags.c_contiguous for v in args))
        e = self.lib.layer(
            2, *[v.ctypes.data for v in args], penalty, floor, det.ctypes.data, tensile
        )
        measured = np.linalg.det(x[self.tri[:, 1:]] - x[self.tri[:, :1]]) * side / (2 * self.area)
        np.testing.assert_allclose(det, measured, atol=1e-10)
        return e, result

    def outline(self, x):
        ids = np.arange(len(x), dtype=np.int32)
        g = np.zeros_like(x)
        return self.lib.outlineBarrier(len(x), ids.ctypes.data, x.ctypes.data, g.ctypes.data), g

    def check_gradient(self, fn, x):
        x = np.ascontiguousarray(x, dtype=np.float64)
        e, g = fn(x)
        self.assertTrue(np.isfinite(e))
        self.assertGreater(e, 1e-6)
        h = 1e-6
        diff = np.empty_like(x)
        for idx in np.ndindex(x.shape):
            step = np.zeros_like(x)
            step[idx] = h
            diff[idx] = (fn(x + step)[0] - fn(x - step)[0]) / (2 * h)
        np.testing.assert_allclose(g, diff, rtol=3e-6, atol=2e-7)
        np.testing.assert_allclose(g.sum(0), [0, 0], atol=1e-10)

    def test_front_back(self):
        for side in (1, -1):
            rigid = self.uv * [1, -side]
            e, g = self.layer(rigid, side, 7, 0.32, 120)
            self.assertAlmostEqual(e, 0)
            np.testing.assert_allclose(g, 0, atol=1e-10)
            # Include a compressed direction, shear and a high singular value.
            x = rigid @ [[1.82, 0.1], [-0.18, 0.09]]
            x[3] += [-0.01, 0.037]
            for settings in ((-0.4, 0.15, 0), (17, 0.4, 0), (17, 0.4, 135)):
                with self.subTest(side=side, settings=settings):
                    self.check_gradient(lambda p: self.layer(p, side, *settings), x)
            self.check_gradient(lambda p: self.layer(p, -side, -0.46, 0.14, 0), x)
            self.assertTrue(np.isinf(self.layer(x, -side, 2, 0.32, 15)[0]))

    def test_outline_barrier(self):
        # The lower horizontal edge and the notch do not share a point.
        polygon = np.array([[0, 0], [4.0, 0], [3, 1.7], [2.1, 0.08], [0.4, 2.0]])
        self.check_gradient(self.outline, polygon)
        self.assertEqual(simple_boundary(polygon), 0)
        for z in (0.0, -0.12):
            polygon[3, 1] = z
            self.assertTrue(np.isinf(self.outline(polygon)[0]))
            self.assertGreater(simple_boundary(polygon), 0)

    def test_boundary_touch(self):
        a = np.array([[0, 0], [5.0, 0], [5, 3], [3, 3], [3, 0], [1, 0], [1, 3], [0, 3]])
        self.assertGreater(simple_boundary(a), 0)
        a[3] = a[4]
        with self.assertRaisesRegex(ValueError, "zero length"):
            simple_boundary(a)

    def test_projection_keeps_two_labels_at_a_common_fold(self):
        square = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]])
        t = np.array([[0, 1, 2], [0, 2, 3], [1, 0, 3], [1, 3, 2]])
        side = np.array([1.0, 1.0, -1.0, -1.0])
        area = np.ones(4)
        loop = np.arange(4)
        seed = square.copy()
        seed[2, 0] = -0.08
        self.assertGreater(simple_boundary(seed), 0)
        points, history = unfold(seed, t, side, area, square, loop, 0.035)
        self.assertGreater(history["projections"], 0)
        self.assertGreater((determinant(points[t]) * side).min(), 0)
        self.assertEqual(simple_boundary(points), 0)
        self.assertEqual(seed[2, 0], -0.08)
        chart = square[t].copy()
        chart[2:] += np.array([10.0, 20.0])
        doc = dict(T=t, b=loop, R=chart, parents=np.arange(len(t)))
        segments = fold_segments(doc, np.array(["front", "front", "rear", "rear"]))
        self.assertEqual(len(segments["rear"]), 4)
        self.assertEqual(len(segments["front"]), 4)
        self.assertAlmostEqual(nearest([11.0, 20.3], segments["rear"])[0], 0.3)
        self.assertAlmostEqual(nearest([1.0, 0.7], segments["front"])[0], 0.3)

    def test_projection_rejects_a_budget_with_no_valid_map(self):
        x = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]])
        t = np.array([[0, 1, 2], [0, 2, 3], [1, 0, 3], [1, 3, 2]])
        r = unfold(x, t, np.ones(4), np.ones(4), x, np.arange(4), 0.035, steps=0)
        self.assertIsNone(r)

    def test_crossing_release_preserves_both_sides_and_external_nodes(self):
        # A pinched turn on a two-sided disk. The centres of both faces
        # may move independently. A distant unrelated node stays fixed.
        outer = np.array([[0, 0], [3, 0], [4, 1], [3, 2], [0, 2]], float)
        loop = np.arange(len(outer))
        guide = np.vstack((outer, [[1, 1], [1, 1], [20, 50]]))
        ear = np.roll(loop, -1)
        t = np.vstack((np.c_[loop, ear, loop * 0 + 5], np.c_[ear, loop, loop * 0 + 6]))
        seed = guide.copy()
        seed[[1, 3]] = seed[[3, 1]]
        before = seed.copy()
        sign = 1 / determinant(guide[t])
        self.assertGreater(simple_boundary(seed[loop]), 0)
        x, audit = release_crossings(seed, t, sign, guide, loop, 0.035)
        self.assertGreater(audit["neighbourhoodSolves"], 0)
        self.assertGreater((determinant(x[t]) * sign).min(), 0)
        self.assertEqual(simple_boundary(x[loop]), 0)
        np.testing.assert_array_equal(x[-1], guide[-1])
        np.testing.assert_array_equal(seed, before)

    def test_smoothing_ignores_rigid_and_affine(self):
        # A disk and its reverse share all edges. Only the diagonal has
        # two same-facing neighbours. Material coordinates use y down.
        t = np.vstack([self.tri, self.tri[:, ::-1]])
        u = self.uv[t].copy()
        u[2:, :, 1] *= -1
        _, g = material(u.reshape(-1, 2), np.arange(t.size).reshape(-1, 3))
        B = smooth_operator(t, self.uv, g, np.array([1, 1, -1, -1]), u)
        v = self.uv @ [[2, 0.1], [0.4, 0.88]] + [34, 14]
        np.testing.assert_allclose(B @ v, 0, atol=1e-10)
        v[0, 0] += 0.3
        self.assertGreater(float(np.sum(v * (B @ v))), 0.001)


class Reverse(unittest.TestCase):
    def test_shared_seam_and_no_snapping(self):
        # Sheet coordinates differ across a seam even at the same 3D point.
        xy = np.array([[0.0, 0], [0, 80], [80, 80], [80, 0]])
        tri = np.array([[0, 1, 2], [2, 3, 0]])
        raw = xy[tri].copy()
        raw[1] += 200
        trial = {
            "paper": {
                "index": list(range(6)),
                "panels": ["one", "two"],
                "panelPerFace": [0, 1],
                "referencePx": raw.ravel(),
                "xy": raw.ravel() * 2,
            },
            "closed": {"index": tri.ravel(), "xyz": np.c_[xy, np.ones(4)].ravel()},
        }
        d = {
            "T": tri,
            "s": np.ones(2),
            "parents": [0, 1],
            "M": np.array([np.eye(3)] * 2),
            "b": np.arange(4),
        }
        obs = {
            "landmarks": [
                {
                    "name": str(i),
                    "photo": p,
                    "paper": ["one", *p],
                    "visible": i < 2,
                    "primary": True,
                    "expected": p,
                }
                for i, p in enumerate([[12, 42], [30, 30], [80.1, 24]])
            ]
        }
        results = invert(trial, d, xy, obs)
        self.assertEqual(results["outside"], 1)
        self.assertEqual(results["stableAt5px"], 1)
        a, b, c = results["landmarks"]
        self.assertEqual(a["observedPanels"], ["one"])
        self.assertEqual(b["observedPanels"], ["one", "two"])
        self.assertEqual(c["observedPanels"], [])
        np.testing.assert_allclose(b["addresses"][0]["xyzMm"], b["addresses"][1]["xyzMm"])
        self.assertFalse(b["matchesPanel"])


if __name__ == "__main__":
    unittest.main()

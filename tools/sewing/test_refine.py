"""Synthetic tests for the local remesh and inverse material derivatives."""

from itertools import product
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.sparse import eye

from ambiguity import minimax
from graded_study import subdivide as subdivide_grade, unchanged
from block import decode
from refine import fan_angles, split, subdivide, validate
from relief import Inverse, jacobian, transfer, wedge_opening
from ring_load import moving_arcs, tension
from verify import section_segments


class Refine(unittest.TestCase):
    def test_ring_crosses_seam_and_face_order(self):
        # Horizontal cut through a tetrahedron. Unrelated UV offsets
        # on its four faces test that the 3D links, not paper proximity,
        # determine ring order.
        xyz = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        t = np.array([[2, 1, 3], [0, 3, 2], [0, 1, 3], [2, 0, 1]])
        uv = xyz[t].reshape(-1, 3)[:, [0, 2]] + np.arange(len(t)).repeat(3)[:, None] * 5.0
        face, s, p = section_segments(xyz, t, uv, np.arange(12).reshape(4, 3), 0.5)
        self.assertEqual(set(face), {0, 1, 3})
        np.testing.assert_allclose(s[:, 1], np.roll(s[:, 0], -1, axis=0))
        np.testing.assert_allclose((p[:, 1] - p[:, 0]), (s[:, 1] - s[:, 0])[:, [0, 2]])
        self.assertAlmostEqual(
            np.linalg.norm(s[:, 1] - s[:, 0], axis=1).sum(), 1.0 + 0.5 * np.sqrt(2)
        )

    def test_exact_sliding_window(self):
        # Shortest relaxed arc crosses the starting station.
        x = np.array([4.0, 60.0, 6.0])
        p = np.array([2.0, 60.0, 3.0])
        for k in range(3):
            a = moving_arcs(np.roll(x, k), np.roll(p, k), np.roll(np.array([4.0, 1.0, 4.0]), k), 10)
            self.assertAlmostEqual(a["minExtension"], 0.0)
            self.assertAlmostEqual(a["maxExtension"], 1.0)
            self.assertAlmostEqual(a["minTensionNPerM"], 1.0)
            self.assertAlmostEqual(a["maxTensionNPerM"], 4.0)
        with self.assertRaises(ValueError):
            moving_arcs(x, p, x, 80)

    def test_line_tension_is_spatial_and_excludes_compression(self):
        g = np.array([[[1.0, 0.0, 0.0], [0.0, 0.9, 0.0]], [[1.1, 0.0, 0.0], [0.0, 1.0, 0.0]]])
        law = [395.0, 290.0]
        d = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        y = tension(g, d, law)
        self.assertAlmostEqual(y[0], 0.0)
        bias = 0.08 * 290.0
        self.assertAlmostEqual(y[1], 39.5 + 1.1 * bias * (1 - 1 / np.sqrt(1.105)))
        np.testing.assert_allclose(tension(g[:, :, [1, 2, 0]], -d[:, [1, 2, 0]], law), y)

    def test_lengths_have_checkable_lower_bound(self):
        # The best compromise between two intervals with errors x and
        # 6-x is 3. A restricted knot can at most move by 1, giving 5.
        A = np.array([[1.0], [-1.0]])
        b = np.array([0.0, -6.0])
        for width, best in [(4.0, 3.0), (1.0, 5.0), (0.0, 6.0)]:
            x, upper, lower, w = minimax(A, b, np.array([width]))
            self.assertAlmostEqual(upper, best)
            self.assertAlmostEqual(lower, best)
            self.assertAlmostEqual(w.sum(), 1.0)
            self.assertLessEqual(abs(x[0]), width)

    def test_all_tetrahedron_seams_split_on_both_sides(self):
        class Flat:
            x = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
            t = np.array([[0, 1, 2]])

            def nearest(self, x):
                return (np.zeros(len(x)), np.zeros_like(x), np.tile([1.0, 0.0, 0.0], (len(x), 1)))

        body = Flat()
        p = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
        q = np.vstack([p + [2 * i, 0] for i in range(4)]).ravel()
        shell = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        t = np.arange(12).reshape(4, 3)
        w = np.array([0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3])
        directed = {(w[a], w[b]): (a, b) for a, b in zip(t.ravel(), np.roll(t, -1, 1).ravel())}
        seams = []
        for (a, b), pair in directed.items():
            if a < b:
                chain = np.array([pair, directed[b, a][::-1]]).T.ravel()
                seams.append((str(a) + str(b), chain))
        h = dict(
            paperNodes=12,
            sewnNodes=4,
            faces=4,
            panels=list("abcd"),
            id="tetra",
            mmPerPixel=1,
            topology=1,
        )
        # An edge far from the sheet origin whose midpoint would lose
        # half a float32 unit. The endpoints themselves are exactly stored.
        paper = q + 2048
        paper[2] += 2**-12
        block = dict(
            header=h,
            index=t.ravel(),
            paperToSewn=w,
            seams=seams,
            referencePx=q,
            balanced=paper,
            local=q,
            panelPerFace=np.arange(4),
            triangleAndWeights=np.zeros(12),
            offsetXYZ=shell.ravel(),
        )
        buf, parents, ends, edges = subdivide(block, body, shell, [0], 2)
        self.assertEqual((len(ends), len(edges)), (12, 6))
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder) / "refined.zfsew"
            f.write_bytes(buf)
            child = decode(f)
            np.savez(Path(folder) / "correspondence.npz", parent=parents, paperEdges=ends)
            _, projection, _ = transfer(block, [Path(folder)])
            np.testing.assert_array_equal(
                projection @ paper.reshape(-1, 2), child["balanced"].reshape(-1, 2)
            )
        check = validate(block, child, body, parents, ends, edges)
        self.assertEqual(check["faces"], 16)
        changed = paper.reshape(-1, 2) * [0.97, 1.06]
        placed = shell + [118, 1583, -71]
        parted = placed[w].copy()
        parted[:, 1] += np.arange(len(w)) * 0.125
        mapping = {"parent": parents, "paperEdges": ends, "sewnEdges": edges}
        flat, rest, opening = subdivide_grade(block, child, mapping, body, changed, placed, parted)
        np.testing.assert_array_equal(flat[12:], changed[ends].mean(1))
        np.testing.assert_array_equal(rest[4:], placed[edges].mean(1))
        np.testing.assert_array_equal(opening[12:], parted[ends].mean(1))
        self.assertEqual(unchanged(opening, opening.copy(), 12), 0)
        shifted = opening.copy()
        shifted[-1, 1] += 0.02
        with self.assertRaisesRegex(ValueError, "child vertex"):
            unchanged(opening, shifted, 12)
        shifted[1, 0] += 1e-6
        with self.assertRaisesRegex(ValueError, "original vertex"):
            unchanged(opening, shifted, 12)
        expected = paper.reshape(-1, 2)[ends].mean(1)
        self.assertFalse(np.array_equal(expected, expected.astype(np.float32)))
        np.testing.assert_array_equal(child["balanced"][24:].reshape(-1, 2), expected)
        rounded = dict(child, balanced=child["balanced"].astype(np.float32))
        with self.assertRaisesRegex(ValueError, "non-linear paper"):
            validate(block, rounded, body, parents, ends, edges)
        with self.assertRaisesRegex(ValueError, "ownership"):
            validate(block, child, body, np.roll(parents, 1), ends, edges)
        with self.assertRaisesRegex(ValueError, "midpoint weld"):
            validate(block, child, body, parents, ends, np.roll(edges, 1, axis=0))
        key, path = child["seams"][0]
        new = path.copy()
        new[2:4] = path[2:4][::-1]
        child["seams"][0] = (key, new)
        with self.assertRaisesRegex(ValueError, "seam midpoint"):
            validate(block, child, body, parents, ends, edges)

    def test_transition(self):
        # Enumerate all red/green patterns, including long, obtuse cells.
        for q in (
            np.array([[0.0, 0.0], [0.0, 3.0], [1.0, 0.0]]),
            np.array([[2.0, 0.1], [4.0, 1.0], [0.0, -2.0]]),
        ):
            p = np.vstack([q, (q + np.roll(q, -1, 0)) * 0.5])
            for mask in product((False, True), repeat=3):
                m = [3 + i if bit else None for i, bit in enumerate(mask)]
                children = np.array(split([0, 1, 2], m, p))
                self.assertEqual(len(children), 1 + sum(mask))
                _, a = jacobian(p, children)
                self.assertAlmostEqual(a.sum(), -np.linalg.det(q[1:] - q[0]) / 2)
                directed = set(zip(children.ravel(), np.roll(children, -1, 1).ravel()))
                self.assertEqual(len(directed), children.size)
                rim = {(i, j) for i, j in directed if (j, i) not in directed}
                expected = set()
                for i in range(3):
                    j = (i + 1) % 3
                    if mask[i]:
                        expected.update([(i, 3 + i), (3 + i, j)])
                    else:
                        expected.add((i, j))
                self.assertEqual(rim, expected)

    def test_paired_fans(self):
        # Two 300 degree reentrant corners and a third unpaired one.
        phi = np.deg2rad(-np.arange(0, 301, 60))
        patch = np.vstack([[0.0, 0.0], np.c_[np.cos(phi), np.sin(phi)]])
        f = np.array([(0, i, i + 1) for i in range(1, len(patch) - 1)])
        p = np.vstack([patch + [3 * i, 0] for i in range(3)])
        t = np.vstack([f + len(patch) * i for i in range(3)])
        w = np.arange(len(p))
        w[len(patch)] = w[0]
        form = dict(
            balanced=p,
            referencePx=p,
            index=t,
            paperToSewn=w,
            panelPerFace=np.repeat(np.arange(3), len(f)),
        )
        angle, total = fan_angles(form)
        self.assertAlmostEqual(np.rad2deg(total[0]), 600)
        q, selected = wedge_opening(form, np.deg2rad(270), 3)
        self.assertEqual(selected, [0, len(patch)])
        self.assertTrue(np.array_equal(p[2 * len(patch) :], q[2 * len(patch) :]))
        self.assertTrue(np.array_equal(p[selected], q[selected]))
        a, _ = fan_angles({**form, "referencePx": q})
        self.assertLess(a[0], angle[0])
        self.assertGreater(a[0], np.deg2rad(270))
        jacobian(q, t)
        with self.assertRaises(ValueError):
            jacobian(q, t[:, ::-1])

    def test_stretch_derivative(self):
        rest = np.array([[1.0, 0.1], [-0.6, 1.15], [2.7, 0.5]])
        t = np.array([[0, 1, 2]], int)
        deform = np.array([[1.57, -0.2, 0.4], [0.1, 0.9, -0.34]])
        surface = (rest[1:] - rest[0]) @ deform
        perturb = np.array([[0.4, 0.6], [-0.2, 0.7], [0.1, -0.35]])
        solver = Inverse.__new__(Inverse)
        solver.P2 = eye(6, format="csr")
        mat, r = next(solver.stretch(rest, t, [surface[None]], 1.3))

        def length(s):
            x = rest + perturb * s
            return np.linalg.svd(np.linalg.solve(x[1:] - x[0], surface), compute_uv=False)[0]

        self.assertAlmostEqual(r[0], length(0) / 1.3 - 1)
        self.assertAlmostEqual(
            (mat @ perturb.ravel())[0],
            (np.log(length(-1e-6)) - np.log(length(1e-6))) / 2e-6,
            places=7,
        )

    def test_feed_derivative(self):
        solver = Inverse.__new__(Inverse)
        solver.arcs = np.array([[[0, 1], [2, 3]], [[2, 3], [0, 1]]])
        p = np.array([[0.0, 0.0], [3.0, 1.0], [0.0, 1.0], [0.9, 2.5]])
        v = np.array([[0.1, -0.2], [0.7, 0.5], [0.0, 0.4], [-0.8, 0.7]])
        mat, r = next(solver.feed(p, 1.1))

        def over(s):
            a, b, c, d = p + s * v
            return np.log(np.linalg.norm(b - a) / np.linalg.norm(c - d) / 1.1)

        np.testing.assert_allclose(r, over(0))
        np.testing.assert_allclose(mat @ v.ravel(), (over(-1e-6) - over(1e-6)) / 2e-6)


if __name__ == "__main__":
    unittest.main()

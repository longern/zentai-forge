"""Material-side checks on geometry with known layer assignment."""

import unittest
import numpy as np

from visibility import inside_rectangle, by_material


class Panels(unittest.TestCase):
    def test_clipped_window(self):
        vertices = np.array([[0.0, 0.0], [3.0, 0.0], [3.0, 3.0], [0.0, 3.0]])
        tri = vertices[np.array([[0, 1, 2], [0, 2, 3]])]
        r = np.array([0.5, 0.5])
        centre = np.array([1.0, 1.0])
        self.assertAlmostEqual(inside_rectangle(tri[:1], centre, r), 0.5)
        self.assertAlmostEqual(inside_rectangle(tri[1:], centre, r), 0.5)
        self.assertAlmostEqual(inside_rectangle(tri, centre, r), 1.0)
        self.assertAlmostEqual(inside_rectangle(tri, centre - 1, r), 0.25)
        self.assertEqual(inside_rectangle(tri, centre + 4, r), 0.0)

    def test_duplicated_dart_in_one_piece(self):
        # The shared first edge in 3D belongs to two different paper
        # locations. The last edge *is* shared in the same paper chart.
        p = {"index": [0, 1, 2, 3, 4, 5, 5, 4, 6]}
        sheet = np.array(
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [3.0, 0.0], [4.0, 0.0], [3.0, 1.0], [4.0, 1.0]]
        )
        xyz = np.array([[0, 1, 2], [1, 0, 3], [3, 0, 4]])
        r = sheet[np.array(p["index"]).reshape(-1, 3)]
        d = {
            "T": xyz,
            "R": r,
            "U": 2 * r,
            "parents": np.arange(3),
            "M": np.repeat(np.eye(3)[None], 3, axis=0),
        }
        ids = by_material(p, d)
        self.assertEqual(len(np.unique(ids)), 7)
        self.assertNotEqual(ids[0, 0], ids[1, 1])
        self.assertNotEqual(ids[0, 1], ids[1, 0])
        self.assertEqual(ids[1, 1], ids[2, 1])
        self.assertEqual(ids[1, 2], ids[2, 0])
        d["R"][2, 1, 0] = 45.0
        with self.assertRaises(ValueError):
            by_material(p, d)

    def test_split_material_edge(self):
        start = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        p = {"index": [0, 1, 2, 3, 2, 1]}
        m = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.5, 0.5]])
        k = np.array([[1.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.0, 0.0, 1.0]])
        t = np.array([[0, 1, 4], [0, 4, 2], [3, 2, 4], [3, 4, 1]])
        raw = np.vstack([start, np.array([0.5, 0.5])])[t]
        d = {
            "T": t,
            "R": raw,
            "U": raw,
            "parents": np.array([0, 0, 1, 1]),
            "M": np.stack([m, k, m, k]),
        }
        ids = by_material(p, d)
        self.assertEqual(len(np.unique(ids)), 5)
        self.assertEqual(len(np.unique(ids[t == 4])), 1)

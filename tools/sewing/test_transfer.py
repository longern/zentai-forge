"""Replay one ink placement through two independent trial meshes."""

import unittest

import numpy as np

from transfer.check import SITES, ride


class MaterialReplay(unittest.TestCase):
    def setUp(self):
        self.net = np.array([[[0, 0], [2, 0], [0, 2]]], float)
        self.face = np.array([0])
        self.nodes = np.array([[0, 0], [2, 0], [0, 2], [1, 0], [1, 1], [0, 1]], float)
        self.child = [0, 3, 5, 3, 1, 4, 5, 4, 2, 3, 4, 5]

    def solve(self, index):
        xyz = np.column_stack((self.nodes, np.full(len(self.nodes), 7.0)))
        return dict(
            paper=dict(
                index=index,
                xy=self.nodes.ravel(),
                paperToSewn=list(range(len(self.nodes))),
                panelPerFace=[0] * (len(index) // 3),
            ),
            closed=dict(index=index, xyz=xyz.ravel()),
        )

    def test_same_ink_responds_to_finer_vertices(self):
        base = ride(self.net, self.face, self.solve([0, 1, 2]))
        np.testing.assert_allclose(base[:, :2], np.asarray(SITES) @ self.net[0])
        case = self.solve(self.child)
        np.testing.assert_allclose(ride(self.net, self.face, case), base)
        # Raise the material midpoint AB. Only three of the four samples move.
        case["closed"]["xyz"][3 * 3 + 2] += 3
        actual = ride(self.net, self.face, case)
        np.testing.assert_allclose(actual[:, 2] - base[:, 2], [1.0, 0.6, 0.6, 0.0], atol=1e-12)

    def test_midpoint_rounding_is_a_different_paper(self):
        case = self.solve(self.child)
        case["paper"]["xy"][6] += 2**-13
        with self.assertRaisesRegex(ValueError, "changed paper"):
            ride(self.net, self.face, case)

    def test_new_paper_or_other_weld_is_not_the_same_print(self):
        for change in ("panelPerFace", "paperToSewn", "xy"):
            case = self.solve(self.child)
            case["paper"][change][0] = 1
            with self.assertRaises(ValueError):
                ride(self.net, self.face, case)
        with self.assertRaises(ValueError):
            ride(self.net, self.face, self.solve(self.child[:6]))

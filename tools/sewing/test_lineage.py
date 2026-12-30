"""Synthetic graph changes that do not depend on the reference suit."""

from unittest import TestCase
import numpy as np
from lineage import inspect


class IndependentSplit(TestCase):
    def setUp(self):
        self.original = dict(
            faces=np.array([[0, 1, 2], [3, 4, 5]]),
            paper=np.array([[0.0, 0.0], [0.0, 2.0], [2.0, 0.0], [4.0, 2.0], [6.0, 2.0], [4.0, 0.0]]),
            weld=np.array([0, 1, 2, 3, 2, 1]),
            tri=np.array([[0, 1, 2], [3, 2, 1]]),
            panel=np.array([0, 1]),
            pairs=np.array([[1, 5], [2, 4]]),
            titles=["seam"],
            ids=np.zeros(2, int),
        )
        self.block = dict(
            referencePx=np.vstack([self.original["paper"], [1.0, 1.0], [5.0, 1.0]]).ravel(),
            paperToSewn=np.array([0, 1, 2, 3, 2, 1, 4, 4]),
            index=np.array([1, 6, 0, 6, 2, 0, 4, 7, 3, 7, 5, 3]),
            header=dict(sewnNodes=5),
            panelPerFace=[0, 0, 1, 1],
            seams=[("seam", np.array([1, 5, 6, 7, 2, 4]))],
        )

    def test_two_lips_have_one_midpoint_after_welding(self):
        summary = inspect(self.original, self.block)
        self.assertEqual(summary["addedSurfaceVertices"], 1)
        self.assertEqual(summary["insertedPairs"], 1)
        self.assertEqual(summary["facePartitions"], 2)

    def test_wrong_midpoint_on_seam(self):
        self.block["referencePx"][-1] += 0.01
        with self.assertRaisesRegex(ValueError, "original edge"):
            inspect(self.original, self.block)

    def test_swapping_lip_order_fails(self):
        self.block["seams"][0][1][2:4] = [7, 6]
        with self.assertRaisesRegex(ValueError, "needle"):
            inspect(self.original, self.block)

    def test_reassignment_fails(self):
        self.block["panelPerFace"][2] = 0
        with self.assertRaisesRegex(ValueError, "panel assignment"):
            inspect(self.original, self.block)

    def test_reversing_child_fails(self):
        self.block["index"][:2] = [6, 1]
        with self.assertRaisesRegex(ValueError, "rim|oriented"):
            inspect(self.original, self.block)

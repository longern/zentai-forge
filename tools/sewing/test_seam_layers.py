"""A one-edge fold with two distinct paper addresses."""

import unittest
import numpy as np
from seam_layers import classify


def edge():
    stations = [0, 4, 1, 3]
    return dict(
        paper=dict(
            paperToSewn=[0, 1, 2, 1, 0, 3],
            index=list(range(6)),
            panels=["top", "bottom"],
            panelPerFace=[0, 1],
            seams=[dict(name="edge", key="edge", pairedPaperIds=stations)],
        ),
        closed=dict(
            index=[0, 1, 2, 1, 0, 3],
            xyz=[0.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, -1.0],
        ),
    )


def folded(t):
    a, b, c = np.eye(3)
    u = a * (1.0 - t) + b * t
    v = b * (1.0 - t) + a * t
    return dict(
        x=np.array([[0.0, 0.0], [5.0, 0.0], [2.0, 1.0], [2.0, -1.0], [t * 5, 0.0]]),
        parents=np.array([0, 0, 1, 1]),
        T=np.array([[0, 4, 2], [4, 1, 2], [4, 0, 3], [1, 4, 3]]),
        M=np.array([[a, u, c], [u, b, c], [v, b, c], [a, v, c]]),
        s=np.array([1, -1, 1, -1]),
    )


class SeamLayerTest(unittest.TestCase):
    def test_interval_intersection(self):
        result = classify(edge(), {0: folded(0.3), -15: folded(0.25), 15: folded(0.45)})
        self.assertEqual(result["intervals"], 1)
        self.assertEqual(result["totalMm"], 5.0)
        self.assertEqual(result["frontMm"], 1.5)
        self.assertEqual(result["foldSplits"], {0: 1, -15: 1, 15: 1})
        np.testing.assert_allclose(result["groupsMm"], [1.25, 2.75, 1.0])
        r = result["seams"][0]
        self.assertEqual(r["lips"], ["top", "bottom"])
        self.assertEqual([part["group"] for part in r["parts"]], [0, 2, 2, 1])
        self.assertEqual([part["sides"][0] for part in r["parts"]], [1, 1, -1, -1])

    def test_mismatched_fold(self):
        d = folded(0.3)
        d["M"][2:] = folded(0.4)["M"][2:]
        with self.assertRaises(ValueError):
            classify(edge(), {0: d})

    def test_different_sides(self):
        d = folded(0.3)
        d["s"][3] = 1
        with self.assertRaises(ValueError):
            classify(edge(), {0: d})

    def test_unclosed_export(self):
        p = edge()
        p["paper"]["seams"][0]["pairedPaperIds"][-1] = 4
        with self.assertRaises(ValueError):
            classify(p, {0: folded(0.5)})

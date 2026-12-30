import unittest
import numpy as np

from print_extent import (
    polygon,
    signed_distances,
    translation_search,
    verify_search,
    translation_bound,
    certify,
)


def rim(x):
    return np.stack([x, np.roll(x, -1, axis=0)], axis=1)


class Illustration(unittest.TestCase):
    def test_curve_and_orientation(self):
        q = polygon("M 0 0 L 5 0 C 5 4 5 5 0 5 L 0 0 Z")
        self.assertTrue(len(q) > 5)
        p = np.array([[0.7, 1.0], [-1.0, 2.0], [6.0, 0.0]])
        np.testing.assert_allclose(signed_distances(p, q), [0.7, -1.0, -1.0])
        np.testing.assert_allclose(signed_distances(p, q[::-1]), [0.7, -1.0, -1.0])
        with self.assertRaises(ValueError):
            polygon("M 0 0 L 1 1 M 0 0 L 2 3 Z")

    def test_proves_translation_impossible_in_a_concavity(self):
        p = polygon("M 0 0 L 10 0 L 10 10 L 7 10 L 7 3 L 3 3 L 3 10 L 0 10 Z")
        x = polygon("M 2 2 L 8 2 L 8 8 L 2 8 Z")
        a = translation_bound(x, p, 0.01)
        self.assertGreater(a["upperMm"], 1.9)
        c = translation_search(rim(x), p, 0.01, a["dual"]["candidate"][:2])
        self.assertEqual(c["result"], "excluded")
        self.assertGreater(verify_search(rim(x), p, 0.01, c)["excludedBoxes"], 0)
        with self.assertRaises(ValueError):
            verify_search(rim(x), p, 0.01, dict(c, tree=c["tree"][:-1]))
        with self.assertRaises(ValueError):
            verify_search(rim(x), p, 0.01, dict(c, tree=[0]))
        proof = a["dual"]
        with self.assertRaises(ValueError):
            certify(x, p, 0.01, dict(proof, weights=[-1.0, 1.0]))

    def test_repositioning_can_enclose_the_full_perimeter(self):
        p = polygon("M 0 0 L 10 0 L 10 10 L 0 10 Z")
        x = polygon("M 7 7 L 15 7 L 15 15 L 7 15 Z")
        c = translation_search(rim(x), p, 0.01, [-6.0, -6.0])
        r = verify_search(rim(x), p, 0.01, c)
        self.assertGreater(r["minimumGuaranteedMm"], 0.82)
        with self.assertRaises(ValueError):
            verify_search(rim(x), p, 0.01, dict(c, translationMm=[0.0, 0.0]))
        self.assertTrue(translation_bound(2 * x, p, 0.01)["requiresNewOutline"])

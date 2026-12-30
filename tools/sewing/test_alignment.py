from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import numpy as np

from alignment import compare, error, fractions, position


class SeamDistances(TestCase):
    def test_through_origin_and_stationary(self):
        a = [[0, -4, 0], [0, 3, 0], [0, 0, 4], [3, -2, 0], [2, 0, 0]]
        b = [[0, 4, 0], [0, 3, 0], [0, 0, 4], [3, 2, 0], [4, 0, 0]]
        np.testing.assert_allclose(fractions(a, b, 3), [0.75, 1, 0, 0, 0.5])

    def test_weighted_by_reference_length(self):
        x = np.array([[[0, 0, 0], [1, 0, 0]], [[1, 0, 0], [4, 0, 0]]])
        y = x.copy()
        y[:, :, 1] = x[:, :, 0] * 2
        r = error(x, y, True)
        self.assertAlmostEqual(r["rmsMm"], 8 / np.sqrt(3))
        self.assertAlmostEqual(r["maxMm"], 8)
        self.assertAlmostEqual(r["medianMm"], 4)
        self.assertAlmostEqual(r["p95Mm"], 7.6)
        self.assertAlmostEqual(r["outside3mm"], 5 / 8)
        self.assertAlmostEqual(error(x, x, True)["p95Mm"], 0)
        with self.assertRaisesRegex(ValueError, "invalid seam span"):
            error(x, np.zeros_like(x), True)

    @staticmethod
    def sample():
        corner = [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 6.0, 0.0]]
        return {
            "paper": {
                "xy": [0, 0, 2, 0, 2, 6, 0, 2, 2, 2, 2, 8],
                "paperToSewn": [0, 1, 2, 0, 1, 2],
                "seams": [{"key": "S", "name": "turn", "pairedPaperIds": [[0, 3], [1, 4], [2, 5]]}],
            },
            "closed": {"xyz": corner},
        }

    def test_bent_seam_with_new_peak(self):
        q = self.sample()
        before = position(q)
        q["paper"]["xy"].extend([2, 3, 2, 5])
        q["paper"]["seams"][0]["pairedPaperIds"].insert(2, [6, 7])
        q["paper"]["paperToSewn"].extend([3, 3])
        q["closed"]["xyz"].append([2.0, 3.0, 6.0])
        with TemporaryDirectory() as folder:
            path = Path(folder)
            np.savez(path / "correspondence.npz", sewnEdges=[[2, 1]], paperEdges=[[2, 1], [4, 5]])
            r = compare(before, position(q), [path])
            self.assertEqual(r["intervals"], 3)
            self.assertEqual(r["largest"]["pairedPaperIds"], [6, 7])
            self.assertAlmostEqual(r["largest"]["atMm"], 5)
            self.assertAlmostEqual(r["all"]["lengthMm"], 8)
            self.assertAlmostEqual(r["all"]["maxMm"], 6)
            self.assertAlmostEqual(r["all"]["rmsMm"], 3)
            self.assertAlmostEqual(r["all"]["outside3mm"], 3 / 8)
            # A swapped midpoint still maps to the same sewn node. It must fail.
            q["paper"]["seams"][0]["pairedPaperIds"][2] = [7, 6]
            with self.assertRaisesRegex(ValueError, "lip order"):
                compare(before, position(q), [path])

    def test_fail_different_address_or_piece(self):
        a = position(self.sample())
        b = deepcopy(a)
        b["curves"][0] = b["curves"][0][::-1]
        with self.assertRaisesRegex(ValueError, "reordered"):
            compare(a, b)
        b = deepcopy(a)
        b["sheet"][0, 0] = 0.1
        with self.assertRaisesRegex(ValueError, "different paper"):
            compare(a, b)
        q = self.sample()
        q["paper"]["seams"][0]["pairedPaperIds"][0][0] = -2
        with self.assertRaisesRegex(ValueError, "index"):
            position(q)

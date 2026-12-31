"""Check the endpoint hypotheses without treating any print as new sewing geometry."""

from pathlib import Path
import unittest

import numpy as np

from block import decode
from fork_audit import audit, fans, pairings, profile
from pattern import corner_bound

HERE = Path(__file__).resolve().parent
BLOCKS = [
    HERE.parents[1] / "public/cuts/ZF-Atlas-6.zfsew",
    HERE / "fixtures/ZF-Atlas-6-straight.zfsew",
]


class TestFork(unittest.TestCase):
    def test_fixed_corner_uses_both_mark_uncertainties(self):
        for pair in ((15, 25), (25, 15)):
            a = corner_bound(pair, 1, .2)
            self.assertAlmostEqual(a["minFeed"], 24 / 16 - 1)
            self.assertAlmostEqual(a["minAdditionalShortArcPx"], 4)
            shift = a["minMarkShiftForBudgetPx"]
            self.assertAlmostEqual(corner_bound(pair, shift)["minFeed"], .2)
            self.assertEqual(corner_bound(pair, 6)["minFeed"], 0)
        with self.assertRaises(ValueError):
            corner_bound([0, 3], 1)

    def test_lowest_station_can_precede_the_junction(self):
        # Three pairs of edges meet at the last seat node. Point 1
        # is the lowest in this registration and 3 mm behind the fork.
        paper = dict(
            xy=[0, 0, 1, 0, 1, 2, 5, 0, 5, 2, 2, 2, 3, 3, 6, 2, 6, 4],
            paperToSewn=[0, 1, 2, 1, 2, 3, 4, 3, 4],
            seams=[
                dict(key="seat", pairedPaperIds=[0, 0, 1, 3, 2, 4]),
                dict(key="inseam-L", pairedPaperIds=[2, 4, 5, 7]),
                dict(key="inseam-R", pairedPaperIds=[4, 2, 8, 6]),
            ],
        )
        trial = dict(
            report=dict(digitalPass=False),
            paper=paper,
            closed=dict(xyz=[0, 2, 0, 0, 1, 0, 0, 5, 3, 1, 1, 1, -1, 1, 1]),
        )
        r = profile(trial)
        self.assertEqual(r["offsetMm"], [0, 4, 3])
        self.assertEqual(r["alongSeatMm"], 5)
        self.assertEqual(r["peakAxialStepFromOne"], 2)
        self.assertEqual(r["peakStepAxialStrain"], [1.5, 1.5])
        paper["paperToSewn"][8] = 1
        with self.assertRaises(ValueError):
            profile(trial)

    def test_intrinsic_angles(self):
        squares = np.array([[0, 0], [1, 0], [0, 1], [1, 1], [-1, 0], [-1, 1], [-1, -1], [0, -1]])
        t = np.array([[0, 1, 3], [0, 3, 2], [0, 2, 4], [4, 2, 5], [0, 4, 7], [7, 4, 6]])
        angles = fans(t, squares)
        self.assertAlmostEqual(angles[0], 270)
        self.assertAlmostEqual(angles.sum(), len(t) * 180)
        np.testing.assert_allclose(angles, fans(t[:, ::-1], squares * 2.1 + 1.7))

    def test_both_heel_registrations(self):
        self.assertEqual(len(set(pairings(list(range(6))))), 15)
        for path in BLOCKS:
            block = decode(path)
            before = block["referencePx"].copy()
            for budget in (0.1, 0.15, 0.25):
                with self.subTest(block=path.name, budget=budget):
                    r = audit(block, budget)
                    self.assertEqual(
                        r["counts"], dict(tried=120, oriented=15, withinFeed=3, distinctAnchors=1)
                    )
                    self.assertEqual(len(r["solutions"]), 1)
                    groups = r["solutions"][0]["endGroups"]
                    self.assertEqual(groups, [[0, 1], [0, 1], [1, 2], [1, 2], [1, 3], [1, 3]])
                    self.assertFalse(r["originalStitchPositionsVerified"])
                    self.assertFalse(r["productionReady"])
            self.assertTrue(np.array_equal(before, block["referencePx"]))
            hypotheses = r["endpoints"]
            self.assertFalse(hypotheses["newEquilibriaSolved"])
            corners = hypotheses["wing"]
            self.assertLess(abs(corners[2]["angleDeg"] - 360), 15)
            self.assertTrue(all(u["angleDeg"] > 500 for u in corners if u["offsetStations"]))
            centre = hypotheses["hiddenFront"]
            self.assertEqual(centre[2]["deltaYPx"], 0)
            self.assertLess(centre[-1]["worstLegFeed"], centre[2]["worstLegFeed"])
            self.assertGreater(centre[0]["worstLegFeed"], centre[2]["worstLegFeed"])
            for side in ("L", "R"):
                w = [q for q in hypotheses["backWaist"] if q["side"] == side]
                self.assertEqual(len(w), 16)
                self.assertLess(abs(w[0]["dartDeg"] - 360), 5)
                alt = [q for q in w if q["mainOffset"] == -2 and q["yokeFeed"] < 0.15]
                self.assertTrue(alt)
                self.assertTrue(all(q["dartDeg"] > 440 for q in alt))

    def test_reject_missing_or_scrambled_stations(self):
        for kind in ("reverse", "weld", "broken"):
            block = decode(BLOCKS[0])
            q = dict(block["seams"])["seat"].reshape(-1, 2).copy()
            if kind == "weld":
                weld = block["paperToSewn"].copy()
                weld[q[2, 1]] = weld[q[4, 1]]
                block["paperToSewn"] = weld
            elif kind == "reverse":
                q[:, 0] = q[::-1, 0]
            else:
                q[[3, 4], 1] = q[[4, 3], 1]
            block["seams"] = [(k, q.ravel() if k == "seat" else v) for k, v in block["seams"]]
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                audit(block)
        with self.assertRaises(ValueError):
            audit(decode(BLOCKS[0]), 0.01)


if __name__ == "__main__":
    unittest.main()

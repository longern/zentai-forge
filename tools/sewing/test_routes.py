"""Local registration, cross-section and registration-lineage regressions."""

from types import SimpleNamespace
from unittest import TestCase

import numpy as np
from scipy.sparse import csr_matrix

from accept import root
from block import decode
from foot_path import bound, low_edges
from lineage import routed_draft
from relief import jacobian
from route_audit import cuts, follow, foot, misplaced_ends, seam_bends, seam_clearance, spans
from routing.conform import shell_energy
from routing.ease import affected_region, length_rows, redistribute
from routing.foot import proportional, station
from routing.heel import DartAngles
from routing.traction import ankle_weight


class Routes(TestCase):
    def test_cut_bend_and_sewn_bend_are_independent(self):
        # Two straight material intervals fold at right angles across the
        # shared seam. One flat lip develops a new right-angle turn.
        x = np.array([[0.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0], [1.0, 1.0, 0], [1.0, 0, 1.0]])
        tri = np.array([[0, 1, 3], [1, 2, 3], [1, 0, 4], [2, 1, 4]])
        path = dict(example=[0, 1, 2])
        q = np.c_[np.tile([0.0, 1.0, 2.0], 2), np.repeat([0.0, 1.0], 3)]
        sheet = dict(
            seams=[dict(key="example", pairedPaperIds=[0, 3, 1, 4, 2, 5])],
            referencePx=q.copy(),
            xy=q,
        )
        q[5] = [1.0, 2.0]
        a = seam_bends(sheet, x, tri, path)["example"]
        self.assertAlmostEqual(a["foldMaxDeg"], 90.0)
        self.assertEqual(a["gentleOver30"], 1)
        self.assertEqual(a["gentlePeak"], dict(lip=1, vertex=1, sourceDeg=0.0, turnDeg=90.0))
        # Ignore an intentional source corner in the new-corner report.
        sheet["referencePx"] = q
        b = seam_bends(sheet, x, tri, path)["example"]
        self.assertEqual(b["gentleOver30"], 0)
        self.assertEqual(b["turnMaxDeg"], 90.0)
        self.assertAlmostEqual(b["foldMaxDeg"], 90.0)

    def test_seam_lifts_between_stations(self):
        # All recorded stations touch the skin. A vertex-only check reports zero.
        skin = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [9.0, 0.0, 0.0], [21.0, 0.0, 0.0]])

        def nearest(q):
            idx = np.argmin(np.linalg.norm(q[:, None] - skin[None, :], axis=-1), axis=1)
            return idx, skin[idx], None

        result = seam_clearance(
            SimpleNamespace(nearest=nearest), skin, {"a": [0, 1, 2], "b": [3, 2]}
        )
        for name, distance, x, seg in [("a", 3.5, 5.5, 1), ("b", 6.0, 15.0, 0)]:
            row = result[name]
            self.assertLessEqual(row["lowerMm"], distance)
            self.assertGreaterEqual(row["upperMm"], distance)
            self.assertLessEqual(row["upperMm"] - row["lowerMm"], 0.05001)
            self.assertAlmostEqual(row["pointMm"][0], x)
            self.assertEqual(row["segment"], seg)
        with self.assertRaisesRegex(ValueError, "invalid seam precision"):
            seam_clearance(None, skin, {}, 0)

    def test_cannot_follow_a_released_route_with_unpaired_stations(self):
        points = np.zeros((3, 3))
        trial = {
            "paper": {
                "paperToSewn": [0, 0, 1, 2],
                "seams": [{"key": "side", "pairedPaperIds": [0, 1, 2, 3]}],
            }
        }
        with self.assertRaisesRegex(ValueError, "split seam"):
            follow(trial, None, None, points, points)
        trial["paper"]["seams"][0]["pairedPaperIds"][-1] = -2
        with self.assertRaisesRegex(ValueError, "invalid seam"):
            follow(trial, None, None, points, points)

    def test_incident_sets_accept_both_patterns_and_reject_split_joins(self):
        for source in (
            root / "public/cuts/ZF-Atlas-6.zfsew",
            root / "tools/sewing/fixtures/ZF-Atlas-6-straight.zfsew",
        ):
            block = decode(source)
            paths = {k: block["paperToSewn"][q[::2]] for k, q in block["seams"]}
            self.assertEqual(misplaced_ends(paths), set())
            # Splitting the weld can be invisible when both nodes are coincident.
            paths["footInner-R"] = paths["footInner-R"].astype(int)
            paths["footInner-R"][0] = -1
            self.assertEqual(misplaced_ends(paths), {"footOuter-R", "footInner-R"})

    def test_foot_patch_is_local_and_scales_with_body(self):
        x = np.array([[0, y, 8] for y in [0.0, 0.081, 0.1, 0.122, 0.4, 1.0]])
        actual = ankle_weight(x)
        np.testing.assert_allclose(actual, [1, 1, 0.022 / 0.041, 0, 0, 0])
        np.testing.assert_allclose(ankle_weight(x * 1740 + [7, -20, 2]), actual, atol=1e-12)

    def test_return_hidden_between_foot_stations(self):
        # A one millimetre recess falls between 50 and 51% of foot length.
        u = np.array([0, 50, 50.5, 51, 100])
        floor = np.array([[0, 0, 0], [0, 0, 100]])
        outer = np.column_stack([u * 0 + 40, u * 0 + 9, u])
        inner = outer.copy()
        inner[:, 0] *= -1

        def check(rail):
            edges = np.array([floor, *zip(rail, rail[1:]), *zip(inner, inner[1:])])
            return bound(edges, [rail, inner], 20.0, 84.0, 32.0)

        self.assertTrue(check(outer)["passed"])
        low = outer.copy()
        low[2, 1] = 1
        self.assertFalse(check(low)["passed"])
        turned = outer.copy()
        turned[2, 2] = 49
        self.assertFalse(check(turned)["passed"])

    def test_edge_parallel_to_station_and_cap_intersection(self):
        # The sloping triangle gives a level cut edge at y=30. Its entire
        # clipped boundary, including edges at constant z, must contribute.
        t = np.array([[[30, 0, 40], [70, 40, 40], [70, 40, 60]]], float)
        clip = low_edges(t, 30.0)
        self.assertEqual(clip.shape, (3, 2, 3))
        np.testing.assert_allclose(clip[-1], [[60, 30, 40], [60, 30, 55]])
        floor = np.array([[0, 0, 0], [0, 0, 100]])
        outer = np.array([[38, 8, 0], [38, 8, 100]])
        inner = np.array([[-38, 8, 0], [-38, 8, 100]])
        edges = np.concatenate([clip, [floor, outer, inner]])
        self.assertFalse(bound(edges, [outer, inner], 20, 84, 30)["passed"])

    def test_local_feed_cannot_hide_in_equal_total_lengths(self):
        # Same total length 5, but intervals 2 + 3 and 3 + 2.
        q = np.array([[0, 0], [2, 0], [5, 0], [3, 0], [3, 3], [3, 5]], float)
        arcs = np.array([[[0, 1], [3, 4]], [[1, 2], [4, 5]]])
        group = csr_matrix([[1, 1]])
        ratios, _ = length_rows(q, arcs)
        np.testing.assert_allclose(np.exp(ratios), [2 / 3, 3 / 2])
        np.testing.assert_allclose(length_rows(q, arcs, group)[0], 0)
        for rows in (group, None):
            _, jac = length_rows(q, arcs, rows)
            for i in range(q.size):
                d = np.zeros_like(q)
                d.ravel()[i] = 1e-6
                hi, _ = length_rows(q + d, arcs, rows)
                lo, _ = length_rows(q - d, arcs, rows)
                np.testing.assert_allclose((hi - lo) / 2e-6, jac.toarray()[:, i], atol=1e-8)

    def test_strain_on_a_fine_triangle_reaches_both_lips_only(self):
        # Two shells with coincident charts. Each shell is made of two
        # triangles, with all three corresponding vertices welded together.
        piece = np.array([[0, 0], [0, 2], [2, 0]], float)
        p = SimpleNamespace(
            xy=np.tile(piece, (4, 1)),
            tri=np.array([[0, 1, 2], [3, 5, 4], [6, 7, 8], [9, 11, 10]]),
            weld=np.array([0, 1, 2, 0, 1, 2, 3, 4, 5, 3, 4, 5]),
        )
        # First triangle on one chart subdivided at the midpoints.
        P = np.zeros((3, 12))
        P[:, :3] = [[1, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5]]
        tri = np.array([[0, 1, 2]])
        rest = np.array([[[0, 1, 0], [1, 0, 0]]], float)
        neutral = [(csr_matrix(P), tri, [rest])]
        np.testing.assert_array_equal(affected_region(p, neutral), [])
        np.testing.assert_array_equal(redistribute(p, neutral)[0], p.xy)
        loaded = [*neutral, (csr_matrix(P), tri, [rest, rest * 1.50])]
        np.testing.assert_array_equal(affected_region(p, loaded), np.arange(6))
        # Reversing the active condition or changing the paper origin
        # does not change the geodesic neighbourhood.
        p.xy += [125, -50]
        np.testing.assert_array_equal(affected_region(p, loaded[::-1]), np.arange(6))

    def test_dart_energy_gradient_is_independent_of_mirror_and_lip_order(self):
        q = np.array([[2.0, 4.0], [10.0, 1.0], [2.0, -2.0]])
        q = np.vstack((q, q * [-1, 1] + [15.0, 0.0]))
        paths = [np.array([1, 2, 0, 0]), np.array([4, 5, 3, 3])]
        f = DartAngles(q, paths, 295, 135)
        g = np.zeros_like(q)
        self.assertGreater(f(q, g), 0)
        np.testing.assert_allclose(g[:3], g[3:] * [-1, 1])
        np.testing.assert_allclose(g.sum(0), 0, atol=1e-12)
        for i in range(q.size):
            d = np.zeros_like(q)
            d.ravel()[i] = 1e-6
            plus = f(q + d, np.zeros_like(q))
            minus = f(q - d, np.zeros_like(q))
            self.assertAlmostEqual((plus - minus) / (2e-6), g.ravel()[i], places=6)
        rev = DartAngles(q, [path.reshape(-1, 2)[:, ::-1] for path in paths], 295, 135)
        self.assertEqual(f(q, np.zeros_like(q)), rev(q, np.zeros_like(q)))

    def test_material_jacobian_including_orientation_penalty(self):
        # Paper y points down. Include a compressed region in the barrier
        # and a regular region, sharing both nodes of their interior edge.
        paper = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        t = np.array([[0, 2, 1], [1, 2, 3]])
        g, a = jacobian(paper, t)
        n = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
        x = np.array([[0.0, 0.0, 0.0], [0.42, 0.03, 0.05], [0.01, 0.69, 0.0], [1.1, 1.02, -0.1]])

        def loss(z):
            return shell_energy(z, t, g, a, n, 1.07, 4.0)

        value, grad = loss(x)
        self.assertTrue(np.isfinite(value))
        for i in range(x.size):
            d = np.zeros_like(x)
            d.ravel()[i] = 1.0e-6
            numerical = (loss(x + d)[0] - loss(x - d)[0]) / (2.0e-6)
            self.assertAlmostEqual(grad.ravel()[i], numerical, places=7)
        np.testing.assert_allclose(grad.sum(0), 0, atol=1.0e-12)
        self.assertIsNone(loss(x * 0)[1])

    def test_station_spacing_and_cut_through_a_vertex(self):
        q = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 3.0]])
        np.testing.assert_allclose(proportional(q), [0, 0.25, 1])
        np.testing.assert_allclose(
            station(q, [0, 0.25, 0.5, 1]), [[0, 0, 0], [1, 0, 0], [1, 0, 1], [1, 0, 3]]
        )
        s, h = cuts(np.array([[3.0, 0.0, 0.0], [2.0, 1.0, 1.0], [1.0, 2.0, 2.0]]), 1.0)
        np.testing.assert_allclose(s, [1])
        np.testing.assert_allclose(h, [[2.0, 1.0, 1.0]])

    def test_rotated_foot_sections_clipped_at_ankle(self):
        # Flared extrusion. Both maxima are introduced by clipping the
        # triangles at the ceiling, not at any mesh vertex.
        section = np.array([[-25, 0], [25, 0], [55, 120], [-55, 120]], float)
        section = np.vstack([np.column_stack((section, np.full(4, z))) for z in (0, 240)])
        mesh = np.array(
            [
                face
                for i in range(4)
                for face in ((i, (i + 1) % 4, i + 4), ((i + 1) % 4, (i + 1) % 4 + 4, i + 4))
            ]
        )
        for sign in (1, -1):
            a = sign * 0.29
            r = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
            cloth = section @ r + [sign * 140, 12.0, -100]
            body = np.vstack([cloth, [140 * sign, 1712, 0]])
            length, transform = foot(body, sign)
            self.assertAlmostEqual(length, 240)
            levels = list(spans(cloth, mesh, sign, transform, length))
            self.assertEqual(len(levels), 65)
            for _, _, lo, hi, floor in levels:
                self.assertAlmostEqual(hi - lo, 90)
                self.assertAlmostEqual(floor, 0)

    def test_new_registration_cannot_replace_paper_or_seam_ids(self):
        old = dict(offsetXYZ="c", triangleAndWeights="b", stations="s")
        new = dict(offsetXYZ="v", triangleAndWeights="w")
        branches = dict(primary=dict(immutable=old), routed=dict(binding=new, draftSHA256="d"))
        result = routed_draft(branches)
        self.assertEqual(result["immutable"], dict(stations="s", **new))
        self.assertEqual(old["offsetXYZ"], "c")
        alternate = dict(offsetXYZ="p", triangleAndWeights="q")
        branches.update(
            alternative=dict(immutable=dict(old, stations="other")),
            routedAlternative=dict(binding=alternate, draftSHA256="alt"),
        )
        second = routed_draft(branches, "alternative")
        self.assertEqual(second["immutable"], dict(stations="other", **alternate))
        self.assertEqual(second["draftSHA256"], "alt")
        new["stations"] = "r"
        with self.assertRaisesRegex(ValueError, "unexpected draft edit"):
            routed_draft(branches)

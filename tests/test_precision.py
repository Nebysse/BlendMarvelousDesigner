# SPDX-License-Identifier: GPL-3.0-or-later
"""Run from the project directory with python -B -m unittest discover -s tests."""
import copy
import unittest

import numpy as np

from zhilan.core import draft as D, precision as P, spec as S


class PrecisionTests(unittest.TestCase):
    def setUp(self):
        self.spec = S.new_spec("尺寸测试")

    def rectangle(self, width=100):
        return P.add_shape(self.spec, "RECT", (0, 0), width, 40, name="前片")

    def piece(self, name):
        return D.piece(self.spec, name)

    def test_signed_curve_height_and_handles(self):
        piece = self.rectangle()
        for height in (12, -6):
            P.edit_curve(self.spec, piece, "E1", "BEND", rise=height)
            edge = self.piece(piece)["edges"][0]
            a, b = edge["pts"][0], edge["pts"][-1]
            midpoint = D.bezier(a, *edge["ctrl"], b, 3)[1]
            np.testing.assert_allclose(midpoint, [0, -20 - height], atol=0.0001)
        P.edit_curve(self.spec, piece, "E1", "HANDLES", start=(30, -10), end=(-20, -6))
        np.testing.assert_allclose(edge["ctrl"], [[-20, -30], [30, -26]])
        P.edit_curve(self.spec, piece, "E1", "STRAIGHT")
        self.assertNotIn("ctrl", edge)
        self.assertEqual(edge["pts"], [[-50, -20], [50, -20]])

    def test_minimum_segment_in_float32(self):
        name = self.rectangle(21)
        P.split_outline(self.spec, name, "E1", distance=np.float32(2.1))
        self.assertEqual(len(self.piece(name)["edges"]), 13)
        self.assertEqual(D.problems(self.spec, [name]), [])

    def test_curved_edge_survives_split_and_reopen(self):
        piece = self.rectangle()
        P.edit_curve(self.spec, piece, "E3", "BEND", rise=15)
        P.split_outline(self.spec, piece, "E3", parts=2)
        pc = S.loads(S.dumps(self.spec))["pieces"][0]
        self.assertTrue(all(e.get("ctrl") for e in pc["edges"][2:4]))
        np.testing.assert_allclose(pc["edges"][2]["pts"][-1], [0, 35], atol=0.001)

    def test_shapes_are_centered_counterclockwise_and_named(self):
        rect = self.rectangle()
        self.assertEqual(self.rectangle(), "前片.001")
        np.testing.assert_allclose(D.corners(self.piece(rect)), [[-50, -20], [50, -20], [50, 20], [-50, 20]])
        trap = P.add_shape(self.spec, "TRAPEZOID", (10, 20), 80, 60, top_width=70, offset=10)
        np.testing.assert_allclose(D.corners(self.piece(trap)), [[-35, -10], [45, -10], [50, 50], [-20, 50]])
        ellipse = P.add_shape(self.spec, "ELLIPSE", (5, 8), 85, 40)
        np.testing.assert_allclose(D.corners(self.piece(ellipse)), [[47.5, 8], [5, 28], [-37.5, 8], [5, -12]])
        self.assertTrue(all("ctrl" in e for e in self.piece(ellipse)["edges"]))
        self.assertEqual(D.problems(self.spec, [rect, trap, ellipse]), [])

    def test_invalid_dimensions_do_not_insert_a_piece(self):
        for kind, width, height in [("TRAPEZOID", 80, 30), ("RECT", -1, 20), ("RECT", 30, 0),
                                    ("ELLIPSE", 5, float("nan")), ("RECT", 20, float("inf")), ("CONE", 10, 20)]:
            with self.subTest(kind=kind, width=width, height=height), self.assertRaises(ValueError):
                P.add_shape(self.spec, kind, (0, 0), width, height)
        self.assertEqual(self.spec["pieces"], [])

    def test_split_preserves_seams_measures_notches_elastic_and_zipper(self):
        a = self.rectangle()
        b = D.mirror_copy(self.spec, a)
        side = {"piece": a, "from": ["E1", 0.23], "to": ["E1", 0.91], "dir": 1}
        other = {"piece": b, "from": ["E1", 0.77], "to": ["E1", 0.09], "dir": -1}
        self.spec["seams"] = [{"id": "s1", "a": side, "b": other}]
        self.spec["elastic"] = [{"piece": a, "side": copy.deepcopy(side)}]
        self.spec["attach"] = [{"side": copy.deepcopy(other)}]
        self.spec["measure"] = {"pattern": [{"a": {"piece": a, "edge": "E1", "t": 0.57}}]}
        self.spec["zippers"] = [{"a": {"piece": a, "edges": ["E1"]}, "b": {"piece": b, "edges": ["E1"]}}]
        self.piece(a)["notches"] = [{"id": "n1", "edge": "E1", "t": 0.3}]

        def coordinates(piece):
            outline = S.Outline(self.piece(piece))
            return [outline.at(outline.s_of(*get())) for get, _ in D.point_refs(self.spec, piece)]

        before = {piece: coordinates(piece) for piece in (a, b)}
        made = P.split_outline(self.spec, a, "E1", distance=27)
        self.assertEqual(set(made), {a, b})
        for key, piece in [("a", a), ("b", b)]:
            np.testing.assert_allclose(coordinates(piece), before[piece], atol=1e-4)
            self.assertEqual(len(made[piece]), 3)
            self.assertEqual(self.spec["zippers"][0][key]["edges"], ["E1", *made[piece]])
        self.assertTrue(D.twin_corner_map(self.spec, a)[1])
        np.testing.assert_allclose(D.seam_lengths(self.spec)[0][1:], [68, 68], atol=1e-4)
        self.assertEqual(D.problems(self.spec, [a, b]), [])

    def test_arc_split_keeps_curve_and_both_ends(self):
        ellipse = P.add_shape(self.spec, "ELLIPSE", (0, 0), 210, 100)
        original = self.piece(ellipse)["edges"][0]
        P.split_outline(self.spec, ellipse, "E1", parts=5)
        spans = self.piece(ellipse)["edges"][:5]
        self.assertEqual(spans[0]["pts"][0], original["pts"][0])
        self.assertEqual(spans[-1]["pts"][-1], original["pts"][-1])
        self.assertTrue(all("ctrl" in e for e in spans))
        np.testing.assert_allclose([S.polyline_len(e["pts"]) for e in spans],
                                   S.polyline_len(original["pts"]) / 5, atol=0.01)
        for prev, nxt in zip(spans, spans[1:]):
            angle, adjacent = P.edge_angle(self.spec, ellipse, prev["id"], ellipse, nxt["id"])
            self.assertTrue(adjacent)
            self.assertAlmostEqual(angle, 180, delta=0.01)

    def test_many_cuts_do_not_accumulate_reference_roundoff(self):
        name = self.rectangle(1000)
        self.piece(name)["notches"] = [{"edge": "E1", "t": 0.923456}, {"edge": "E1", "t": 0.789123}]
        P.split_outline(self.spec, name, "E1", parts=200)
        outline = S.Outline(self.piece(name))
        np.testing.assert_allclose([outline.s_of(*get()) for get, _ in D.point_refs(self.spec, name)],
                                   [923.456, 789.123], atol=1e-5, rtol=0)

    def test_reverse_cut_and_no_extra_cut_at_exact_multiple(self):
        a, b = self.rectangle(), self.rectangle()
        P.split_outline(self.spec, a, "E1", distance=30, reverse=True)
        P.split_outline(self.spec, b, "E1", distance=25)
        for piece, expected in [(a, [10, 30, 30, 30]), (b, [25] * 4)]:
            self.assertEqual(len(self.piece(piece)["edges"]), 7)
            np.testing.assert_allclose([S.polyline_len(e["pts"]) for e in self.piece(piece)["edges"][:4]], expected)

    def test_float32_mm_spacing_at_endpoint(self):
        a = self.rectangle(254)
        # Blender stores numeric fields in single precision.
        made = P.split_outline(self.spec, a, "E1", distance=float(np.float32(25.4)))
        self.assertEqual(len(made[a]), 9)
        np.testing.assert_allclose([S.polyline_len(e["pts"]) for e in self.piece(a)["edges"][:10]],
                                   25.4, atol=1e-4)

    def test_symmetric_split_avoids_cursor_snap_and_duplicates(self):
        rect = self.rectangle(12)
        self.piece(rect)["mirror_edit"] = True
        made = P.split_outline(self.spec, rect, "E1", parts=3)
        self.assertEqual(len(made[rect]), 2)
        np.testing.assert_allclose(D.corners(self.piece(rect))[:4, 0], [-6, -2, 2, 6])
        made = P.split_outline(self.spec, rect, "E2", parts=4)
        self.assertEqual(len(made[rect]), 6)
        self.assertTrue(D.self_mirror_map(self.piece(rect)))

    def test_split_rejected_atomically(self):
        a = self.rectangle()
        for kwargs in [{}, {"parts": 1}, {"parts": 1.5}, {"parts": 257}, {"parts": 2, "distance": 4},
                       {"distance": 0}, {"distance": 33}, {"distance": 100}, {"distance": float("nan")}]:
            before = copy.deepcopy(self.spec)
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                P.split_outline(self.spec, a, "E1", **kwargs)
            self.assertEqual(before, self.spec)
        b = D.mirror_copy(self.spec, a)
        self.piece(b)["edges"].pop()
        before = copy.deepcopy(self.spec)
        with self.assertRaises(ValueError):
            P.split_outline(self.spec, a, "E1", parts=2)
        self.assertEqual(before, self.spec)

    def test_concave_and_disconnected_angles_do_not_depend_on_selection_order(self):
        a = D.add_polygon(self.spec, [(0, 0), (80, 0), (80, 20), (40, 20), (40, 60), (0, 60)])
        b = P.add_shape(self.spec, "ELLIPSE", (120, 0), 40, 30)
        for edge1, other, edge2, expected in [("E3", a, "E4", (270, True)), ("E6", a, "E1", (90, True)),
                                            ("E1", a, "E3", (0, False)), ("E1", b, "E2", (90, False)),
                                            ("E4", b, "E1", (90, False))]:
            with self.subTest(edges=(edge1, other, edge2)):
                result = P.edge_angle(self.spec, a, edge1, other, edge2)
                self.assertEqual(result, P.edge_angle(self.spec, other, edge2, a, edge1))
                self.assertEqual(result, expected)
        with self.assertRaises(ValueError):
            P.edge_angle(self.spec, a, "E1", a, "E1")

    def test_non_right_angle_and_degenerate_handles(self):
        a = P.add_shape(self.spec, "TRAPEZOID", (0, 0), 120, 20, top_width=80)
        self.assertEqual(P.edge_angle(self.spec, a, "E1", a, "E2"), (45, True))
        self.assertEqual(P.edge_angle(self.spec, a, "E2", a, "E3"), (135, True))
        edge = self.piece(a)["edges"][1]
        edge["ctrl"] = [edge["pts"][0], [60, 0]]
        D.refresh_curve(edge)
        self.assertEqual(P.edge_angle(self.spec, a, "E1", a, "E2"), (90, True))

    def test_split_can_be_sewn_after_edit_and_round_trip(self):
        a = self.rectangle()
        b = self.rectangle()
        ids = P.split_outline(self.spec, a, "E1", parts=4)[a]
        self.spec["seams"].append({
            "id": "new",
            "a": {"piece": a, "from": [ids[0], 0], "to": [ids[1], 1], "dir": 1},
            "b": {"piece": b, "from": ["E3", 0.75], "to": ["E3", 0.25], "dir": -1},
        })
        reloaded = S.loads(S.dumps(self.spec))
        self.assertEqual(S.check(reloaded), [])
        self.assertEqual(D.seam_lengths(reloaded), [("new", 50, 50)])


if __name__ == "__main__":
    unittest.main()

# SPDX-License-Identifier: GPL-3.0-or-later
"""Run with python -B -m unittest discover -s tests -p test_allowance.py."""
import copy
import unittest

import numpy as np

from zhilan.core import allowance, draft, spec


def polygon(points):
    return {"edges": [{"id": str(i), "pts": [p, points[(i + 1) % len(points)]]}
                      for i, p in enumerate(points)]}


class TestAllowance(unittest.TestCase):
    rectangle = [(30, 40), (130, 40), (130, 100), (30, 100)]

    def test_winding_and_coordinates(self):
        expected = [(20, 30), (140, 30), (140, 110), (20, 110)]
        for direction in (1, -1):
            pc = polygon(self.rectangle[::direction])
            before = copy.deepcopy(pc)
            np.testing.assert_allclose(allowance.contour(pc, 10), expected[::direction])
            self.assertEqual(before, pc)

    def test_collinear_duplicate_and_closure(self):
        pc = polygon([(30, 40), (35, 40), (35, 40), *self.rectangle[1:], (30, 40)])
        np.testing.assert_allclose(allowance.contour(pc, 10),
                                   allowance.contour(polygon(self.rectangle), 10))

    def test_concave_corner(self):
        pc = polygon([(0, 0), (100, 0), (100, 40), (40, 40), (40, 100), (0, 100)])
        expected = [(-10, -10), (110, -10), (110, 50), (50, 50), (50, 110), (-10, 110)]
        np.testing.assert_allclose(allowance.contour(pc, 10), expected)

    def test_single_closed_curve(self):
        angles = np.linspace(0, -2 * np.pi, 361)
        samples = np.column_stack((np.cos(angles), np.sin(angles))) * 100
        pc = {"edges": [{"id": "E1", "pts": samples}]}
        cut = allowance.contour(pc, 10)
        self.assertEqual(cut.shape, (360, 2))
        self.assertLess(draft.signed_area(cut), 0)
        np.testing.assert_allclose(np.linalg.norm(cut, axis=1), 110, atol=0.001)

    def test_bezier_samples(self):
        pc = polygon(self.rectangle)
        edge = pc["edges"][2]
        edge["ctrl"] = [(100, 85), (60, 85)]
        draft.refresh_curve(edge)
        outline = spec.Outline(pc).B
        cut = allowance.contour(pc, 10)
        # Every straight segment, including each sampled chord, has its own parallel.
        tangent = np.roll(outline, -1, axis=0) - outline
        tangent /= np.linalg.norm(tangent, axis=1)[:, None]
        normals = np.column_stack((tangent[:, 1], -tangent[:, 0]))
        for ends in (cut, np.roll(cut, -1, axis=0)):
            np.testing.assert_allclose(((ends - outline) * normals).sum(axis=1), 10)

    def test_sharp_tip_stays_within_two_widths(self):
        pc = polygon([(0, 0), (200, 0), (0, 10)])
        cut = allowance.contour(pc, 10)
        tip = cut[cut[:, 0] > 200]
        self.assertEqual(len(tip), 2)
        self.assertLessEqual(np.linalg.norm(tip - (200, 0), axis=1).max(), 20.000001)
        self.assertGreaterEqual(tip[:, 0].min(), 210)

    def test_invalid_width(self):
        for width in (0, -1, float("nan"), float("inf"), None, "bad"):
            with self.subTest(width=width), self.assertRaisesRegex(ValueError, "宽度"):
                allowance.contour(polygon(self.rectangle), width)

    def test_invalid_outline(self):
        broken = polygon(self.rectangle)
        broken["edges"][0]["pts"][1] = (129, 40)
        # Every turn in a pentagram has the same sign, yet the edges cross.
        angles = np.arange(5) * 4 * np.pi / 5
        star = polygon(np.column_stack((np.cos(angles), np.sin(angles))) * 100)
        for pc in (broken, star, {}, polygon([]), polygon([(0, 0), (1, 1), (2, 2)]),
                   polygon([(0, 0), (90, 70), (0, 70), (70, 0)]),
                   polygon([(0, 0), (60, 0), (20, 0), (10, 60)]),
                   polygon([(0, 0), (20, 0), (20, float("nan"))])):
            with self.subTest(piece=pc), self.assertRaisesRegex(ValueError, "轮廓"):
                allowance.contour(pc, 10)

    def test_allowance_collapses_or_crosses(self):
        for gap in (15, 20):
            pc = polygon([(0, 0), (100, 0), (100, 100), (40 + gap, 100),
                          (40 + gap, 30), (40, 30), (40, 100), (0, 100)])
            with self.subTest(gap=gap), self.assertRaisesRegex(ValueError, "缝份"):
                allowance.contour(pc, 10)
        # A narrow mouth above a wider recess. No individual edge collapses.
        pc = polygon([(0, 0), (120, 0), (120, 100), (65, 100), (65, 70),
                      (95, 70), (95, 30), (25, 30), (25, 70), (55, 70),
                      (55, 100), (0, 100)])
        with self.assertRaisesRegex(ValueError, "缝份"):
            allowance.contour(pc, 10)


if __name__ == "__main__":
    unittest.main()

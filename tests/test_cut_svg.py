# SPDX-License-Identifier: GPL-3.0-or-later
"""SVG cut sheets in physical millimetres."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from zhilan.core import cut_svg, draft, spec


def points(el):
    return np.asarray([pair.split(',') for pair in el.get('points').split()], float)


class CutSVGTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name, '纸样.svg')
        self.doc = spec.new_spec('测试')
        draft.add_polygon(self.doc, [(-55, 20), (45, 20), (45, 80), (-55, 80)], '前片 & <左>')
        self.front = self.doc['pieces'][0]

    def test_scale_cut_seam_and_notch(self):
        self.front['seam_allowance_mm'] = 10
        self.front['notches'] = [{'id': 'N1', 'kind': 'slit', 'edge': 'E1', 't': 0.25}]
        before = copy.deepcopy(self.doc)
        self.assertEqual(cut_svg.write(self.doc, self.path), 1)
        self.assertEqual(self.doc, before)
        svg = ET.parse(self.path).getroot()
        box = np.fromstring(svg.get('viewBox'), float, sep=' ')
        for key, extent in zip(('width', 'height'), box[2:]):
            self.assertTrue(svg.get(key).endswith('mm'))
            self.assertEqual(float(svg.get(key)[:-2]), extent)
        group = svg.find('{*}g')
        self.assertEqual(group.get('data-name'), '前片 & <左>')
        cut, sew = group.findall('{*}polygon')
        self.assertIsNone(cut.get('stroke-dasharray'))
        self.assertTrue(sew.get('stroke-dasharray'))
        np.testing.assert_allclose(points(cut), [(-65, -10), (55, -10), (55, -90), (-65, -90)])
        np.testing.assert_allclose(points(sew), [(-55, -20), (45, -20), (45, -80), (-55, -80)])
        self.assertTrue((box[:2] < points(cut).min(axis=0)).all())
        self.assertTrue((box[:2] + box[2:] > points(cut).max(axis=0)).all())
        mark = group.find('{*}circle')
        self.assertEqual((float(mark.get('cx')), float(mark.get('cy'))), (-30, -20))

    def test_selection_and_original_layout(self):
        draft.add_polygon(self.doc, [(70, 5), (100, 5), (100, 55), (70, 55)], '后片')
        back = self.doc['pieces'][1]
        back['enabled'] = False
        for selected, names in [(None, [self.front['name']]), (['后片'], ['后片']),
                                ([self.front['name'], '后片'], [self.front['name'], '后片'])]:
            with self.subTest(pieces=selected):
                self.assertEqual(cut_svg.write(self.doc, str(self.path), selected), len(names))
                groups = ET.parse(self.path).getroot().findall('{*}g')
                self.assertEqual([g.get('data-name') for g in groups], names)
                for g in groups:
                    cut, = g.findall('{*}polygon')
                    original = spec.Outline(draft.piece(self.doc, g.get('data-name'))).B
                    np.testing.assert_allclose(points(cut), original * [1, -1])

    def test_no_output_on_invalid_selection_allowance_or_outline(self):
        with self.assertRaises(ValueError):
            cut_svg.write(self.doc, self.path, [])
        self.assertFalse(self.path.exists())
        self.path.write_bytes(b'original')
        for width in (-2, float('nan'), 'invalid'):
            self.front['seam_allowance_mm'] = width
            with self.assertRaisesRegex(ValueError, '前片'):
                cut_svg.write(self.doc, self.path)
        self.front['seam_allowance_mm'] = 10
        self.doc['pieces'].append({'name': '坏片', 'edges': [
            {'id': 'E1', 'pts': [(0, 0), (70, 60), (0, 50), (60, 0), (0, 0)]}]})
        with self.assertRaisesRegex(ValueError, '坏片'):
            cut_svg.write(self.doc, self.path)
        self.assertEqual(self.path.read_bytes(), b'original')
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_failed_replace_keeps_existing_output(self):
        self.path.write_bytes(b'original')
        with patch.object(Path, 'replace', side_effect=PermissionError), self.assertRaises(PermissionError):
            cut_svg.write(self.doc, self.path)
        self.assertEqual(self.path.read_bytes(), b'original')
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])


if __name__ == '__main__':
    unittest.main()

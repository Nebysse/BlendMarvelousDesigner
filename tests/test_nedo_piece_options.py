# SPDX-License-Identifier: GPL-3.0-or-later
import unittest

from zhilan.core import draft, fold_hand, precision, spec as S


class NedoPieceOptions(unittest.TestCase):
    def setUp(self):
        self.spec = S.new_spec("袖口")
        self.left = precision.add_shape(self.spec, "RECT", (-140, 0), 166, 18, name="左袖口")
        self.right = draft.mirror_copy(self.spec, self.left)
        self.shirt = precision.add_shape(self.spec, "RECT", (0, 120), 220, 120, name="衬衫")
        self.names = [self.left, self.right, self.shirt]

    def test_mirror_and_active_job_subset(self):
        before = S.dumps(self.spec)
        self.assertTrue(S.set_nedo_value(self.spec, [self.left], "nedo_tension", 6))
        self.assertFalse(S.set_nedo_value(self.spec, [self.left], "nedo_tension", 6))
        S.set_nedo_value(self.spec, [self.right, self.shirt], "nedo_follow", -1)
        S.set_nedo_value(self.spec, [self.left], "nedo_piece_support", .25)
        saved = S.loads(S.dumps(self.spec))
        self.assertEqual(S.nedo_piece_options(saved, self.names, True), {
            'nedo_tension': {self.left: 6., self.right: 6.},
            'nedo_piece_support': {self.left: .25, self.right: .25},
            'nedo_follow': dict.fromkeys(self.names, -1)})
        self.assertEqual(S.nedo_piece_options(saved, [self.left], False),
                         {'nedo_tension': {self.left: 6.}, 'nedo_piece_support': {self.left: .25}})
        self.assertEqual([fold_hand.shape_only(p) for p in saved['pieces']], S.loads(before)['pieces'])
        S.set_nedo_value(saved, self.names, "nedo_follow", 0)
        S.set_nedo_value(saved, [self.right], "nedo_piece_support", 0)
        S.set_nedo_value(saved, [self.right], "nedo_tension", 1)
        self.assertEqual(S.dumps(saved), before)
        self.assertEqual(S.nedo_piece_options(saved, self.names, True), {})

    def test_unlinked_mirrors_and_mixed_values(self):
        self.spec['symmetry'] = 'off'
        S.set_nedo_value(self.spec, [self.left], "nedo_follow", 2)
        self.assertEqual(S.nedo_piece_options(self.spec, self.names, True),
                         {'nedo_follow': {self.left: 2}})
        S.set_nedo_value(self.spec, [self.left, self.right], "nedo_follow", 2)
        self.assertEqual(S.nedo_piece_options(self.spec, self.names, True),
                         {'nedo_follow': {self.left: 2, self.right: 2}})

    def test_invalid_values_rejected_before_mutation(self):
        before = S.dumps(self.spec)
        for key, values in [('nedo_tension', [True, 0.9, 6.1, float("nan"), "2"]),
                            ('nedo_piece_support', [False, -.1, 1.1, float("nan"), ".5"]),
                            ('nedo_follow', [True, -2, 256, 1.5])]:
            for value in values:
                with self.assertRaises(ValueError):
                    S.set_nedo_value(self.spec, [self.left], key, value)
        with self.assertRaises(ValueError):
            S.set_nedo_value(self.spec, [self.left, 'missing'], 'nedo_follow', 1)
        self.assertEqual(S.dumps(self.spec), before)

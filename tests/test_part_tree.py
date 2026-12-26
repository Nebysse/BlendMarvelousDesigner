# SPDX-License-Identifier: GPL-3.0-or-later
"""The collection tree must not change garment ownership or simulation groups."""
import copy
import json
import unittest

from zhilan.core import part_tree as T


def pattern(*names):
    return {'name': '样衣', 'pieces': [{'name': n} for n in names]}


def children(tree, parent=T.ROOT):
    return {g['name']: i for i, g in tree.items() if g['parent'] == parent}


class PartTree(unittest.TestCase):
    def test_auto_groups_are_stable_and_complete(self):
        spec = pattern('Shirt_F', 'Shirt_B', 'Puff_R', 'Cuff_R', 'Collar_L', 'Puff_L', 'Cuff_L',
                       'Strap_L', 'Strap_R', 'R2_B', 'R1_F', 'Base_F', 'Belt_B', 'Bodice_F',
                       'Bow_R', 'Bow_L', 'Knot')
        spec['pieces'][0]['label'] = '衬衣 · 前'
        spec['pieces'][1]['label'] = '衬衣 · 后'
        before = copy.deepcopy(spec)
        tree = T.build(spec)
        roots = children(tree)
        self.assertEqual(list(roots), ['衬衫', '吊带裙', '蝴蝶结'])
        self.assertEqual(T.members(tree, children(tree, roots['衬衫'])['衣袖']),
                         ['Puff_R', 'Cuff_R', 'Puff_L', 'Cuff_L'])
        self.assertEqual(T.members(tree, children(tree, roots['吊带裙'])['裙摆']), ['R2_B', 'R1_F', 'Base_F'])
        self.assertCountEqual(T.members(tree, T.ROOT), [pc['name'] for pc in spec['pieces']])
        self.assertTrue(all(T.members(tree, gid) for gid in tree))
        self.assertEqual(tree, T.build(spec))
        self.assertEqual(tree, T.build(spec, json.loads(json.dumps(tree))))
        self.assertEqual(spec, before)

    def test_ownership_role_and_fallback(self):
        spec = pattern('左袖', '右袖', 'p01', 'p02', 'p03', 'p04')
        spec['garments'] = [dict(id='a', name='外衣'), dict(id='b', name='外衣')]
        a, b, c, d, e, f = spec['pieces']
        a.update(garment='a', label='后身拼片', role='back', layer=1)
        b.update(garment='b', layer=1, enabled=False)
        spec['seams'] = [dict(a=c, b=d), dict(a=d, b=e, enabled=False)]
        for sm in spec['seams']:
            for side in ('a', 'b'):
                sm[side] = {'piece': sm[side]['name']}
        e.update(fabric_id='silk')
        spec['fabrics'] = [{'id': 'silk', 'name': '真丝'}]
        tree = T.build(spec)
        roots = children(tree)
        self.assertEqual(T.members(tree, children(tree, roots['外衣'])['衣身']), ['左袖'])
        self.assertEqual(T.members(tree, roots['外衣 (2)']), ['右袖'])
        self.assertEqual(T.members(tree, roots['缝合组 1']), ['p01', 'p02'])
        self.assertEqual(T.members(tree, roots['真丝']), ['p03'])
        self.assertEqual(tree[T.ROOT]['pieces'], [f['name']])
        self.assertEqual(T.piece_label(a), '后身拼片')
        self.assertEqual(T.piece_label({'name': 'Puff_L'}), '左泡泡袖')
        self.assertEqual(T.piece_label({'name': 'Unknown.Name_L'}), 'Unknown.Name_L')

    def test_edit_nested_and_dissolve(self):
        spec = pattern('a', 'b', 'c')
        tree = T.build(spec)
        outer = T.add_group(tree, T.ROOT, '外搭')
        inner = T.add_group(tree, outer, '  袖口  ')
        aside = T.add_group(tree, T.ROOT, '袖口')
        T.move_pieces(tree, ['b', 'a', 'a'], inner)
        T.move_pieces(tree, 'c', outer)
        self.assertCountEqual(T.members(tree, outer), ['a', 'b', 'c'])
        self.assertEqual(T.descendants(tree, outer), [outer, inner])
        T.rename_group(tree, outer, '外套')
        T.move_group(tree, outer, aside)
        self.assertEqual(T.descendants(tree, aside), [aside, outer, inner])
        T.move_group(tree, outer, T.ROOT)
        self.assertEqual(T.build(spec, tree), tree)
        T.remove_group(tree, outer)
        self.assertNotIn(outer, tree)
        self.assertEqual(tree[inner]['name'], '袖口 (2)')
        self.assertEqual(tree[inner]['parent'], T.ROOT)
        self.assertEqual(tree[T.ROOT]['pieces'], ['c'])
        self.assertCountEqual(T.members(tree, T.ROOT), ['a', 'b', 'c'])

    def test_invalid_edits_are_atomic(self):
        tree = T.build(pattern('a', 'b'))
        parent = T.add_group(tree, T.ROOT, '父')
        child = T.add_group(tree, parent, '子')
        before = copy.deepcopy(tree)
        for op, args in [
            (T.add_group, (parent, '子')), (T.rename_group, (parent, '   ')),
            (T.move_group, (parent, child)), (T.move_group, (child, child)),
            (T.move_group, (T.ROOT, child)), (T.remove_group, (T.ROOT,)),
            (T.remove_group, ('missing',)), (T.move_pieces, (['a', 'unknown'], child)),
            (T.move_pieces, ([], child)), (T.move_pieces, (['a'], 'missing')),
        ]:
            with self.subTest(op=op.__name__, args=args):
                with self.assertRaises(ValueError):
                    op(tree, *args)
                self.assertEqual(tree, before)

    def test_reconcile_saved_data(self):
        spec = pattern('a', 'b', 'added')
        saved = {
            'root': dict(name='自定义', parent='x', pieces=['a', 'deleted']),
            'x': dict(name='X', parent='y', pieces=['a', 'b', 'b']),
            'y': dict(name='Y', parent='x', pieces=[]),
            'z': dict(name='Z', parent='absent', pieces=[None]),
            'bad': dict(name='', parent='bad', pieces='a'),
        }
        before = copy.deepcopy(saved)
        tree = T.build(spec, saved)
        self.assertEqual(saved, before)
        self.assertEqual(tree[T.ROOT], dict(name='自定义', parent='', pieces=['a', 'added']))
        self.assertEqual(tree['z']['parent'], T.ROOT)
        self.assertCountEqual(T.descendants(tree, T.ROOT), list(saved))
        self.assertCountEqual(T.members(tree, T.ROOT), ['a', 'b', 'added'])
        self.assertEqual(T.build(spec, tree), tree)
        self.assertEqual(T.build(spec, {'bad': None}), T.build(spec))
        self.assertEqual(T.members(T.build(pattern()), T.ROOT), [])

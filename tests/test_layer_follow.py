# SPDX-License-Identifier: GPL-3.0-or-later
"""Exercise the staged GPU controller without an OpenCL device."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from zhilan.solver.nedo import layered
from zhilan.solver.nedo.live_seams import LiveSeams
from zhilan.solver.nedo.seams import close_seams


class PreviewStub(layered.Preview):
    """Use the real weld selection, pin bookkeeping and live parameter updates."""
    def __init__(self, scene, avatar, cfg, *, separate, **unused):
        self.cfg = cfg
        self._live_seams = LiveSeams(scene, avatar, cfg)
        self.names = cfg['nedo_names']
        self.start = scene['Xinit'] / 1000
        self.part = np.repeat(np.arange(len(self.names)), 3)
        self.frozen = frozenset(cfg.get('frozen_pieces', ()))
        self.hard = np.zeros(len(self.start), bool)
        for pin in cfg['pins']:
            self.hard[pin['verts']] = True
        self.mapping = close_seams(self.start, scene['F'], scene['E_st'],
                                   separate | self.hard | self._held(self.frozen))
        x = self.mapping.x
        zeros = lambda: np.zeros_like(x)
        self.tacked = np.zeros(len(x), bool)
        self.op = SimpleNamespace(network=None, _mesh_uid=0, _geom_version=0,
                                  model=SimpleNamespace(pinned=self.tacked.copy()))
        self.state = SimpleNamespace(positions=x.copy(), velocity=zeros(), previous_velocity=zeros(),
            prev_frame_pos=x.copy(), frame=0, prev_frame_substeps=0, log_scale6=np.zeros(6),
            history=SimpleNamespace(last_gradient=zeros(), last_update=zeros()))
        self.elastic = SimpleNamespace(params=lambda *args: None, inherit=lambda *args: None)
        self._selection = None
        self._tack_pending = False
        self.diagnostics = {}
        self._sync_pins()

    def step(self, *, readback_full):
        self.readback = readback_full
        self.state.positions[~self.op.model.pinned, 2] += .001
        return self.mapping.expand(self.state.positions)

    def close(self):
        pass


class TestLayerFollow(unittest.TestCase):
    def setUp(self):
        p = patch.object(layered, 'Preview', PreviewStub)
        p.start()
        self.addCleanup(p.stop)

    def preview(self, **options):
        # Non-contiguous ranks and interleaved pieces stress global/local remapping.
        names = ['dress', 'sleeve', 'bow', 'shirt', 'cuff']
        pts = np.array([[0, 0, 0], [20, 0, 0], [0, 20, 0]], dtype='f')
        scene = dict(Xinit=np.vstack([pts+[0, 0, z] for z in range(5)]),
                     offs=np.arange(0, 15, 3), F=np.arange(15).reshape(-1, 3),
                     E_st=np.array([[3, 9], [4, 13], [1, 10], [6, 12]]))
        cfg = dict(nedo_names=names, nedo_layer_delay=1, nedo_sequential=True,
                   nedo_freeze_done=True, layers=dict(zip(names, [9, 2, 15, 2, 2])))
        cfg.update(options)
        return layered.LayeredPreview(scene, dict(body_co=[], body_tri=[]), cfg)

    def test_follow_counts_nonempty_stages(self):
        p = self.preview(nedo_follow={'sleeve': -1, 'cuff': 1},
                         nedo_tension={'cuff': 5., 'bow': 2.})
        self.assertEqual(p.current.cfg['nedo_tension'], {'cuff': 5.})
        self.assertEqual(p.current.mapping.joined, 0)
        first = p.step()
        self.assertTrue(p.current.readback)
        second = p.step()
        row = p.transitions[-1]
        self.assertEqual((row['level'], row['locked'], row['following']),
                         (9, ['shirt'], ['cuff', 'sleeve']))
        np.testing.assert_array_equal(second[9:12], first[9:12])
        self.assertGreater(second[12, 2], first[12, 2])
        self.assertEqual(p.sewn.tolist(), [[3, 9], [4, 13], [1, 10]])
        last = p.step()
        np.testing.assert_array_equal(last[12:], second[12:])
        self.assertGreater(last[3, 2], second[3, 2])
        self.assertEqual(p.transitions[-1]['following'], ['sleeve'])
        self.assertEqual(p.current.cfg['nedo_tension'], {'cuff': 5., 'bow': 2.})

    def test_strict_preserves_free_history_and_manual_pins(self):
        p = self.preview(nedo_follow={'sleeve': 1, 'cuff': -1}, nedo_strict_flat=True,
                         pins=[dict(verts=[5])])
        p.params({'frozen': ['cuff']})
        p.step()
        state = p.current.state
        state.velocity[:] = 2.
        state.previous_velocity[:] = 3.
        state.history.last_gradient[:] = 4.
        state.history.last_update[:] = 5.
        state.frame = 8
        state.log_scale6[:] = 6.
        p.prepare_step()
        active = p.current.state
        self.assertEqual(active.frame, 8)
        self.assertTrue((active.log_scale6 == 6.).all())
        for arr, val in [(active.velocity, 2.), (active.previous_velocity, 3.),
                         (active.history.last_gradient, 4.), (active.history.last_update, 5.)]:
            expected = np.zeros_like(arr)
            expected[3:5] = val
            np.testing.assert_array_equal(arr, expected)
        self.assertEqual(p.current.frozen, {'cuff', 'shirt'})
        self.assertNotIn(12, p.moving)
        p.params({'frozen': []})
        self.assertEqual(p.current.frozen, {'shirt'})
        self.assertIn(12, p.moving)
        self.assertTrue(p.current.op.model.pinned[5])
        self.assertFalse(p.current.op.model.pinned[-1])
        p.params({'frozen': ['cuff', 'sleeve']})
        self.assertEqual(p.sewn.tolist(), [[1, 10]])
        p.params({'frozen': []})
        self.assertEqual(p.sewn.tolist(), [[3, 9], [4, 13], [1, 10]])

    def test_old_seam_still_blocks_settling(self):
        p = self.preview(nedo_follow={'sleeve': 1})
        p.step()
        p.prepare_step()
        points = np.zeros_like(p.start)
        points[3, 0] = .013
        for age in range(5):
            self.assertFalse(p._settled(points, age))
        self.assertAlmostEqual(p.transitions[-1]['seam_max_mm'], 13.)
        points.fill(0.)
        for age in range(5, 10):
            settled = p._settled(points, age)
        self.assertTrue(settled)

    def test_small_following_group_is_not_diluted(self):
        values = np.zeros(100)
        values[0] = 8.
        carried = np.arange(100) == 0
        self.assertEqual(layered._stage_p95(values, carried), 8.)
        self.assertEqual(layered._stage_p95(values, ~carried), 8.)
        self.assertEqual(layered._stage_p95(values, np.zeros(100, bool)), 0.)

    def test_live_ignores_old_activation_order_and_preserves_manual_freeze(self):
        solver = str(Path(layered.__file__).resolve().parents[1])
        with patch.object(sys, 'path', [solver, *sys.path]):
            from nedo_live import _live_config
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'config.json'
            requested = dict(selected_pieces=['sleeve'], frozen_pieces=['shirt'])
            old = dict(requested, nedo_sequential=True, layers={'shirt': 0, 'sleeve': 1},
                       nedo_layer_delay=180, ordered_radial_center_mm=[0., 0.], nedo_freeze_done=True)
            path.write_text(json.dumps(old), encoding='utf8')
            self.assertEqual(_live_config(path), requested)

    def test_default_still_welds_and_locks_whole_previous_layer(self):
        p = self.preview()
        self.assertEqual(p.current.mapping.joined, 2)
        first = p.step()
        second = p.step()
        self.assertEqual(p.locked, {'sleeve', 'shirt', 'cuff'})
        np.testing.assert_array_equal(first[9:], second[9:])
        self.assertEqual(p.moving.tolist(), [0, 1, 2])

    def test_reject_bad_setting_before_construction(self):
        for invalid in [-2, 256, .5, True, '2', None]:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.preview(nedo_follow={'sleeve': invalid})
        for option in ('nedo_follow', 'nedo_tension'):
            with self.assertRaises(ValueError):
                self.preview(**{option: {'missing': 1}})

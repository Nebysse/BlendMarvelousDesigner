# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender -b --factory-startup --python-exit-code 1 --python tests/selected_sim.py."""
from pathlib import Path
import json
import os
import sys
import tempfile
from types import SimpleNamespace

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import zhilan
from zhilan import dress, store
from zhilan.core import precision, spec
from zhilan.garment import control_basis as CB, mesh_buffers as MB
from zhilan.solver.selected import SelectedPreview
from zhilan.tools import selection
from zhilan.views import pattern_view, placed_view

C = bpy.context


def test_grab(job, selected, anchor):
    """The panel under the brush has a different index after parked panels drop out."""
    from zhilan.solver.cpu_preview import CPUPreview
    from zhilan.solver.nedo.engine import Preview
    cfg = json.loads((job / 's1/config.json').read_text(encoding='utf8'))
    cfg.update(selected_pieces=[selected], assembly_anchors=[anchor], frozen_pieces=[anchor])
    factory = CPUPreview if cfg['nedo_backend'] == 'CPU' else Preview
    with np.load(job / 'scene.idx.npz') as mesh, np.load(job / 'avatar.npz') as avatar:
        with SelectedPreview(factory, mesh, avatar, cfg) as test:
            test.params({'frozen': []})
            assert test.anchors <= set(test.solver.frozen)
            ids = test.moving
            assert test.lookup[ids[0]] != ids[0]
            indices = ids[np.argsort(test.start[ids, 0])[-6:]]
            xyz = test.start[indices].mean(axis=0)
            test.grab(dict(id=1, verts=indices, target=xyz + [0, 0, .012], origin=xyz, strength=3.))
            for _ in range(8):
                frame = test.step()
            test.grab(None)
            fixed = np.ones(len(test.start), bool)
            fixed[ids] = False
            np.testing.assert_array_equal(frame[fixed], test.start[fixed])
            assert np.max(frame[indices, 2] - test.start[indices, 2]) > .001

        if factory is Preview:
            # A tightly folded, static decoration must not block an unrelated
            # selection. The identical distortion on moving fabric is unsafe.
            data = dict(mesh)
            flat = data['flat'] = data['flat'].copy()
            offsets = np.r_[data['offs'], len(flat)]

            def stretch(name):
                k = cfg['nedo_names'].index(name)
                group = flat[offsets[k]:offsets[k + 1]]
                group[:, 0] = group[0, 0] + 12 * (group[:, 0] - group[0, 0])

            cfg['nedo_paper_rest'] = True
            stretch(anchor)
            with SelectedPreview(factory, data, avatar, cfg) as test:
                frame = test.step()
                np.testing.assert_array_equal(frame[fixed], test.start[fixed])
            stretch(selected)
            with np.testing.assert_raises_regex(ValueError, '拉伸或压缩过大'):
                SelectedPreview(factory, data, avatar, cfg)


def run(root):
    p = C.scene.zhilan
    p.nedo_backend = os.environ.get('ZHILAN_SELECTED_BACKEND', 'CPU')
    p.nedo_tack = p.nedo_pattern_bands = False
    p.live_gravity = False
    p.mesh_size = 10.
    sp = spec.new_spec("分片缝合")
    left, right, trim = [precision.add_shape(sp, "RECT", (x, 0), 40, 60, name=name)
                        for name, x in (("左片", -30), ("右片", 30), ("饰片", 90))]
    for i, pc in enumerate(sp['pieces']):
        pc['layer'] = 9 - i
        sp.setdefault('placement', {})[pc['name']] = {
            'guide': 'flat', 'flat': {'o': [0., 0., 100.], 'R': np.eye(3).tolist()}, 'anchor': [0., 0.]}
    for i, (a, b) in enumerate(((left, right), (right, trim))):
        sp['seams'].append(dict(id=f"seam{i}", enabled=True, source="user",
                                a={'piece': a, 'from': ['E2', 0], 'to': ['E2', 1], 'dir': 1},
                                b={'piece': b, 'from': ['E4', 1], 'to': ['E4', 0], 'dir': -1}))
    store.write(C, sp)
    pattern_view.rebuild(C, *store.get(C))
    shapes = dress.prepare(C, p.mesh_size, shapes_only=True)
    placed_view.build(C, sp, shapes['pat'], shapes['tris'], shapes['X'], shapes['pairs'])
    C.view_layer.update()
    rest = np.vstack(shapes['X']) * .001
    assert bpy.ops.wm.save_as_mainfile(filepath=str(root / 'test.blend')) == {'FINISHED'}

    def solve(names, expected, anchors, steps, *, by_selection=False):
        if by_selection:
            selection.project(C, names)
            assert set(dress.selected_sim_pieces(C)) == set(names)
        args = {} if by_selection else dict(pieces_json=json.dumps(names))
        assert bpy.ops.zhilan.dress(mode='LOCAL', button='LOCAL', max_steps=steps, **args) == {'FINISHED'}
        C.view_layer.update()
        g = CB.garment(C)
        assert CB.result_names(g, C) == set(expected), CB.basis(g)
        # The hit test excludes even an occluding layer that is not in this selection.
        op = SimpleNamespace(ob=g, local=names, info={'names': CB.names(g)})
        seen = dress.ZHILAN_OT_SimDress._seen_faces(op, C, g.data)
        owners = MB.owners(g.data, g.data.attributes['ac9_piece'])
        np.testing.assert_array_equal(seen, np.isin(owners, [CB.names(g).index(n) for n in names]))
        job = Path(dress.job_of(g))
        log = json.loads((job / 's1/run_log.json').read_text(encoding='utf8'))
        stats = log['nedo']
        assert set(stats['selected']) == set(names)
        assert set(stats['anchors']) == set(anchors)
        assert set(stats['parked']) == {left, right, trim} - set(names) - set(anchors)
        assert log['stopped_at'] == steps
        with np.load(job / 'scene.idx.npz') as idx:
            starts = np.r_[idx['offs'], len(g.data.vertices)]
            points = MB.coordinates(g.data)
            a, b = idx['E_st'].T
            gaps = np.linalg.norm(points[a] - points[b], axis=1) * 1000.
            return {n: points[i:j] for n, i, j in zip(CB.names(g), starts, starts[1:])}, gaps

    assert bpy.ops.zhilan.dress(mode='LOCAL', pieces_json='["missing"]', max_steps=2) == {'CANCELLED'}
    assert bpy.ops.zhilan.dress(mode='LOCAL', pieces_json='[]', max_steps=2) == {'CANCELLED'}
    initial, before = solve([left], [left], [], 2, by_selection=True)
    assert min(before) > 19.
    first, middle = solve([right], [left, right], [left], 40)
    for name in (left, trim):
        np.testing.assert_array_equal(initial[name], first[name])
    assert min(middle) < 1. and max(middle) > 19., middle
    assembled, after = solve([trim], [left, right, trim], [left, right], 50, by_selection=True)
    for name in (left, right):
        np.testing.assert_array_equal(first[name], assembled[name])
    assert max(after) < 1., after
    test_grab(Path(dress.job_of(CB.garment(C))), trim, right)
    adjusted, _ = solve([left, right], [left, right, trim], [trim], 4)
    np.testing.assert_array_equal(assembled[trim], adjusted[trim])
    assert bpy.ops.zhilan.fit_switch(target='READY') == {'FINISHED'}
    np.testing.assert_allclose(MB.coordinates(CB.garment(C).data), rest, atol=1e-6)
    solve([trim], [trim], [], 3)
    print('SELECTED SIMULATION PASS', p.nedo_backend, 'gap_mm', round(float(max(after)), 4))


zhilan.register()
try:
    with tempfile.TemporaryDirectory() as folder:
        run(Path(folder))
finally:
    zhilan.unregister()

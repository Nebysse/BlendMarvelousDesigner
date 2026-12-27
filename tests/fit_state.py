# SPDX-License-Identifier: GPL-3.0-or-later
"""Run with Blender -b --factory-startup --python-exit-code 1 --python tests/fit_state.py."""
from importlib import import_module
import json
from pathlib import Path
import sys
import tempfile

import bpy
import numpy as np

if hasattr(bpy.types.Scene, 'zhilan'):
    package = bpy.context.scene.zhilan.__class__.__module__.rsplit('.', 1)[0]
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    package = 'zhilan'
    import_module(package).register()

store = import_module(package + '.store')
spec = import_module(package + '.core.spec')
precision = import_module(package + '.core.precision')
PV = import_module(package + '.views.pattern_view')
PLV = import_module(package + '.views.placed_view')
C = bpy.context


def world(ob):
    return np.array([ob.matrix_world @ v.co for v in ob.data.vertices])


def make_panels():
    sp = spec.new_spec('Independent local results')
    for i, name in enumerate(('A', 'B')):
        precision.add_shape(sp, 'RECT', (i * 160, 0), 100, 120, name=name)
    store.write(C, sp)
    PV.rebuild(C, *store.get(C))
    coll = PLV._collection(C)
    flat, ready, fitted = {}, {}, {}
    for i, pc in enumerate(sp['pieces']):
        name = pc['name']
        xy = flat[name] = np.array([edge['pts'][0] for edge in pc['edges']])
        xyz = np.column_stack((xy, np.full(4, 100. + 40. * i)))
        origin = xyz.mean(axis=0)
        mesh = PLV._mesh(name, xy, [(0, 1, 2), (0, 2, 3)], xyz, origin)
        ob = bpy.data.objects.new(PLV.PREFIX + name, mesh)
        coll.objects.link(ob)
        ob.location = origin * .001
        C.view_layer.update()
        PLV._tag(ob, sp, name, xy)
        ready[name] = xyz * .001
        fitted[name] = ready[name].copy()
        fitted[name][:, 2] += np.array([.10, .11, .13, .14]) * (i + 1)
        PLV.write_local_result(ob, fitted[name])
    C.view_layer.update()
    return flat, ready, fitted


def test(root):
    flat, ready, fitted = make_panels()
    original = json.loads(store.text(C).as_string())
    pattern = {name: world(ob) for name, ob in PV.piece_objects().items()}

    def check(state):
        C.view_layer.update()
        doc = json.loads(store.text(C).as_string())
        for field in ('pieces', 'seams', 'folds', 'fabrics'):
            assert doc[field] == original[field], field
        panels = PLV.objects(store.get(C)[0])
        paper = PV.piece_objects()
        assert panels.keys() == paper.keys() == flat.keys()
        expected = fitted if state == 'FITTED' else ready
        for name, ob in panels.items():
            np.testing.assert_allclose(world(paper[name]), pattern[name], atol=1e-7)
            np.testing.assert_array_equal(PLV.hand_shape(ob)[0], flat[name])
            np.testing.assert_allclose(world(ob), expected[name], atol=1e-7)
            assert PLV.from_sim(ob) == (state == 'FITTED'), (name, state)
        return panels

    def switch(state):
        result = bpy.ops.zhilan.fit_switch(target=state)
        assert result == {'FINISHED'}, (state, result)
        return check(state)

    def reload_state(state):
        path = str(root / (state + '.blend'))
        assert bpy.ops.wm.save_as_mainfile(filepath=path) == {'FINISHED'}
        assert bpy.ops.wm.open_mainfile(filepath=path, load_ui=False, use_scripts=False) == {'FINISHED'}
        check(state)

    check('FITTED')
    switch('READY')
    switch('FITTED')
    panels = switch('READY')
    # Exercise both a rigid placement and a hand-edited vertex on the other panel.
    panels['A'].location.x += .032
    ready['A'][:, 0] += .032
    panels['B'].data.vertices[2].co.y -= .018
    panels['B'].data.update()
    ready['B'][2, 1] -= .018
    check('READY')
    reload_state('READY')
    switch('FITTED')
    reload_state('FITTED')
    switch('READY')
    panels = switch('FITTED')

    # A bad second record must leave the first piece and both backups usable.
    mesh = panels['B'].data
    saved = mesh[PLV.LOCAL_RECORD]
    mesh[PLV.LOCAL_RECORD] = json.dumps(dict(json.loads(saved), piece='A'))
    assert bpy.ops.zhilan.fit_switch(target='READY') == {'CANCELLED'}
    check('FITTED')
    mesh[PLV.LOCAL_RECORD] = saved
    switch('READY')
    switch('FITTED')

    # Continuing a full simulation from a local fit must carry the edited starting pose.
    fit = import_module(package + '.operators.fit_state')
    triangles = np.array([[0, 1, 2], [0, 2, 3]])
    start = fit.capture(C, np.vstack(list(flat.values())), np.vstack([triangles, triangles+4]),
                        list(flat), np.vstack(list(fitted.values()))*1000)
    np.testing.assert_allclose(start, np.vstack(list(ready.values())), atol=1e-7)
    # A new simulation made from the initial state replaces the paired result.
    for name, ob in switch('READY').items():
        fitted[name][:, 2] += .025
        PLV.write_local_result(ob, fitted[name])
    switch('READY')
    switch('FITTED')


with tempfile.TemporaryDirectory(prefix='zhilan-fit-state-') as directory:
    test(Path(directory))
print('Zhilan placed fit states passed', package)

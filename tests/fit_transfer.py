# SPDX-License-Identifier: GPL-3.0-or-later
"""Run with Blender --factory-startup -b --python-exit-code 1 --python tests/fit_transfer.py."""
from importlib import import_module
from pathlib import Path
import sys
import tempfile

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if hasattr(bpy.types.Scene, 'zhilan'):
    package = bpy.context.scene.zhilan.__class__.__module__.rsplit('.', 1)[0]
else:
    package = 'zhilan'
    import_module(package).register()

store = import_module(package + '.store')
D = import_module(package + '.dress')
FS = import_module(package + '.operators.fit_state')
RR = import_module(package + '.garment.result_reference')
S = import_module(package + '.core.spec')
P = import_module(package + '.core.precision')
DT = import_module(package + '.tools.draft_tool')
C = bpy.context


def test(root):
    sp = S.new_spec('Fit')
    name = P.add_shape(sp, 'RECT', (0, 0), 100, 120, name='Front')
    edge = sp['pieces'][0]['edges'][0]['id']
    store.write(C, sp)
    import_module(package + '.views.pattern_view').rebuild(C, *store.get(C))
    D.mesh_cache_dir = lambda context: str(root / 'meshes')
    pat, _ = D._build_cached(sp, C.scene.zhilan.mesh_size)
    tris, bad = D.triangulate(pat)
    assert not bad
    flat, faces = pat['V0'], tris[0]
    fp = np.zeros(len(faces), dtype=np.int32)
    result = np.column_stack((flat, np.full(len(flat), 300.)))
    start = result.copy()
    start[:, 2] = 100.
    g = D.garment_object(C, D.garment_name(sp), flat, faces, fp, result, [name])
    FS.attach(g, start * .001)
    g['ac9_job'] = str(root / 'result')
    RR.write_result(g['ac9_job'], 'carried', [name], [0], faces, fp, flat, result,
                    S.dumps(sp), pattern=pat)
    C.view_layer.update()

    def bend(height):
        old = store.get(C)[0]
        edited = S.loads(S.dumps(old))
        P.edit_curve(edited, name, edge, 'BEND', rise=height)
        store.write(C, edited)
        DT.carry_to_3d(C, old, edited)

    def switch(target, z):
        assert bpy.ops.zhilan.fit_switch(target=target) == {'FINISHED'}
        np.testing.assert_allclose(D.shown_shape(C, g)[:, 2], z, atol=.001)

    bend(10.)
    assert FS._STAMP in g.data and not FS.is_ready(g)
    assert len(g.data.vertices) != len(flat)
    switch('READY', 100.)
    bend(20.)
    assert FS.is_ready(g)
    switch('FITTED', 300.)
    switch('READY', 100.)
    switch('FITTED', 300.)
    # At frame 2 the underlying mesh is the terminal shape, but switching back
    # would show the second cache sample. Never silently substitute the terminal.
    co = D.garment_co(C, g)
    cache = root / 'drape.pc2'
    D.write_pc2(str(cache), np.stack([co - .1, co - .05, co]))
    D.attach_cache(C, g, str(cache), 3)
    C.scene.frame_set(2)
    switch('READY', 100.)
    bend(14.)
    assert FS.is_ready(g) and not any(m.type == 'MESH_CACHE' for m in g.modifiers)
    scene_path = str(root / 'roundtrip.blend')
    assert bpy.ops.wm.save_as_mainfile(filepath=scene_path, copy=True) == {'FINISHED'}
    assert bpy.ops.wm.open_mainfile(filepath=scene_path, use_scripts=False) == {'FINISHED'}
    g = D.garment(store.get(C)[0])
    switch('FITTED', 250.)
    switch('READY', 100.)
    switch('FITTED', 250.)
    index = RR.open_result(g['ac9_job']).index
    start = FS.capture(C, index['flat'], index['F'], [name], D.shown_shape(C, g))
    np.testing.assert_allclose(start[:, 2], .1, atol=.000001)
    old_mesh, job = g.data, g['ac9_job']
    uv = old_mesh.uv_layers['UVMap'].data[0]
    saved = uv.uv.copy()
    uv.uv.x += .015
    try:
        bend(23.)
    except ValueError:
        assert g.data == old_mesh and g['ac9_job'] == job
    else:
        raise AssertionError('changed material correspondence accepted')
    uv.uv = saved
    old_mesh[FS._STAMP] = 'broken'
    try:
        bend(25.)
    except ValueError:
        assert g.data == old_mesh and g['ac9_job'] == job
    else:
        raise AssertionError('invalid snapshot was discarded')


with tempfile.TemporaryDirectory() as tmp:
    test(Path(tmp))
print('Zhilan two-state remesh passed', package)

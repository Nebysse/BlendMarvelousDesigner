# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender -b --factory-startup --offline-mode --python-exit-code 1 --python tests/fit_panels.py"""
from importlib import import_module
from pathlib import Path
import sys

import bpy
import numpy as np

if hasattr(bpy.types.Scene, 'zhilan'):
    package = bpy.context.scene.zhilan.__class__.__module__.rsplit('.', 1)[0]
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    package = 'zhilan'
    import_module(package).register()

store = import_module(package + '.store')
S = import_module(package + '.core.spec')
P = import_module(package + '.core.precision')
D = import_module(package + '.dress')
FS = import_module(package + '.operators.fit_state')
CB = import_module(package + '.garment.control_basis')
PV = import_module(package + '.views.placed_view')
read = import_module(package + '.garment.fit_panels').read
C = bpy.context


def rejected(**kwargs):
    try:
        read(C, **kwargs)
    except ValueError:
        return
    raise AssertionError(f'Unexpectedly accepted {kwargs!r}')


def test():
    rejected()
    sp = S.new_spec('Two panels')
    names = ['Back', 'Front']
    for i, name in enumerate(names):
        P.add_shape(sp, 'RECT', (i * 160, 0), 100, 120, name=name)
    store.write(C, sp)
    coll = PV._collection(C)
    xy = np.array([edge['pts'][0] for edge in sp['pieces'][0]['edges']], float)
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    flat = np.vstack((xy, xy + [160., 0.]))
    start = np.column_stack((flat, np.full(8, 150.)))
    result = start.copy()
    result[:, 2] += np.arange(8) * 10.
    for i, name in enumerate(names):
        s = slice(i * 4, i * 4 + 4)
        origin = start[s].mean(axis=0)
        me = PV._mesh(name, flat[s], faces, start[s], origin)
        ob = bpy.data.objects.new('Renamed', me)
        coll.objects.link(ob)
        ob.location = origin * .001
        C.view_layer.update()
        PV._tag(ob, sp, name, flat[s])
        if not i:
            PV.write_local_result(ob, result[s] * .001)
    C.view_layer.update()
    rejected()
    rejected(selected=[])
    rejected(selected=['Front'])
    rejected(selected=['Missing'])
    assert set(read(C, reference=True)) == set(names)
    panels = read(C, selected=['Back'])
    assert set(panels) == set(names)
    np.testing.assert_allclose(panels['Back'][2], result[:4] * .001, atol=1e-7)
    PV.write_local_result(ob, result[4:] * .001)
    C.view_layer.update()
    np.testing.assert_allclose(read(C)['Front'][2], result[4:] * .001, atol=1e-7)

    f = np.vstack((faces, faces + 4))[[0, 2, 1, 3]]
    g = D.garment_object(C, D.garment_name(sp), flat, f, [0, 1, 0, 1], result, names)
    g.name = 'Retained frame'
    g.location.x = .3
    g.modifiers.new('Preview', 'SOLIDIFY')
    FS.attach(g, start * .001)
    C.view_layer.update()
    rejected()
    CB.adopt(C, g, ['Front'])
    rejected()
    assert set(read(C, selected=['Front'])) == set(names)
    CB.adopt(C, g)
    panels = read(C)
    for i, name in enumerate(names):
        s = slice(i * 4, i * 4 + 4)
        x, t, w = panels[name]
        np.testing.assert_allclose(x, flat[s], atol=1e-4)
        np.testing.assert_array_equal(t, faces)
        np.testing.assert_allclose(w, result[s] * .001 + [.3, 0., 0.], atol=1e-7)
    FS._show_ready(C, g, False)
    rejected()
    assert set(read(C, reference=True)) == set(names)
    FS._show_fitted(g)
    uv = g.data.uv_layers['UVMap'].uv[0]
    previous = uv.vector[0]
    uv.vector[0] += .1
    rejected()
    uv.vector[0] = previous
    read(C)
    g.data.attributes['ac9_piece'].data[0].value = 1
    rejected(reference=True)


test()
print('fit_panels OK')

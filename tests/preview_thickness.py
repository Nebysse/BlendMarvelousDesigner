# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender integration test, run with --background --python-exit-code 1."""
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

dress = import_module(package + '.dress')
placed = import_module(package + '.views.placed_view')
preview = import_module(package + '.views.thickness_preview')
precision = import_module(package + '.core.precision')
spec = import_module(package + '.core.spec')
store = import_module(package + '.store')

context = bpy.context
scene = context.scene
props = scene.zhilan


def triangle(name, collection):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(0, 0, 0), (.1, 0, 0), (0, .1, 0)], [], [(0, 1, 2)])
    ob = bpy.data.objects.new(name, mesh)
    collection.objects.link(ob)
    return ob


def shell(ob, mm, side):
    modifiers = [m for m in ob.modifiers if m.type == 'SOLIDIFY']
    assert len(modifiers) == 1 and modifiers[0].name == dress.THICK_MOD
    mod = modifiers[0]
    assert mod.show_viewport and mod.use_rim and not mod.use_even_offset
    np.testing.assert_allclose([mod.thickness * 1000., mod.offset], [mm, side], atol=1e-6)
    return mod


def check_export():
    assert not props.thickness_preview
    panel = triangle('Shirt', scene.collection)
    panel['paper_id'], panel['first_index'] = 'Shirt', 0
    body = triangle('Body', scene.collection)
    body['paper_id'] = 'unrelated'
    assert preview.exported_pieces(scene) == [panel]
    props.show_thickness = False
    props.thickness_preview = True
    shell(panel, 1.2, -1)
    props.thickness_side = 'CENTER'
    props.thickness_preview_mm = 2.
    shell(panel, 2., 0)
    evaluated = panel.evaluated_get(context.evaluated_depsgraph_get()).data
    z = [v.co.z for v in evaluated.vertices]
    np.testing.assert_allclose([min(z), max(z)], [-.001, .001], atol=1.e-7)
    assert len(z) == 6 and len(evaluated.polygons) == 5 and len(panel.data.vertices) == 3
    assert not body.modifiers
    props.thickness_preview = False
    assert not panel.modifiers
    manual = panel.modifiers.new('My shell', 'SOLIDIFY')
    props.thickness_preview = True
    assert list(panel.modifiers) == [manual]
    props.thickness_preview = False
    assert list(panel.modifiers) == [manual]
    panel.modifiers.remove(manual)
    return panel


def check_wardrobe(panel):
    parts = import_module(package + '.operators.parts')
    root = bpy.data.collections.new('Costumes')
    layer = bpy.data.collections.new('Old')
    scene.collection.children.link(root)
    root.children.link(layer)
    cuff = triangle('Cuff', layer)
    trim = bpy.data.objects.new('Trim', bpy.data.curves.new('Hem', 'CURVE'))
    layer.objects.link(trim)
    root.objects.link(panel)  # exported piece must only appear once
    context.view_layer.update()
    assert parts.document(context).objects == {'Shirt': panel}
    scene['zhilan_wardrobe'] = root
    doc = parts.document(context)
    assert doc.objects == {'Shirt': panel, 'Cuff': cuff, 'Trim': trim}
    props.thickness_preview = True
    assert not cuff.modifiers and not trim.modifiers
    props.thickness_preview = False
    doc.set_hidden(context, {'Trim'})
    assert trim.hide_get() and not trim.hide_render and not cuff.hide_get()
    other = scene.view_layers.new('New')
    other.layer_collection.children[root.name].children[layer.name].exclude = True
    other.update()
    first = context.window.view_layer
    context.window.view_layer = other
    assert parts.document(context).available == {'Shirt'}
    context.window.view_layer = first
    assert parts.document(context).hidden == {'Trim'}
    scene.collection.children.unlink(root)
    assert parts.document(context).objects == {'Shirt': panel}
    del scene['zhilan_wardrobe']


def check_document(export):
    sp = spec.new_spec('Preview')
    names = [precision.add_shape(sp, 'RECT', (i * 150, 0), 100, 100, name=n)
             for i, n in enumerate(['A', 'B', 'C'])]
    sp['fabrics'][0]['thickness_mm'] = .4
    sp['fabrics'].append(dict(sp['fabrics'][0], id='flat', thickness_mm=0.))
    sp['pieces'][1]['fabric_id'] = 'flat'
    sp['pieces'][2]['thickness'] = False
    store.write(context, sp)
    text = store.text(context)
    original = text.as_string()
    collection = bpy.data.collections.new(placed.COLL_NAME)
    scene.collection.children.link(collection)
    panels = [triangle(n, collection) for n in names]
    for ob, name in zip(panels, names):
        ob[placed.PROP] = name
        ob['ac9_placed_spec'] = text
    context.view_layer.update()
    props.thickness_preview = True
    props.thickness_side = 'OUTSIDE'
    assert not export.modifiers  # a document takes precedence over loose export meshes
    shell(panels[0], 2., 1)
    shell(panels[1], 2., 1)
    assert not panels[2].modifiers
    coords = np.asarray([(x + 150 * k, y, 0.) for k in range(3)
                         for x, y in [(0., 0.), (100., 0.), (0., 100.)]])
    faces = np.arange(9).reshape(3, 3)
    ob = dress.garment_object(context, dress.garment_name(sp), coords[:, :2], faces,
                              np.arange(3), coords, names)
    context.view_layer.update()
    shell(ob, 2., 1)
    weights = ob.vertex_groups[dress.THICK_VG]
    assert [weights.weight(i) for i in range(9)] == [1.] * 6 + [0.] * 3
    np.testing.assert_allclose(dress.shown_shape(context, ob), coords, atol=1e-4)
    props.thickness_preview = False
    assert not props.show_thickness and not ob.modifiers.get(dress.THICK_MOD)
    assert all(not panel.modifiers for panel in panels)
    props.show_thickness = True
    shell(panels[0], .4, 1)
    assert not panels[1].modifiers and not panels[2].modifiers
    shell(ob, .4, 1).show_viewport = False
    props.thickness_preview = True
    shell(ob, 2., 1)
    props.thickness_preview = False
    assert not ob.modifiers[dress.THICK_MOD].show_viewport
    props.show_thickness = False
    for mesh in [panels[0], ob]:
        mesh.modifiers.new('Manual', 'SOLIDIFY')
    props.thickness_preview = True
    for mesh in [panels[0], ob]:
        assert [m.name for m in mesh.modifiers if m.type == 'SOLIDIFY'] == ['Manual']
    props.thickness_preview = False
    assert text.as_string() == original


export = check_export()
check_wardrobe(export)
check_document(export)
print("Zhilan thickness preview passed", package)

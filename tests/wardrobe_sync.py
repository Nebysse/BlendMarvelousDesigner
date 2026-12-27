# SPDX-License-Identifier: GPL-3.0-or-later
"""Blender -b --factory-startup --python-exit-code 1 --python tests/wardrobe_sync.py."""
from importlib import import_module
from pathlib import Path
import sys
from unittest.mock import patch

import bpy
import numpy as np

if hasattr(bpy.types.Scene, 'zhilan'):
    package = bpy.context.scene.zhilan.__class__.__module__.rsplit('.', 1)[0]
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    package = 'zhilan'
    import_module(package).register()

C = bpy.context
store = import_module(package + '.store')
spec = import_module(package + '.core.spec')
precision = import_module(package + '.core.precision')
draft = import_module(package + '.core.draft')
pattern = import_module(package + '.views.pattern_view')
buffers = import_module(package + '.garment.mesh_buffers')
fit = import_module(package + '.garment.fit_panels')
wardrobe = import_module(package + '.garment.wardrobe_sync')


def panel(collection, name, result, first):
    xy, faces, xyz = result
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(xyz.tolist(), [], faces.tolist())
    ob = bpy.data.objects.new(name, mesh)
    collection.objects.link(ob)
    ob['paper_id'] = name
    ob['first_index'], ob['last_index_exclusive'] = first, first + len(xy)
    return ob


def print_uv(xy, faces, slots):
    # Both faces share an edge on the cloth but use different print islands.
    return (xy[faces.ravel()] / 25. - (2., 1.) + np.repeat(slots, 3)[:, None] * (6., -3.)).astype('f')


def test():
    sp = spec.new_spec('Wardrobe')
    results = {}
    for i, name in enumerate(('Front', 'Back')):
        precision.add_shape(sp, 'RECT', (50 + i * 150, 50), 100, 100, name=name)
        xy = np.array([e['pts'][0] for e in sp['pieces'][-1]['edges']], float)
        xyz = np.column_stack((xy * .001, np.full(4, .1 * i)))
        results[name] = xy, np.array([(0, 1, 2), (0, 2, 3)]), xyz
    store.write(C, sp)
    pattern.rebuild(C, *store.get(C))
    scene = bpy.data.scenes.new('Wardrobe')
    root = bpy.data.collections.new('Costumes')
    scene.collection.children.link(root)
    scene['zhilan_wardrobe'] = root
    scene['zhilan_design_scene'] = C.scene
    scene['zhilan_design_layer'] = scene.view_layers[0].name
    front = panel(root, 'Front', results['Front'], 0)
    back = panel(root, 'Back', results['Back'], 4)
    other = panel(scene.collection, 'Front', results['Front'], 0)
    untouched = buffers.coordinates(other.data)
    scene.view_layers[0].update()

    xy, faces, xyz = results['Front']
    materials = [bpy.data.materials.new(name) for name in ('Print', 'Border')]
    for material in materials:
        front.data.materials.append(material)
    texture = materials[0].node_tree.nodes.new('ShaderNodeTexImage')
    image = texture.image = bpy.data.images.new('Motif', 2, 2)
    front.data.polygons[1].material_index = 1
    front.data.polygons[1].use_smooth = True
    for name, uv in [('Fabric', xy[faces.ravel()] / 100.), ('Motif', print_uv(xy, faces, [0, 1]))]:
        layer = front.data.uv_layers.new(name=name)
        layer.uv.foreach_set('vector', uv.astype('f').ravel())
    front.data.uv_layers.active_index = 1
    front.data.uv_layers[0].active_render = True
    shell = front.modifiers.new('Zhilan_Thickness', 'SOLIDIFY')
    front.shape_key_add(name='Basis')
    correction = front.shape_key_add(name='Ease', from_mix=False)
    correction.value = .75
    for point, x in zip(correction.data, xy[:, 0]):
        point.co.z += x * .00005

    def check(cloth, slots, *, exact=False):
        _, triangles, world = results['Front']
        mesh = front.data
        np.testing.assert_allclose(buffers.coordinates(mesh), world, atol=1e-7)
        np.testing.assert_array_equal(buffers.corners(mesh), triangles.ravel())
        assert list(mesh.materials) == materials and texture.image == image
        assert [f.material_index for f in mesh.polygons] == slots
        assert [f.use_smooth for f in mesh.polygons] == list(map(bool, slots))
        assert front.modifiers.get(shell.name) == shell
        assert mesh.uv_layers.active.name == 'Motif' and mesh.uv_layers['Fabric'].active_render
        np.testing.assert_allclose(buffers.uv_values(mesh, mesh.uv_layers['Fabric']),
                                   cloth[triangles.ravel()].ravel() / 100., atol=1e-6)
        np.testing.assert_allclose(buffers.uv_values(mesh, mesh.uv_layers['Motif']),
                                   print_uv(cloth, triangles, slots).ravel(), rtol=0, atol=0 if exact else 1e-6)
        basis, ease = mesh.shape_keys.key_blocks
        assert ease.name == 'Ease' and ease.relative_key == basis and ease.value == .75
        np.testing.assert_allclose([v.co for v in basis.data], world, atol=1e-7)
        expected = world.copy()
        expected[:, 2] += cloth[:, 0] * .00005
        np.testing.assert_allclose([v.co for v in ease.data], expected, atol=1e-7)
        np.testing.assert_array_equal(buffers.coordinates(other.data), untouched)
        np.testing.assert_allclose(buffers.coordinates(back.data), results['Back'][2], atol=1e-7)

    with patch.object(fit, 'read', return_value=results):
        wardrobe.bind(C)
        check(xy, [0, 1], exact=True)
        results['Front'] = xy, faces, xyz + (.01, .03, .08)
        original = buffers.coordinates(back.data)
        results['Back'][2][:, 2] += .12
        wardrobe.sync(C, selected={'Front'})
        np.testing.assert_array_equal(buffers.coordinates(back.data), original)
        np.testing.assert_allclose(buffers.coordinates(front.data), results['Front'][2], atol=1e-7)
        wardrobe.sync(C)
        check(xy, [0, 1], exact=True)

        # Shorten an edge without changing vertex or triangle counts.
        draft.move_corners(sp, 'Front', {1: (-12.5, 0.)})
        rotation, shift = draft.transform_piece(sp, 'Front', deg=90., shift=(20., 120.), spin=True)
        store.write(C, sp)
        pattern.rebuild(C, *store.get(C))
        cut = xy.copy()
        cut[1, 0] -= 12.5
        results['Front'] = cut @ rotation.T + shift, faces, xyz + (.01, .02, .15)
        wardrobe.sync(C)
        check(cut, [0, 1])

        # Retriangulate. The new centre vertex is on the UV seam.
        cloth = np.vstack((cut, [50., 50.]))
        split = np.array([(0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)])
        world = np.vstack((xyz, [.05, .05, .02])) + (.02, .04, .12)
        results['Front'] = cloth @ rotation.T + shift, split, world
        for _ in range(2):  # A repeated sync must not apply the correction twice.
            wardrobe.sync(C)
            check(cloth, [0, 0, 1, 1])
        assert front['last_index_exclusive'] == back['first_index'] == 5
        assert back['last_index_exclusive'] == 9

        # An artist moving the print should supersede the cached original.
        for uv in front.data.uv_layers['Motif'].uv:
            uv.vector.x += .25
        results['Front'] = cut @ rotation.T + shift, faces, xyz + .25
        wardrobe.sync(C)
        results['Front'] = cloth @ rotation.T + shift, split, world
        wardrobe.sync(C)
        edited = buffers.uv_values(front.data, front.data.uv_layers['Motif']).reshape(-1, 2)
        np.testing.assert_allclose(edited, print_uv(cloth, split, [0, 0, 1, 1]) + (.25, 0.), atol=1e-6)

        # A bad second panel must not publish even the valid first panel.
        saved = front.data, back.data
        mesh_count = len(bpy.data.meshes)
        results['Front'] = cut @ rotation.T + shift, faces, xyz + .25

        def reject():
            with np.testing.assert_raises(ValueError):
                wardrobe.sync(C)
            assert saved == (front.data, back.data)
            assert len(bpy.data.meshes) == mesh_count
            np.testing.assert_allclose(buffers.coordinates(front.data), world, atol=1e-7)

        owner = store.text(C)
        C.scene.zhilan.spec_text = owner.copy()
        reject()
        C.scene.zhilan.spec_text = owner
        for invalid in ('Front', 'Missing'):
            back['paper_id'] = invalid
            reject()
        back['paper_id'] = 'Back'
        results['Back'][2][0, 2] = np.nan  # Fail after staging the new front mesh.
        reject()


test()
print('Zhilan wardrobe sync passed', package)

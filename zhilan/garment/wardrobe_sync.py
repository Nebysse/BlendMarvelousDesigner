# SPDX-License-Identifier: GPL-3.0-or-later
"""Keep the dressed wardrobe objects and their authored surface, replace only the solved cloth."""
import hashlib
import json

import bpy
from mathutils.bvhtree import BVHTree
import numpy as np

from .. import store
from ..core import material_frame as MF, shape_source
from . import fit_panels, mesh_buffers as MB

_OWNER = 'zhilan_design_text'
_FLAT = '.zhilan_cloth_xy'
_STAMP = 'zhilan_cloth_map'
_SOURCE = 'zhilan_print_source'
_UV_STAMP = 'zhilan_print_stamp'
STATUS = 'zhilan_wardrobe_status'
PENDING = 'zhilan_wardrobe_dirty'
LAST = 'zhilan_wardrobe_last_pieces'


def wardrobe(scene):
    return next((s for s in bpy.data.scenes if s.get('zhilan_design_scene') == scene), None)


def _targets(context, panels):
    links = [s for s in bpy.data.scenes if s.get('zhilan_design_scene') == context.scene]
    if len(links) != 1 or not links[0].is_editable:
        raise ValueError('请关联唯一的可编辑衣橱场景')
    ward = links[0]
    if _OWNER in ward and ward.get(_OWNER) != store.text(context):
        raise ValueError('衣橱关联的是另一份纸样')
    root = ward.get('zhilan_wardrobe')
    layer = ward.view_layers.get(ward.get('zhilan_design_layer', ''))
    if not layer or not isinstance(root, bpy.types.Collection):
        raise ValueError('找不到衣橱集合或对应的视图层')
    result = {}
    for ob in root.all_objects:
        name = ob.get('paper_id')
        if not name or layer.objects.get(ob.name) != ob:
            continue
        if name in result:
            raise ValueError(f'衣橱中有重复的裁片编号 {name}')
        if (ob.type != 'MESH' or not ob.is_editable or not ob.data.is_editable or ob.data.is_editmode
                or ob.data.users - int(ob.data.use_fake_user) != 1):
            raise ValueError(f'{name} 需要独立且可编辑的衣橱网格')
        result[name] = ob
    if result.keys() != panels.keys():
        diff = sorted(result.keys() ^ panels.keys())
        raise ValueError('衣橱与纸样的裁片编号不匹配 · ' + ', '.join(diff[:3]))
    return ward, result


def _cloth(pc, xy):
    # Remove the pattern editor's rigid layout transform. Moving paper on the
    # board must not slide a print over the cloth.
    frame = MF.frame(pc)
    if frame:
        xy = (xy - np.asarray(frame['t'])) @ np.asarray(frame['R'])
    return np.ascontiguousarray(xy, np.float32)


def _stamp(me, xy):
    h = hashlib.blake2b(digest_size=16)
    h.update(MB.corners(me))
    h.update(xy)
    return h.hexdigest()


def _write_flat(me, xy):
    a = me.attributes.new(name=_FLAT, type='FLOAT2', domain='POINT')
    a.data.foreach_set('vector', xy.ravel())
    me[_STAMP] = _stamp(me, xy)


def _flat(me):
    a = me.attributes.get(_FLAT)
    if (a is None or a.domain != 'POINT' or a.data_type != 'FLOAT2'
            or len(me.loops) != 3 * len(me.polygons)):
        raise ValueError(f'{me.name} 缺少原始净样坐标')
    xy = np.empty((len(me.vertices), 2), np.float32)
    a.data.foreach_get('vector', xy.ravel())
    if not np.isfinite(xy).all() or _stamp(me, xy) != me.get(_STAMP):
        raise ValueError(f'{me.name} 的衣橱网格拓扑或净样坐标已改变')
    return xy


def bind(context):
    """Capture the original material coordinates once, while both meshes correspond."""
    panels = fit_panels.read(context, reference=True)
    ward, objects = _targets(context, panels)
    if _OWNER in ward:
        for ob in objects.values():
            _flat(ob.data)
        return
    by_name = {pc['name']: pc for pc in store.get(context)[0]['pieces']}
    coords = {}
    for n, (flat, faces, _) in panels.items():
        me = objects[n].data
        if (_FLAT in me.attributes or _STAMP in me or len(me.vertices) != len(flat)
                or len(me.polygons) != len(faces) or not np.array_equal(MB.corners(me), faces.ravel())):
            raise ValueError(f'{n} 的原网格与纸样不对应，请从改版前的工程建立关联')
        coords[me] = _cloth(by_name[n], flat)
    try:
        for me, xy in coords.items():
            _write_flat(me, xy)
        ward[_OWNER] = store.text(context)
    except Exception:
        for me in coords:
            if _FLAT in me.attributes:
                me.attributes.remove(me.attributes[_FLAT])
            me.pop(_STAMP, None)
        raise


def before_change(context):
    """Older linked files need a reference before the first edit or simulation."""
    ward = wardrobe(context.scene)
    if ward and _OWNER not in ward:
        try:
            bind(context)
        except Exception as exc:
            context.scene[STATUS] = f'衣橱未关联 · {exc}'


class _Surface:
    """Sample in material space. Corners can carry different UVs at a shared vertex."""
    def __init__(self, me, xy):
        self.xy = np.asarray(xy, float)
        self.faces = MB.corners(me).reshape(-1, 3)
        self.bvh = BVHTree.FromPolygons(np.column_stack((xy, np.zeros(len(xy)))).tolist(),
                                       self.faces.tolist(), all_triangles=True)

    def nearest(self, points):
        return np.array([self.bvh.find_nearest((x, y, 0.))[2] for x, y in points], np.intp)

    def sample(self, points, towards=None):
        # Pick a side of an existing UV seam using a point just inside the
        # destination triangle. Evaluate at the actual corner, without wrapping.
        query = points if towards is None else points + (towards - points) * .001
        f = self.nearest(query)
        a, b, c = self.xy[self.faces[f].T]
        x, y, p = b - a, c - a, points - a

        def cross(u, v):
            return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]

        det = cross(x, y)
        if (np.abs(det) < 1e-10).any():
            raise ValueError('原始净样坐标含退化三角形')
        v, w = cross(p, y) / det, cross(x, p) / det
        weights = np.column_stack((1. - v - w, v, w))
        if towards is None:
            # Never amplify a corrective shape outside the former outline.
            weights = np.maximum(weights, 0.)
            weights /= weights.sum(axis=1, keepdims=True)
        return f, weights


def _uv_stamp(me):
    h = hashlib.blake2b(digest_size=16)
    for uv in me.uv_layers:
        h.update(uv.name.encode())
        h.update(MB.uv_values(me, uv))
    return h.hexdigest()


def _prints(old, new, surface, corners, centers):
    if not old.uv_layers:
        return
    # Keep a single source for repeated remeshing, so resizing and restoring
    # a panel does not repeatedly resample the print. A UV edit starts anew.
    src = old.get(_SOURCE)
    if src and old.get(_UV_STAMP) == _uv_stamp(old):
        surface = _Surface(src, _flat(src))
    else:
        src = old
    f, weights = surface.sample(corners, np.repeat(centers, 3, axis=0))
    for layer in old.uv_layers:
        uv = MB.uv_values(src, src.uv_layers[layer.name]).reshape(-1, 3, 2)
        values = np.einsum('ij,ijk->ik', weights, uv[f]).astype(np.float32)
        if not np.isfinite(values).all():
            raise ValueError(f'{layer.name} 印花坐标无效')
        dest = new.uv_layers.new(name=layer.name, do_init=False)
        dest.uv.foreach_set('vector', values.ravel())
    new.uv_layers.active_index = old.uv_layers.active_index
    for layer in old.uv_layers:
        if layer.active_render:
            new.uv_layers[layer.name].active_render = True
        if layer.active_clone:
            new.uv_layers[layer.name].active_clone = True
    new[_SOURCE] = src
    new[_UV_STAMP] = _uv_stamp(new)


def _key_co(block):
    co = np.empty((len(block.data), 3), np.float32)
    block.data.foreach_get('co', co.ravel())
    return co


def _set_key(block, co):
    block.data.foreach_set('co', np.ascontiguousarray(co, np.float32).ravel())


def _reshape(me, xyz):
    if me.shape_keys:
        blocks = me.shape_keys.key_blocks
        delta = xyz.astype(float) - _key_co(blocks[0])
        for block in blocks:
            _set_key(block, _key_co(block) + delta)
    MB.set_coordinates(me, xyz)
    me.update()


def _remesh(ob, new, surface, xy, faces, xyz):
    old = ob.data
    keys = old.shape_keys
    if keys and (not keys.use_relative or keys.animation_data):
        raise ValueError(f'{ob.name} 含动画或绝对形态键，无法安全重划')
    if ob.vertex_groups or old.has_custom_normals:
        raise ValueError(f'{ob.name} 有权重或自定义法线，请保留原始网格拓扑')
    unsupported = [a.name for a in old.attributes if not a.is_internal and not a.is_required
                   and a.name not in old.uv_layers and a.name not in (_FLAT, 'material_index', 'sharp_face')]
    if unsupported:
        raise ValueError(f'{ob.name} 有无法转移的自定义属性 {unsupported[0]}')
    new.from_pydata(xyz.tolist(), [], faces.tolist())
    _write_flat(new, xy)
    for mat in old.materials:
        new.materials.append(mat)
    triangles = xy[faces].astype(float)
    centers = triangles.mean(axis=1)
    indices = surface.nearest(centers)
    for field, dtype in [('material_index', np.intc), ('use_smooth', bool)]:
        values = np.empty(len(old.polygons), dtype=dtype)
        old.polygons.foreach_get(field, values)
        new.polygons.foreach_set(field, values[indices])
    _prints(old, new, surface, triangles.reshape(-1, 2), centers)
    if keys:
        f, weights = surface.sample(xy)
        temp = bpy.data.objects.new('.zhilan_shape_transfer', new)
        try:
            base = _key_co(keys.key_blocks[0])
            for block in keys.key_blocks:
                dst = temp.shape_key_add(name=block.name, from_mix=False)
                offsets = (_key_co(block) - base)[surface.faces[f]]
                _set_key(dst, xyz + np.einsum('ij,ijk->ik', weights, offsets))
                dst.slider_min, dst.slider_max = block.slider_min, block.slider_max
                dst.interpolation, dst.mute, dst.value = block.interpolation, block.mute, block.value
            for block in keys.key_blocks:
                new.shape_keys.key_blocks[block.name].relative_key = new.shape_keys.key_blocks[block.relative_key.name]
        finally:
            bpy.data.objects.remove(temp)
    new.update()

def sync(context, *, selected=None):
    """Stage all changes first. A local run publishes only the panels it actually solved."""
    if context.scene.zhilan.sync_pending or context.scene.get(PENDING):
        raise ValueError('版型尚未更新到三维，请先重新模拟')
    panels = fit_panels.read(context) if selected is None else fit_panels.read(context, selected=selected)
    ward, objects = _targets(context, panels)
    if ward.get(_OWNER) != store.text(context) or not store.text(context):
        raise ValueError('请先在改版前的工程中关联衣橱')
    names = set(panels) if selected is None else set(selected)
    if not names or not names.issubset(panels):
        raise ValueError('本次模拟没有对应的衣橱裁片')
    pieces = {pc['name']: pc for pc in store.get(context)[0]['pieces']}
    staged, changes, applied, ranges = [], [], [], []
    offset = 0
    try:
        for n, (flat, faces, world) in panels.items():
            ob = objects[n]
            old = ob.data
            count = len(flat) if n in names else len(old.vertices)
            if 'first_index' in ob and 'last_index_exclusive' in ob:
                ranges.append((ob, ob['first_index'], ob['last_index_exclusive'], offset, offset + count))
            offset += count
            if n not in names:
                continue
            previous = _flat(old)
            xy = _cloth(pieces[n], flat)
            inv = np.asarray(ob.matrix_world.inverted())
            xyz = np.ascontiguousarray(world @ inv[:3, :3].T + inv[:3, 3], np.float32)
            if not np.isfinite(xyz).all() or not np.isfinite(xy).all():
                raise ValueError(f'{n} 含无效坐标')
            if (shape_source.same_layout(previous, xy, atol=shape_source.CARRY_ATOL)
                    and np.array_equal(MB.corners(old), faces.ravel())):
                changes.append((ob, old, None, xyz, MB.coordinates(old)))
            else:
                new = bpy.data.meshes.new(old.name)
                staged.append(new)
                _remesh(ob, new, _Surface(old, previous), xy, faces, xyz)
                changes.append((ob, old, new, None, None))

        for ob, old, new, xyz, backup in changes:
            applied.append((ob, old, new, backup))
            if new is None:
                _reshape(old, xyz)
            else:
                ob.data = new
        for ob, _, _, start, end in ranges:
            ob['first_index'], ob['last_index_exclusive'] = start, end
    except Exception:
        for ob, old, new, backup in reversed(applied):
            if new is None:
                _reshape(old, backup)
            else:
                ob.data = old
        if applied:
            for ob, start, end, _, _ in ranges:
                ob['first_index'], ob['last_index_exclusive'] = start, end
        for me in staged:
            if not me.users:
                bpy.data.meshes.remove(me)
        raise
    for _, old, new, _ in applied:
        if new and not old.users:
            bpy.data.meshes.remove(old)
        elif new and new.get(_SOURCE) == old and _SOURCE in old:
            # A user-edited UV map supersedes the previous print reference.
            previous = old[_SOURCE]
            del old[_SOURCE]
            if previous and not previous.users:
                bpy.data.meshes.remove(previous)
    message = f'衣橱已更新 {len(changes)} 片'
    if staged:
        message += f' · 重划 {len(staged)} 片'
    context.scene[STATUS] = message
    return message


def after_simulation(context, operator):
    """A wardrobe error must never invalidate a successful solver result."""
    scene = context.scene
    if not wardrobe(scene):
        return
    scene.pop(PENDING, None)
    selected = getattr(operator, 'local', None)
    if selected:
        scene[LAST] = json.dumps(list(selected), ensure_ascii=False)
    else:
        scene.pop(LAST, None)
    if not scene.zhilan.wardrobe_auto_sync:
        scene[STATUS] = '自动同步已关 · 衣橱未更新'
        return
    try:
        sync(context, selected=selected)
    except Exception as exc:
        scene[STATUS] = f'衣橱未更新 · {exc}'
        operator.report({'WARNING'}, scene[STATUS])

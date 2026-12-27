# SPDX-License-Identifier: GPL-3.0-or-later
"""Reversible local simulations. The live panel owns exactly one inactive mesh."""
import json

import bpy
import numpy as np

from . import mesh_buffers as MB
from ..views import placed_view as PV


def state(spec):
    """Cheap sidebar poll. Validate the whole batch only when switching."""
    if spec is None:
        return None
    for ob in PV.objects(spec).values():
        if PV.LOCAL_INPUT in ob.data:
            return 'FITTED'
        if PV.LOCAL_FITTED in ob.data:
            return 'READY'
    return None


def _other(ob, key):
    name = ob[PV.PROP]
    me = ob.data
    peer = me.get(key)
    rec = json.loads(me.get(PV.LOCAL_RECORD, 'null'))
    if (not isinstance(peer, bpy.types.Mesh) or peer == me or peer.shape_keys or me.shape_keys
            or PV.LOCAL_INPUT in peer or PV.LOCAL_FITTED in peer
            or not isinstance(rec, dict) or rec.get('piece') != name
            or not isinstance(rec.get('props'), dict) or set(rec['props']).difference(PV.KEEP_OB_PROPS)
            or PV.from_sim(rec['props']) != (key == PV.LOCAL_FITTED)
            or np.shape(rec.get('matrix')) != (16,) or not np.isfinite(rec['matrix']).all()):
        raise ValueError(f'{name} 的初始摆放与成衣记录不匹配')
    n = len(me.vertices)
    if (not n or len(peer.vertices) != n or not np.array_equal(MB.corners(me), MB.corners(peer))
            or not np.array_equal(MB.sizes(me), MB.sizes(peer))):
        raise ValueError(f'{name} 的两种形状拓扑不一致，请先撤销网格修改')
    flats = []
    for mesh in (me, peer):
        attr = mesh.attributes.get(PV.FLAT_ATTR)
        if (attr is None or attr.domain != 'POINT' or attr.data_type != 'FLOAT2' or len(attr.data) != n
                or not np.isfinite(MB.coordinates(mesh)).all()):
            raise ValueError(f'{name} 缺少有效的裁片坐标')
        flat = np.empty(2 * n, np.float32)
        attr.data.foreach_get('vector', flat)
        flats.append(flat)
    if not np.isfinite(flats[0]).all() or not np.array_equal(*flats):
        raise ValueError(f'{name} 的两种形状与纸样坐标不一致')
    return peer, rec


def _swap(ob, current, saved, key, other, record, reverse):
    # Transfer ownership, do not form a pair of cyclic Mesh ID references.
    ob.data = other
    current.pop(key)
    current.pop(PV.LOCAL_RECORD)
    other[reverse] = current
    other[PV.LOCAL_RECORD] = json.dumps(saved)
    PV.put_shape(ob, other, record)


def switch(spec, target):
    key, reverse = PV.LOCAL_INPUT, PV.LOCAL_FITTED
    if target == 'FITTED':
        key, reverse = reverse, key
    batch = []
    for ob in dict.fromkeys(PV.objects(spec).values()):
        me = ob.data
        if key not in me:
            if reverse not in me and PV.from_sim(ob):
                raise ValueError(f'{ob[PV.PROP]} 没有保存模拟前的摆放')
            continue
        other, rec = _other(ob, key)
        if (not ob.is_editable or PV.from_sim(ob) != (key == PV.LOCAL_INPUT)
                or any(not m.is_editable or m.is_editmode or m.users - int(m.use_fake_user) != 1
                       for m in (me, other))):
            raise ValueError(f'{ob[PV.PROP]} 请先退出网格编辑并确认裁片没有被其他物体共用')
        batch.append((ob, me, PV.shape_record(ob), other, rec))
    if not batch:
        raise ValueError('没有可切换的模拟记录')
    applied = []
    try:
        for ob, me, saved, other, rec in batch:
            applied.append((ob, me, saved, other, rec))
            _swap(ob, me, saved, key, other, rec, reverse)
    except Exception:
        for ob, me, saved, other, rec in reversed(applied):
            other.pop(reverse, None)
            other.pop(PV.LOCAL_RECORD, None)
            me[key] = other
            me[PV.LOCAL_RECORD] = json.dumps(rec)
            PV.put_shape(ob, me, saved)
        raise


def carry(ob, candidate, name, flat, triangles):
    """Map both surfaces onto the exact same material mesh after a 2D edit."""
    for key in (PV.LOCAL_INPUT, PV.LOCAL_FITTED):
        if key not in ob.data:
            continue
        other, rec = _other(ob, key)
        rec['piece'] = name
        rec['props'][PV.NV_PROP] = len(flat)
        rec['props'][PV.KEY_PROP] = PV.layout_key(flat)
        mapped = PV._remesh_material(other, flat, triangles, extend=True)
        mapped['ac9_material_frame'] = candidate['ac9_material_frame']
        candidate[key] = mapped
        candidate[PV.LOCAL_RECORD] = json.dumps(rec)
        return mapped


def initial(spec, flat, triangles, names, shown):
    """A full run started on local results must not record those results as its rest pose."""
    obs = PV.objects(spec)
    start = None
    offset = 0
    for name in names:
        ob = obs.get(name)
        if not ob or ob.get(PV.PROP) != name:
            return None
        n = len(ob.data.vertices)
        end = offset + n
        if PV.LOCAL_INPUT in ob.data:
            if end > len(flat) or not PV.layout_matches(ob, flat[offset:end]):
                return None
            other, rec = _other(ob, PV.LOCAL_INPUT)
            faces = triangles[(triangles[:, 0] >= offset) & (triangles[:, 0] < end)]
            if not np.array_equal((faces - offset).ravel(), MB.corners(other)):
                return None
            if start is None:
                start = np.array(shown, dtype=float) * .001
            matrix = np.asarray(rec['matrix']).reshape(4, 4)
            start[offset:end] = MB.coordinates(other) @ matrix[:3, :3].T + matrix[:3, 3]
        offset = end
    return start if offset == len(flat) else None

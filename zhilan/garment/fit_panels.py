# SPDX-License-Identifier: GPL-3.0-or-later
"""Read the active document's editable cloth, independent of display modifiers."""
import json

import numpy as np

from .. import store
from ..core import material_frame as MF, spec as S
from ..views import placed_view as PV
from . import control_basis as CB, garment_owner as GO, mesh_buffers as MB, shape_sync


def _check_frame(pc, saved):
    MF.require_layout_generation(saved, pc)
    name = pc['name']
    if MF.region_path(name, saved) != MF.region_path(name, pc.get(MF.KEY)):
        raise ValueError(f'{name} 的分片已变化，请先重新模拟')


def _merged(context, g, pieces, required):
    from .. import dress
    from ..operators import fit_state

    me = g.data
    names = CB.names(g)
    if (g.get(GO.GARMENT) != store.text(context) or me.is_editmode
            or len(names) != len(pieces) or set(names) != pieces.keys()):
        raise ValueError('合并成衣与当前制版的裁片不匹配，请先重新模拟')
    if required and (fit_state.is_ready(g) or required.intersection(dress.reset_pieces(g))
                     or not required.issubset(CB.result_names(g, context))):
        raise ValueError('请在待同步的裁片完成模拟后同步成衣')
    attr = me.attributes.get('ac9_piece')
    uv = me.uv_layers.get('UVMap')
    if (not len(me.polygons) or len(me.loops) != 3 * len(me.polygons) or uv is None
            or attr is None or attr.domain != 'FACE' or attr.data_type != 'INT'
            or len(attr.data) != len(me.polygons)
            or (fit_state._STAMP in me and me[fit_state._STAMP] != fit_state._stamp(g))):
        raise ValueError('成衣网格拓扑或制版坐标已损坏，请先重新模拟')

    # dress._finish retains the last accepted solver frame on the base mesh.
    # The evaluated mesh may show a PC2 preview frame, a mask or solidify.
    matrix = np.asarray(g.matrix_world)
    world = MB.coordinates(me) @ matrix[:3, :3].T + matrix[:3, 3]
    corners = MB.corners(me)
    owners = MB.owners(me, attr)
    if (corners.min() < 0 or corners.max() >= len(world)
            or owners.min() < 0 or owners.max() >= len(names) or not np.isfinite(world).all()):
        raise ValueError('成衣网格的裁片编号或坐标无效')

    # mesh_buffers.build_result writes pattern millimetres / 1000 per loop.
    # Every incident corner must agree, including after any manual UV edits.
    coords = MB.uv_values(me, uv).reshape(-1, 2)
    flat = np.full((len(world), 2), np.nan)
    flat[corners] = coords
    if not np.isfinite(flat).all() or not np.array_equal(flat[corners], coords):
        raise ValueError('成衣顶点与制版坐标无法一一对应')
    flat *= 1000.
    frames = json.loads(me.get('ac9_material_frames', '{}'))
    if not isinstance(frames, dict):
        raise ValueError('成衣缺少有效的制版坐标记录')
    panels = {}
    seen = np.zeros(len(world), bool)
    for i, name in enumerate(names):
        _check_frame(pieces[name], frames.get(name))
        faces = corners.reshape(-1, 3)[owners == i]
        ids, inverse = np.unique(faces.ravel(), return_inverse=True)
        if not len(ids) or seen[ids].any():
            raise ValueError(f'{name} 缺少独立的裁片网格')
        seen[ids] = True
        xy, xyz, triangles = flat[ids], world[ids], inverse.reshape(-1, 3)
        a, b, c = xy[triangles.T]
        ab, ac = b - a, c - a
        p, q, r = xyz[triangles.T]
        if (len(np.unique(xy, axis=0)) != len(xy)
                or (np.abs(ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]) < 1e-10).any()
                or (np.linalg.norm(np.cross(q - p, r - p), axis=1) < 1e-14).any()):
            raise ValueError(f'{name} 存在重复制版坐标或退化三角形')
        panels[name] = xy, triangles, xyz
    return panels


def read(context, *, reference=False, selected=None) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Return flat mm, local triangles and retained world metres per panel.

    Binding may use unsimulated geometry. A local update requires results only
    for its selected panels but returns the entire set for binding validation.
    """
    spec = store.get(context)[0]
    if not spec or not spec.get('pieces'):
        raise ValueError('当前没有可关联的制版')
    pieces = {p['name']: p for p in spec['pieces'] if S.piece_state(p) != 'off_all'}
    if not pieces or len(S.piece_index(spec)) != len(spec['pieces']):
        raise ValueError('缺少启用的裁片或裁片名称重复')
    required = set(pieces if selected is None else selected)
    if not required or not required.issubset(pieces):
        raise ValueError('请选择当前服装中启用的裁片')
    if reference:
        required.clear()
    g = CB.garment(context, spec)
    if g is not None:
        return _merged(context, g, pieces, required)

    owner = store.text(context)
    placed = PV.objects(spec, owner=owner)
    panels = {}
    for name, pc in pieces.items():
        ob = placed.get(name)
        if (ob is None or ob.type != 'MESH' or ob.get(GO.PLACED) != owner or ob.get(PV.PROP) != name
                or context.scene.objects.get(ob.name) != ob or ob.data.is_editmode):
            raise ValueError(f'{name} 缺少独立的三维裁片')
        if name in required and (not PV.from_sim(ob) or PV.LOCAL_FITTED in ob.data):
            raise ValueError(f'{name} 尚未模拟或处于初始状态')
        _check_frame(pc, json.loads(ob.data.get('ac9_material_frame', 'null')))
        flat, triangles, xyz = shape_sync.require_mesh(
            ob.data, name, expected_vertices=ob.get(PV.NV_PROP), matrix=ob.matrix_world)
        panels[name] = flat, triangles, xyz * .001
    return panels

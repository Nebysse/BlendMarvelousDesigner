# SPDX-License-Identifier: GPL-3.0-or-later
"""GPU 硬固定。只在启动时把纸样笔迹转换为顶点集合，原始权重留在工程中。"""
import bpy
import numpy as np

from ..core import pin_field as PF

HARD = 'nedo_hard'
THRESHOLD = 0.5


def _legacy(pin):
    return pin.get('on', True) and pin.get('fields') and not pin.get(HARD)


def resolve(fields, flat, piece, names):
    """Use the stored paint samples directly on matching layouts.

    Only nearby vertices need barycentric lookup after a remesh. The padding
    covers pin_field.resolve's 0.001 mm edge snap and its rounding tolerance.
    """
    flat = np.asarray(flat, dtype=np.float64)
    piece = np.asarray(piece)
    out = np.zeros(len(flat), dtype=np.float64)
    idx = {str(n): i for i, n in enumerate(names)}
    for name, field in (fields or {}).items():
        if name not in idx or not field.get('tris'):
            continue
        p = np.asarray(field['pts'], dtype=np.float64)
        if not len(p):
            continue
        vi = np.flatnonzero(piece == idx[name])
        q = flat[vi]
        near = ((q >= p.min(0) - .002) & (q <= p.max(0) + .002)).all(axis=1)
        vi = vi[near]
        if not len(vi):
            continue
        q = flat[vi]
        # Exactly one sample per query, no ambiguous coincident UVs.
        if len(q) == len(p):
            k = np.lexsort(p.T)
            key = p[k]
            j = np.lexsort(q.round(4).T)
            if np.array_equal(q[j].round(4), key) and not (key[1:] == key[:-1]).all(1).any():
                out[vi[j]] = np.asarray(field['w'], dtype=float)[k]
                continue
        out[vi] = PF.resolve({name: field}, q, piece[vi], names)
    out[out < PF.FLOOR] = 0.
    return out


def constraints(pins, names, flat, fp, faces):
    """Return hard pin indices only. Disabled pins never enter the worker."""
    active = [p for p in pins if p.get('on', True) and p.get('fields')]
    if not active:
        return [], []
    piece = np.zeros(len(flat), np.int64)
    piece[np.asarray(faces).ravel()] = np.repeat(np.asarray(fp), 3)
    out, notes = [], []
    for p in active:
        name = p.get('name') or p['id']
        fields = p['fields']
        gone = PF.missing(fields, names)
        if gone:
            notes.append(f"固定点「{name}」未参与的裁片有" + "、".join(gone))
        if len(gone) == len(fields):
            continue
        if _legacy(p):
            raise ValueError(f'「{name}」使用旧版软固定。请在固定点面板点“转为硬固定”，或取消勾选。')
        w = resolve(fields, flat, piece, names)
        # The paint record has four decimal places. Remove only interpolation noise.
        verts = np.flatnonzero(w.round(4) >= THRESHOLD)
        if not len(verts):
            raise ValueError(f'「{name}」没有权重达到 0.5 的顶点。请补涂、检查纸样位置或取消勾选。')
        out.append({'id': p['id'], 'verts': verts.tolist(), 'sink_mm': 0.0})
        notes.append(f'「{name}」硬固定了 {len(verts)} 个顶点')
    return out, notes


class ZHILAN_OT_NeDOHardPins(bpy.types.Operator):
    bl_idname = 'zhilan.hard_pins'
    bl_label = '转为硬固定'
    bl_description = ('仅转换已启用的旧固定点。权重达到 0.5 的顶点固定在模拟开始时的位置，'
                      '其余顶点自由。保留原笔迹和旧参数，可撤销')
    bl_options = {'UNDO'}

    @classmethod
    def poll(cls, context):
        from ..ui import pin_list as PL
        from ..tools import pin_paint as PP
        return not PL.busy() and not PP.painted_object(context)

    def execute(self, context):
        from ..ui import pin_list as PL
        from ..tools import pin_paint as PP
        pins, text = PL._folded(context)
        old = [p for p in pins if _legacy(p)]
        if not old:
            self.report({'INFO'}, '没有要转换的旧固定点')
            return {'CANCELLED'}
        for p in old:
            p[HARD] = True
        PP.save(context, pins, text)
        PL._redraw(context)
        self.report({'INFO'}, f'已转换 {len(old)} 个固定点，权重达到 0.5 的顶点将保持原位')
        return {'FINISHED'}


def draw(layout, context, pins=None, *, compact=False):
    from ..tools import pin_paint as PP
    if pins is None:
        pins = PP.shown_pins(context)
    painting = PP.painted_object(context) is not None
    col = layout.column(align=True)
    col.label(text='权重 ≥ 0.5 固定，其余自由', icon='PINNED')
    if compact:
        row = col.row(align=True)
        if painting:
            from ..operators import focus
            focus.draw_finish(row, context, 'pins')
        else:
            row.operator('zhilan.pin_paint', text='绘制硬固定', icon='BRUSH_DATA').where = '3D'
    else:
        col.label(text='停止模拟后可修改固定区域')
    count = sum(1 for p in pins if _legacy(p))
    if count:
        col.label(text=f'{count} 个旧软固定需要转换或停用', icon='INFO')
        if not painting:
            col.operator(ZHILAN_OT_NeDOHardPins.bl_idname, icon='PINNED')


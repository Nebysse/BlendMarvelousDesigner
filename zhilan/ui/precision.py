# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared precision controls for the sidebar and the selected-edge tool tab."""
import bpy

from .. import store
from ..core import draft, precision, spec
from ..operators.precision import target_names
from ..tools import draft_tool


def draw_edges(layout, sp, edges):
    if len(edges) == 1:
        name, eid, length = edges[0]
        row = layout.row(align=True)
        row.label(text=f"{eid}   {length:.3f} mm", translate=False)
        op = row.operator("zhilan.split_outline", text="分点", icon='IPO_LINEAR')
        op.piece, op.edge = name, eid
        pc = draft.piece(sp, name)
        curved = pc["edges"][draft.edge_index(pc, eid)].get("ctrl")
        row = layout.row(align=True)
        actions = [('HANDLES', "控制柄"), ('STRAIGHT', "拉直")] if curved else [('FIT', "转曲线")]
        for mode, label in [('BEND', "弧高"), *actions]:
            op = row.operator("zhilan.curve_edge", text=label)
            op.piece, op.edge, op.mode = name, eid, mode
        if curved:
            layout.label(text="在纸样视图拖动方形控制柄")
    elif len(edges) == 2:
        a, b = edges
        try:
            degrees, adjacent = precision.edge_angle(sp, *a[:2], *b[:2])
        except ValueError as exc:
            layout.label(text=str(exc), icon='ERROR')
            return
        label = "内角" if adjacent else "近端切线夹角"
        layout.label(text=f"{label}   {degrees:.2f}°", icon='DRIVER_ROTATIONAL_DIFFERENCE')
        layout.label(text=f"边长差   {abs(a[2] - b[2]):.3f} mm")
    else:
        layout.label(text="选一条边分点，Shift 加选另一边量角")


class ZHILAN_PT_precision(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "织岚"
    bl_label = "精确制版"

    def draw(self, context):
        layout = self.layout
        row = layout.row(align=True)
        for kind, name in (('RECT', "矩形"), ('TRAPEZOID', "梯形"), ('ELLIPSE', "椭圆")):
            row.operator("zhilan.add_shape", text=name).kind = kind
        sp, _ = store.get(context)
        if not sp or not sp["pieces"]:
            layout.label(text="输入毫米尺寸即可创建第一片")
            return
        from . import toolbar
        toolbar.tool_button(layout, context, draft_tool.TOOL_ID, "编辑轮廓与曲线", 'CURVE_BEZCURVE')
        edges = draft_tool.selected_edges(sp)
        draw_edges(layout, sp, edges)
        selected = target_names(context, sp)
        if selected:
            pcs = spec.piece_index(sp)
            widths = {pcs[n].get("seam_allowance_mm", 0) for n in selected}
            value = f"{next(iter(widths)):g} mm" if len(widths) == 1 else "多种宽度"
            layout.label(text=f"已选 {len(selected)} 片    缝份 {value}")
        row = layout.row(align=True)
        row.operator("zhilan.allowance", text="设置缝份", icon='MOD_SOLIDIFY').all_pieces = not selected
        row.operator("zhilan.cut_svg", text="导出 SVG", icon='EXPORT')

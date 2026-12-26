# SPDX-License-Identifier: GPL-3.0-or-later
"""Dimensioned drafting commands for the active garment."""

import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, FloatVectorProperty, IntProperty, StringProperty
from bpy_extras.io_utils import ExportHelper

from .. import store
from ..core import allowance, cut_svg, draft, precision, spec as S
from ..tools import draft_tool, selection
from ..views import overlay


class _Edit:
    bl_options = {'REGISTER', 'UNDO'}

    @classmethod
    def poll(cls, context):
        from ..dress import ZHILAN_OT_SimDress
        if ZHILAN_OT_SimDress.running() is not None:
            cls.poll_message_set("请先停止模拟，再修改纸样")
            return False
        return context.mode == 'OBJECT'

    def invoke(self, context, event):
        return context.window_manager.invoke_props_dialog(self, width=340)

    def execute(self, context):
        try:
            note = self.apply(context)
        except (ValueError, store.EditChanged) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        if note:
            self.report({'WARNING'}, str(note))
        return {'FINISHED'}


class ZHILAN_OT_add_shape(_Edit, bpy.types.Operator):
    """按毫米创建净样，自动排列在已有裁片右侧，或手动指定中心坐标"""
    bl_idname = "zhilan.add_shape"
    bl_label = "定尺寸裁片"

    kind: EnumProperty(name="形状", items=(
        ('RECT', "矩形", ""), ('TRAPEZOID', "梯形", ""), ('ELLIPSE', "椭圆", "宽高相同时绘制圆形")))
    piece_name: StringProperty(name="片名", description="留空时使用形状名")
    width: FloatProperty(name="宽 (mm)", min=draft.MIN_EDGE, default=200, precision=3)
    height: FloatProperty(name="高 (mm)", min=draft.MIN_EDGE, default=300, precision=3)
    top_width: FloatProperty(name="上底 (mm)", min=draft.MIN_EDGE, default=150, precision=3)
    offset: FloatProperty(name="上底偏移 (mm)", description="正值向右，负值向左", precision=3)
    auto_place: BoolProperty(name="自动摆在右侧", default=True)
    x: FloatProperty(name="中心 X (mm)", precision=3)
    y: FloatProperty(name="中心 Y (mm)", precision=3)

    def draw(self, context):
        col = self.layout.column()
        col.prop(self, "kind", expand=True)
        col.prop(self, "piece_name")
        col.prop(self, "width", text="下底 (mm)" if self.kind == 'TRAPEZOID' else "宽 (mm)")
        if self.kind == 'TRAPEZOID':
            col.prop(self, "top_width")
            col.prop(self, "offset")
        col.prop(self, "height")
        col.prop(self, "auto_place")
        if not self.auto_place:
            col.prop(self, "x")
            col.prop(self, "y")

    def apply(self, context):
        first = store.text(context) is None
        if first:
            sp, outlines, owner = S.new_spec("服装"), {}, None
        else:
            sp, outlines, owner = store.begin_edit(context)
        x, y = self.x, self.y
        if self.auto_place:
            x = y = 0.0
            if outlines:
                right = max(o.B[:, 0].max() + draft.piece(sp, n).get("seam_allowance_mm", 0)
                            for n, o in outlines.items())
                left = self.width / 2
                if self.kind == 'TRAPEZOID':
                    left = max(self.width + self.offset, self.top_width - self.offset) / 2
                x = float(right + 40 + left)
        name = precision.add_shape(sp, self.kind, (x, y), self.width, self.height,
                                   top_width=self.top_width, offset=self.offset, name=self.piece_name)
        issues = draft.problems(sp, [name])
        if issues:
            raise ValueError(str(issues[0]))
        note = draft_tool.commit(context, sp, [name], owner=owner)
        if first:
            from ..garment import placement
            placement.garment_started(context)
        draft_tool.select_edge(context)
        context.view_layer.update()
        selection.apply(context, [name], active=name)
        if self.auto_place:
            from ..views import view_setup
            for _, area, _ in view_setup._pattern_views(context):
                view_setup.frame_pattern(context, area)
        return note


def _commit_outline(context, sp, owner, changed):
    issues = draft.problems(sp, list(changed))
    if issues:
        raise ValueError(str(issues[0]))
    for name in changed:
        pc = draft.piece(sp, name)
        if pc.get('seam_allowance_mm'):
            allowance.contour(pc, pc['seam_allowance_mm'])
    from .. import dress
    old = store.get(context)[0]
    # A purely 2D document has no adjusted or simulated shape to carry forward.
    if not old.get("placement") and dress.garment(old) is None:
        old = None
    return draft_tool.commit(context, sp, list(changed), old_spec=old, owner=owner)


def _edge_target(op, sp):
    if not op.piece:
        edges = draft_tool.selected_edges(sp)
        if len(edges) != 1:
            raise ValueError("请在编辑裁片工具中选一条轮廓边")
        op.piece, op.edge, _ = edges[0]
    try:
        pc = draft.piece(sp, op.piece)
        return pc["edges"][draft.edge_index(pc, op.edge)]
    except StopIteration:
        raise ValueError("所选边已改变，请重新选择") from None


class ZHILAN_OT_curve_edge(_Edit, bpy.types.Operator):
    """编辑三次贝塞尔轮廓。弧高为正时向外弯，负时向内弯"""
    bl_idname = "zhilan.curve_edge"
    bl_label = "编辑曲线"

    piece: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    edge: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    mode: EnumProperty(items=(('FIT', "转曲线", ""), ('BEND', "弧高", ""),
                              ('HANDLES', "控制柄", ""), ('STRAIGHT', "拉直", "")), options={'HIDDEN'})
    rise: FloatProperty(name="弧高 (mm)", precision=3, default=10, min=-10000, max=10000)
    start: FloatVectorProperty(name="起点柄", size=2, precision=3, min=-10000, max=10000)
    end: FloatVectorProperty(name="终点柄", size=2, precision=3, min=-10000, max=10000)

    def invoke(self, context, event):
        try:
            edge = _edge_target(self, store.get(context)[0])
        except ValueError as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        if self.mode in {'FIT', 'STRAIGHT'}:
            return self.execute(context)
        if self.mode == 'HANDLES':
            if not edge.get("ctrl"):
                self.report({'WARNING'}, "请先将轮廓边转成曲线")
                return {'CANCELLED'}
            for i, prop in enumerate(("start", "end")):
                anchor = edge["pts"][0 if i == 0 else -1]
                setattr(self, prop, tuple(v - u for u, v in zip(anchor, edge["ctrl"][i])))
        return context.window_manager.invoke_props_dialog(self, width=340)

    def draw(self, context):
        col = self.layout.column()
        col.label(text=f"{self.piece} · {self.edge}", translate=False)
        if self.mode == 'BEND':
            col.prop(self, "rise")
            col.label(text="按弦中点重设弧度，正值外弯，负值内弯")
        elif self.mode == 'HANDLES':
            col.label(text="相对各自端点的偏移量 (mm)")
            for prop, label in (("start", "起点"), ("end", "终点")):
                row = col.row(align=True)
                row.prop(self, prop, index=0, text=label + " X")
                row.prop(self, prop, index=1, text="Y")

    def apply(self, context):
        sp, _, owner = store.begin_edit(context)
        _edge_target(self, sp)
        changed = precision.edit_curve(sp, self.piece, self.edge, self.mode,
                                       rise=self.rise, start=self.start, end=self.end)
        note = _commit_outline(context, sp, owner, changed)
        draft_tool.select_edge(context, self.piece, self.edge)
        return note


class ZHILAN_OT_split_outline(_Edit, bpy.types.Operator):
    """按边的实际弧长分段，定距时保留余段，镜像裁片同步分点"""
    bl_idname = "zhilan.split_outline"
    bl_label = "轮廓分点"

    piece: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    edge: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    mode: EnumProperty(name="分点方式", items=(('EVEN', "等分", ""), ('STEP', "定距", "")))
    parts: IntProperty(name="分成几段", min=2, max=precision.MAX_PARTS, default=2)
    distance: FloatProperty(name="间距 (mm)", min=draft.MIN_EDGE, default=20, precision=3)
    reverse: BoolProperty(name="从边的末端开始")

    def draw(self, context):
        col = self.layout.column()
        col.prop(self, "mode", expand=True)
        if self.mode == 'EVEN':
            col.prop(self, "parts")
        else:
            col.prop(self, "distance")
            col.prop(self, "reverse")
        if self.piece:
            sp, outlines = store.get(context)
            if sp and self.piece in outlines and self.edge in outlines[self.piece].edges:
                length = outlines[self.piece].edges[self.edge][1]
                col.label(text=f"{self.piece} · {self.edge}    {length:.3f} mm")
                if self.mode == 'EVEN':
                    col.label(text=f"每段 {length / self.parts:.3f} mm")

    def apply(self, context):
        sp, _, owner = store.begin_edit(context)
        _edge_target(self, sp)
        changed = precision.split_outline(
            sp, self.piece, self.edge, parts=self.parts if self.mode == 'EVEN' else None,
            distance=self.distance if self.mode == 'STEP' else None, reverse=self.reverse)
        note = _commit_outline(context, sp, owner, changed)
        draft_tool.select_edge(context)
        return note


def target_names(context, sp):
    names = selection.pieces(context)
    return names or list(dict.fromkeys(n for n, _, _ in draft_tool.selected_edges(sp)))


class ZHILAN_OT_allowance(_Edit, bpy.types.Operator):
    """沿整片外轮廓生成等宽裁剪线，宽度设为零可移除缝份"""
    bl_idname = "zhilan.allowance"
    bl_label = "设置缝份"

    width: FloatProperty(name="缝份 (mm)", min=0, default=10, precision=3)
    all_pieces: BoolProperty(name="应用到全部启用的裁片", options={'SKIP_SAVE'})

    def draw(self, context):
        self.layout.prop(self, "width")
        self.layout.prop(self, "all_pieces")
        self.layout.label(text="设为 0 可移除缝份。净样和缝线保持原位。")

    def apply(self, context):
        sp, _, owner = store.begin_edit(context)
        names = ([p["name"] for p in sp["pieces"] if p.get("enabled", True)]
                 if self.all_pieces else target_names(context, sp))
        if not names:
            raise ValueError("请先选裁片，或选择全部启用的裁片")
        for name in names:
            pc = draft.piece(sp, name)
            if self.width:
                try:
                    allowance.contour(pc, self.width)
                except ValueError as exc:
                    raise ValueError(f"「{name}」{exc}") from exc
                pc["seam_allowance_mm"] = self.width
            else:
                pc.pop("seam_allowance_mm", None)
        # The cut line is derived from the net pattern. Do not remesh the garment.
        store.write(context, sp, owner=owner)
        overlay.invalidate()
        for win in context.window_manager.windows:
            for area in win.screen.areas:
                if area.type == 'VIEW_3D':
                    area.tag_redraw()
        self.report({'INFO'}, f"已更新 {len(names)} 片的缝份")


class ZHILAN_OT_cut_svg(bpy.types.Operator, ExportHelper):
    """按当前排布导出毫米纸样。黑色实线为裁剪线，蓝色虚线为净样"""
    bl_idname = "zhilan.cut_svg"
    bl_label = "导出裁剪纸样"
    filename_ext = ".svg"
    filter_glob: StringProperty(default="*.svg", options={'HIDDEN'})
    selected_only: BoolProperty(name="仅所选裁片", default=False)

    def execute(self, context):
        sp, _ = store.get(context)
        if sp is None:
            self.report({'WARNING'}, "请先创建纸样")
            return {'CANCELLED'}
        try:
            names = target_names(context, sp) if self.selected_only else None
            count = cut_svg.write(sp, bpy.path.abspath(self.filepath), names)
        except (OSError, ValueError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, f"已导出 {count} 片，请按 100% 比例打印")
        return {'FINISHED'}


register, unregister = bpy.utils.register_classes_factory((
    ZHILAN_OT_add_shape, ZHILAN_OT_curve_edge, ZHILAN_OT_split_outline, ZHILAN_OT_allowance, ZHILAN_OT_cut_svg,
))

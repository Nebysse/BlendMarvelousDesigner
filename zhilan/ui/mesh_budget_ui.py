# SPDX-License-Identifier: GPL-3.0-or-later
"""Compact, searchable per-pattern mesh workspace."""
import bpy
from bpy.props import EnumProperty, StringProperty, FloatProperty, IntProperty
from .. import api, store
from ..core import mesh_budget as MB

_SUMMARY = {}


def rows(context, spec, outlines):
    key = (store.GEN[0], id(spec), float(context.scene.zhilan.mesh_size))
    if _SUMMARY.get("key") != key:
        _SUMMARY.update(key=key, rows=MB.summary(spec, context.scene.zhilan.mesh_size, outlines))
    return _SUMMARY["rows"]


class ZHILAN_OT_MeshBudget(bpy.types.Operator):
    """设置单个裁片的模拟三角面预算；不改变缝线、纸样和现有成衣形状"""
    bl_idname = "zhilan.mesh_budget"
    bl_label = "裁片网格设置"
    bl_options = {'REGISTER', 'UNDO'}
    piece: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})
    mode: EnumProperty(name="精度方式", items=[
        ('inherit', '继承全局', '使用服装的全局粒子间距'),
        ('distance', '粒子间距', '直接指定毫米间距'),
        ('faces', '目标面数', '按裁片面积自动换算间距，实际面数受缝线限制')])
    mm: FloatProperty(name="间距 (mm)", default=8.5, min=MB.MIN_MM, max=MB.MAX_MM)
    faces: IntProperty(name="目标三角面", default=500, min=MB.MIN_FACES, max=MB.MAX_FACES)

    @classmethod
    def poll(cls, context):
        return store.get(context)[0] is not None

    def invoke(self, context, event):
        spec, outlines = store.get(context)
        item = next((r for r in rows(context, spec, outlines) if r["piece"] == self.piece), None)
        if item is None:
            return {'CANCELLED'}
        self.mode = item["setting"]["mode"]
        self.mm = item["requested_mm"]
        self.faces = item["setting"].get("faces", max(MB.MIN_FACES, min(MB.MAX_FACES, item["estimated_faces"])))
        return context.window_manager.invoke_props_dialog(self, width=370)

    def draw(self, context):
        layout = self.layout
        layout.label(text=self.piece, icon='MESH_DATA')
        layout.prop(self, "mode", expand=True)
        if self.mode == 'distance':
            layout.prop(self, "mm")
        elif self.mode == 'faces':
            layout.prop(self, "faces")
            row = layout.row(align=True)
            # Native properties dialog: no hidden remeshing as the user edits.
            row.label(text="目标为近似值；缝线优先", icon='INFO')
        spec, outlines = store.get(context)
        existing = next((r for r in rows(context, spec, outlines) if r["piece"] == self.piece), None)
        if existing:
            box = layout.box()
            actual = api.preview_cache(context) or {}
            box.label(text=f"当前有效间距：{existing['effective_mm'] or existing['requested_mm']:g} mm")
            prev = actual.get(self.piece)
            box.label(text=f"当前实际：{prev['actual_faces']:,} 面" if prev else
                      f"当前预计：≈{existing['estimated_faces']:,} 面")
            if existing["mirror_limited"]:
                box.label(text="镜像裁片使用较细间距", icon='INFO')
            if existing["finer_sewn_neighbors"]:
                box.label(text="相邻细网格会增加缝边采样", icon='INFO')
            if self.mode == 'faces':
                import math
                h = min(MB.MAX_MM, max(MB.MIN_MM, math.sqrt(4 * existing["area_mm2"] /
                           (math.sqrt(3) * self.faces))))
                box.label(text=f"新目标间距约 {h:.2f} mm（限 2–30）")
        layout.label(text="设置用于下次生成；不会重置现有布形")

    def execute(self, context):
        try:
            spec, revision = api._doc(context)
            setting = {"mode": self.mode}
            if self.mode == 'distance':
                setting["mm"] = float(self.mm)
            elif self.mode == 'faces':
                setting["faces"] = int(self.faces)
            outcome = api.execute({"version": 1, "action": "apply_mesh", "revision": revision,
                                   "updates": [{"piece": self.piece, "mesh": setting}]}, context)
        except Exception as exc:
            self.report({'ERROR'}, str(exc))
            return {'CANCELLED'}
        if not outcome["ok"]:
            self.report({'ERROR'}, outcome["error"])
            return {'CANCELLED'}
        return {'FINISHED'}


class ZHILAN_OT_MeshBudgetPreview(bpy.types.Operator):
    """使用生产版网格生成器计算每个裁片的实际三角面数（不修改布形）"""
    bl_idname = "zhilan.mesh_budget_preview"
    bl_label = "计算实际面数"

    def execute(self, context):
        r = api.execute({"version": 1, "action": "preview_mesh"}, context)
        if not r["ok"]:
            self.report({'ERROR'}, r["error"])
            return {'CANCELLED'}
        data = r["result"]
        if data["invalid_pieces"]:
            self.report({'WARNING'}, "网格存在问题: " + ", ".join(data["invalid_pieces"]))
        else:
            self.report({'INFO'}, f"网格预检：{data['total_faces']:,} 三角面")
        return {'FINISHED'}


class ZHILAN_OT_AgentCommand(bpy.types.Operator):
    """Agent 的 JSON v1 命令入口；结果可从 WindowManager["zhilan_agent_result"] 读取"""
    bl_idname = "zhilan.agent_command"
    bl_label = "织岚 Agent API"
    request_json: StringProperty(options={'HIDDEN', 'SKIP_SAVE'})

    def execute(self, context):
        import json
        response = api.execute_json(self.request_json, context)
        context.window_manager["zhilan_agent_result"] = response
        if not json.loads(response)["ok"]:
            self.report({'WARNING'}, json.loads(response)["error"])
            return {'CANCELLED'}
        return {'FINISHED'}


def draw(layout, context, spec, default_closed=False):
    props = context.scene.zhilan
    _, outlines = store.get(context)
    data = rows(context, spec, outlines)
    exact = api.preview_cache(context)
    total = sum(r["estimated_faces"] for r in data)
    header, body = layout.panel("zhilan_mesh_workbench_v1", default_closed=default_closed)
    header.label(text="裁片网格", icon='MESH_GRID')
    count = header.row()
    count.alignment = 'RIGHT'
    count.label(text=f"{len(data)} 片 / {'≈' if exact is None else ''}{total if exact is None else sum(v['actual_faces'] for v in exact.values()):,} 面")
    if body is None:
        return
    from .. import dress as D
    idle = not D.ZHILAN_OT_SimDress.running() and not D.retired_running()
    col = body.column(align=True)
    col.enabled = idle
    col.prop(props, "mesh_size", text="全局间距 (mm)")
    row = col.row(align=True)
    row.operator("zhilan.mesh_budget_preview", icon='FILE_REFRESH')
    row.label(text="实际值" if exact is not None else "预计值", icon='CHECKMARK' if exact is not None else 'INFO')
    body.prop(props, "mesh_budget_filter", text="", icon='VIEWZOOM')
    query = props.mesh_budget_filter.casefold().strip()
    data = [r for r in data if not query or query in r["piece"].casefold() or query in r["label"].casefold()]
    page_size = 8
    max_page = max(1, (len(data) + page_size - 1) // page_size)
    page = min(max_page, props.mesh_budget_page)
    if max_page > 1:
        bar = body.row(align=True)
        bar.prop(props, "mesh_budget_page", text="页")
        bar.label(text=f"/ {max_page}")
    box = body.box()
    grid = box.column(align=True)
    hdr = grid.row()
    left = hdr.split(factor=0.50)
    left.label(text="裁片 / 状态")
    sub = left.row(align=True)
    sub.label(text="mm")
    sub.label(text="三角面")
    for r in data[(page - 1)*page_size:page*page_size]:
        line = grid.row(align=True)
        line.alert = r["mirror_limited"] or bool(r["finer_sewn_neighbors"]) or (exact is not None and not exact.get(r["piece"], {}).get("valid", True))
        left = line.split(factor=0.50)
        op = left.operator("zhilan.select_piece", text=r["label"], icon={'active':'MESH_DATA','freeze':'PINNED','off_all':'HIDE_ON'}[r["state"]])
        op.piece = r["piece"]
        right = left.row(align=True)
        right.enabled = idle
        right.operator_context = 'INVOKE_DEFAULT'
        h = r["effective_mm"]
        right.label(text=f"{h:g}" if h is not None else "—")
        actual = exact.get(r["piece"], {}) if exact is not None else {}
        n = actual.get("actual_faces", r["estimated_faces"])
        label = f"{n:,}" if exact is not None or h is None else f"≈{n:,}"
        op = right.operator("zhilan.mesh_budget", text=label, icon='PREFERENCES')
        op.piece = r["piece"]
    if not data:
        grid.label(text="没有匹配的裁片", icon='INFO')
    body.label(text="点击面数编辑。镜像与缝线优先。", icon='INFO')
    if exact is None:
        body.label(text="预检可获得当前真实三角面数。")


CLASSES = (ZHILAN_OT_MeshBudget, ZHILAN_OT_MeshBudgetPreview, ZHILAN_OT_AgentCommand)

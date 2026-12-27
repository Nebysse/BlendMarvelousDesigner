# SPDX-License-Identifier: GPL-3.0-or-later
"""准备贴合 ↔ 贴合结果。快照随服装网格保存在 .blend 中，不写入动画缓存。"""
import hashlib
import json
import os
import zipfile

import bpy
import numpy as np

from ..garment import control_basis as CB
from .. import dress as D
from ..garment import mesh_buffers as MB, result_reference as RR, wardrobe_sync as WS

_READY = '.zhilan_ready'
_RESULT = '.zhilan_fitted'
_STAMP = 'zhilan_fit_topology'
_HOLD = 'zhilan_fit_paused'
_MISMATCH = '版型与保存时的网格不一致，请重新模拟或将当前形状设为准备状态'


def is_ready(g):
    return bool(g and g.type == 'MESH' and _HOLD in g.data)


def _stamp(g):
    """Check vertex correspondence, including equal-size topology changes. Never run during draw."""
    me = g.data
    h = hashlib.blake2b(digest_size=16)
    h.update(json.dumps((len(me.vertices), CB.names(g)), ensure_ascii=False).encode())
    h.update(MB.corners(me))
    h.update(MB.sizes(me))
    pa = me.attributes.get('ac9_piece')
    if pa is not None and pa.domain == 'FACE' and pa.data_type == 'INT':
        h.update(MB.owners(me, pa))
    return h.hexdigest()


def _same_layout(g, flat, faces, names):
    me = g.data
    if (tuple(names) != CB.names(g) or len(flat) != len(me.vertices)
            or len(faces) != len(me.polygons) or not np.array_equal(np.ravel(faces), MB.corners(me))):
        return False
    # A global UV move is harmless, but re-using an anchor from a re-cut pattern is not.
    uv = me.uv_layers.get('UVMap')
    if uv is not None:
        uv1 = np.asarray(flat)[faces].reshape(-1, 2) * .001
        uv0 = MB.uv_values(me, uv).reshape(-1, 2)
        if len(uv1) and not np.allclose(uv1 - uv0, uv1[0] - uv0[0], atol=2e-6, rtol=0):
            return False
    return True


def _write(g, name, value):
    me = g.data
    co = D._valid_positions(value, len(me.vertices))
    a = me.attributes.get(name)
    if a is None:
        a = me.attributes.new(name=name, type='FLOAT_VECTOR', domain='POINT')
    if a.domain != 'POINT' or a.data_type != 'FLOAT_VECTOR' or len(a.data) != len(co):
        raise ValueError('服装网格的状态属性已被修改')
    a.data.foreach_set('vector', co.ravel())


def _read(g, name):
    me = g.data
    if me.get(_STAMP) != _stamp(g):
        raise ValueError(_MISMATCH)
    a = me.attributes.get(name)
    if a is None or a.domain != 'POINT' or a.data_type != 'FLOAT_VECTOR' or len(a.data) != len(me.vertices):
        raise ValueError('找不到完整的服装快照，请撤销网格修改或重新模拟')
    out = np.empty((len(me.vertices), 3), dtype=np.float32)
    a.data.foreach_get('vector', out.ravel())
    if not np.isfinite(out).all():
        raise ValueError('服装快照包含无效坐标')
    return out


def _legacy(g):
    """Use the true solver input from a matching old run, never a carried-only result."""
    job = D.job_of(g)
    if not job:
        return None
    try:
        folder = RR.open_result(job)
        stages = folder.info.get('stages')
        if not stages or any(stages == [k] for k in RR.KINDS) or folder.info.get('kind') in RR.KINDS.values():
            return None
        idx = folder.index
        if 'Xinit' in idx and _same_layout(g, idx['flat'], idx['F'], folder.names):
            return D._valid_positions(idx['Xinit'] * .001, len(g.data.vertices))
    except (OSError, ValueError, TypeError, KeyError, IndexError, EOFError, zipfile.BadZipFile):
        pass
    return None


def capture(context, flat, faces, names, initial_mm):
    """Called before replacing the mesh. Continue keeps the original start, restarting uses the shown input."""
    g = CB.garment(context)
    if g is None:
        from .. import store
        from ..garment import panel_states
        spec = store.get(context)[0]
        if panel_states.state(spec) == 'FITTED':
            start = panel_states.initial(spec, flat, faces, names, initial_mm)
            if start is not None:
                return D._valid_positions(start, len(flat))
    if g and not is_ready(g) and not D.reset_pieces(g) and _same_layout(g, flat, faces, names):
        if _STAMP in g.data:
            try:
                return _read(g, _READY)
            except ValueError:
                pass  # A fresh simulation is allowed to repair a broken anchor.
        else:
            old = _legacy(g)
            if old is not None:
                return old
    return D._valid_positions(initial_mm * .001, len(flat))


def attach(g, ready_m):
    """Record a verified start on the current garment without changing its displayed result."""
    stamp = _stamp(g)
    if is_ready(g) and stamp != g.data.get(_STAMP):
        raise ValueError('网格拓扑已改变，请先撤销修改再返回贴合结果')
    _write(g, _READY, ready_m)
    g.data[_STAMP] = stamp


def _rebuild(context, g):
    # Imported and carried meshes sometimes have an index whose Xinit is the *finished*
    # garment. Only with explicit consent use the paper pattern's placement in this case.
    owner = D.Preparation(context)
    try:
        p = owner.prepare(context.scene.zhilan.mesh_size, shapes_only=True, placed_only=True)
        a = D.PP.assemble(p['pat'], p['tris'], p['X'])
        if not _same_layout(g, a.flat, a.triangles, a.names):
            raise ValueError(_MISMATCH)
        return D._valid_positions(a.initial * .001, len(g.data.vertices))
    finally:
        owner.abort()


def _current(context):
    g = CB.garment(context)
    if D.ZHILAN_OT_SimDress.running():
        raise ValueError('请先停止模拟')
    if context.mode != 'OBJECT':
        raise ValueError('请先退出编辑模式')
    if not g or g.type != 'MESH':
        raise ValueError('尚无合并成衣，请先模拟一次')
    if g.data.is_editmode:
        raise ValueError('请先退出编辑模式')
    # The selection handle keeps a source-mesh ID reference but owns no
    # geometry. Still reject meshes shared by any other real object.
    from . import piece_move as PM
    extra = g.data.users - int(g.data.use_fake_user) - 1
    if extra > 0:
        extra -= sum(h.type == 'EMPTY' and h.get(PM.SOURCE) == g.data for h in PM.handles())
    if not g.is_editable or not g.data.is_editable or extra > 0:
        raise ValueError('请使用可单独编辑的服装网格')
    if g.data.shape_keys:
        raise ValueError('该网格已有形态键，为保留动画，不能直接切换')
    if D.reset_pieces(g):
        raise ValueError('部分裁片已单独重置，请先完成本次模拟或撤销重置')
    return g


def _cache(g):
    # D.attach_cache creates one PC2 cache. Don't touch third-party modifiers or their paths.
    for m in g.modifiers:
        if m.type != 'MESH_CACHE' or not (m.show_viewport or m.show_render):
            continue
        if m.cache_format != 'PC2' or not (m.name.startswith('Zhilan_Drape') or os.path.basename(m.filepath) == 'drape.pc2'):
            raise ValueError('服装正在使用其他网格缓存，请先将其停用')
        yield m


def _show_ready(context, g, rebuild):
    if _STAMP in g.data:
        start = _read(g, _READY)
    else:
        start = _legacy(g)
        if start is None:
            if not rebuild:
                raise ValueError('这件衣服没有模拟前的记录，请先模拟，或确认按纸样重新摆放')
            start = _rebuild(context, g)
    mods = list(_cache(g))
    saved = [(m.name, m.show_viewport, m.show_render) for m in mods]
    mesh = MB.coordinates(g.data)
    if _STAMP not in g.data:
        attach(g, start)
    _write(g, _RESULT, mesh)
    try:
        for m in mods:
            m.show_viewport = m.show_render = False
        g.data[_HOLD] = json.dumps(saved)
        D.set_positions(g, start)
    except Exception:
        for m, (_, view, render) in zip(mods, saved):
            m.show_viewport, m.show_render = view, render
        g.data.pop(_HOLD, None)
        D.set_positions(g, mesh)
        raise


def _show_fitted(g):
    # Restore the original base mesh before resuming the timeline, even when the user
    # scrubbed it while inspecting the arrangement. Missing PC2 leaves the final mesh.
    result = _read(g, _RESULT)
    saved = json.loads(g.data[_HOLD])
    if not isinstance(saved, list) or not all(
            isinstance(row, list) and len(row) == 3 and isinstance(row[0], str)
            and isinstance(row[1], bool) and isinstance(row[2], bool) for row in saved):
        raise ValueError('动画缓存记录无法读取，请撤销切换或重新模拟')
    latest = MB.coordinates(g.data)
    _write(g, _READY, latest)
    D.set_positions(g, result)
    missing = False
    for name, view, render in saved:
        m = g.modifiers.get(name)
        if m and m.type == 'MESH_CACHE' and m.cache_format == 'PC2' and os.path.isfile(bpy.path.abspath(m.filepath)):
            m.show_viewport, m.show_render = view, render
        else:
            missing = True
    del g.data[_HOLD]
    g.data.attributes.remove(g.data.attributes[_RESULT])
    return missing


class ZHILAN_OT_FitSwitch(bpy.types.Operator):
    bl_idname = 'zhilan.fit_switch'
    bl_label = '切换服装状态'
    bl_description = '在模拟前的摆放与贴合结果间切换，保留动画缓存和时间轴'
    bl_options = {'UNDO'}

    target: bpy.props.EnumProperty(name='显示状态', items=[
        ('READY', '初始摆放', '恢复模拟开始时各片的三维摆放，保留成衣和二维纸样'),
        ('FITTED', '成衣', '恢复上次成衣形状，保留二维纸样和调整过的摆放')])
    rebuild: bpy.props.BoolProperty(name='按纸样摆放', default=False, options={'HIDDEN', 'SKIP_SAVE'})

    def invoke(self, context, event):
        if CB.garment(context) is None:
            return self.execute(context)
        try:
            g = _current(context)
            if self.target == 'READY' and _STAMP not in g.data and _legacy(g) is None:
                self.rebuild = True
                return context.window_manager.invoke_props_dialog(
                    self, width=390, title='没有保存模拟前的摆放', confirm_text='按纸样摆放')
        except (RuntimeError, ValueError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        return self.execute(context)

    def draw(self, context):
        self.layout.label(text='将按纸样的定位重建准备状态，可能与原来的摆放不同。')
        self.layout.label(text='请先检查穿插和缝线距离，再开始模拟。', icon='INFO')
        self.layout.label(text='仍可随时点“成衣”返回。')

    def execute(self, context):
        try:
            if CB.garment(context) is None:
                from .. import store
                from ..garment import panel_states
                if D.ZHILAN_OT_SimDress.running() or context.mode != 'OBJECT':
                    raise ValueError('请先停止模拟并回到物体模式')
                sp = store.get(context)[0]
                if sp is None:
                    raise ValueError('缺少可编辑的纸样文档')
                panel_states.switch(sp, self.target)
                context.view_layer.update()
            else:
                g = _current(context)
                if (self.target == 'READY') == is_ready(g):
                    return {'CANCELLED'}
                if self.target == 'READY':
                    _show_ready(context, g, self.rebuild)
                elif _show_fitted(g):
                    self.report({'WARNING'}, '已恢复服装网格，找不到原动画缓存，暂不播放')
        except (ValueError, RuntimeError, OSError, TypeError, IndexError, KeyError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        from ..views import overlay, placed_view
        from . import piece_move
        piece_move.rebase_handles(pivot=True)
        overlay.invalidate()
        placed_view.invalidate_shown()
        for area in context.screen.areas if context.screen else ():
            area.tag_redraw()
        return {'FINISHED'}


class ZHILAN_OT_FitMark(bpy.types.Operator):
    bl_idname = 'zhilan.fit_mark'
    bl_label = '将当前形状设为准备状态'
    bl_description = '用当前帧的服装形状更新模拟起点，不改动贴合结果和缓存'
    bl_options = {'UNDO'}

    def execute(self, context):
        try:
            g = _current(context)
            attach(g, D.garment_co(context, g))
        except (ValueError, RuntimeError, OSError) as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        self.report({'INFO'}, '已记录当前服装形状')
        return {'FINISHED'}


def _design(scene):
    design = scene.get('zhilan_design_scene')
    if isinstance(design, bpy.types.Scene) and design != scene and design.zhilan.spec_text:
        return design


def _wardrobe(scene):
    return WS.wardrobe(scene)


class ZHILAN_OT_SyncWardrobe(bpy.types.Operator):
    """用上次保留的模拟结果更新衣橱，保留材质、印花和修形，局部模拟只更新当次选中的裁片"""
    bl_idname = 'zhilan.sync_wardrobe'
    bl_label = '同步衣橱'
    bl_options = {'UNDO'}

    def execute(self, context):
        if D.ZHILAN_OT_SimDress.running() or context.mode != 'OBJECT':
            self.report({'WARNING'}, '请先停止模拟并回到物体模式')
            return {'CANCELLED'}
        try:
            WS.before_change(context)
            message = WS.sync(context, selected=json.loads(context.scene.get(WS.LAST, 'null')))
        except Exception as exc:
            self.report({'WARNING'}, f'衣橱未更新 · {exc}')
            return {'CANCELLED'}
        self.report({'INFO'}, message)
        return {'FINISHED'}


class ZHILAN_OT_DesignView(bpy.types.Operator):
    """在同一文件中打开可编辑纸样或查看带材质、印花和修形的衣橱成衣"""
    bl_idname = 'zhilan.design_view'
    bl_label = '切换制版与衣橱'
    bl_options = {'INTERNAL'}

    target: bpy.props.EnumProperty(items=[
        ('READY', '初始摆放', '打开制版工作区，回到模拟开始前的三维摆放'),
        ('FITTED', '成衣制版', '回到最近的成衣形状，带入衣橱中选中的裁片'),
        ('WARDROBE', '查看衣橱', '查看带材质与印花的成衣')])

    def execute(self, context):
        from .. import store
        from ..garment import panel_states
        if D.ZHILAN_OT_SimDress.running() or context.mode != 'OBJECT':
            self.report({'WARNING'}, '请先停止模拟并回到物体模式')
            return {'CANCELLED'}
        win = context.window
        model = self.target == 'WARDROBE'
        scene = _wardrobe(context.scene) if model else _design(context.scene)
        if scene is None or not win or win.parent:
            self.report({'WARNING'}, '请在主窗口打开已关联的制版工程')
            return {'CANCELLED'}
        ws = bpy.data.workspaces.get(scene.get('zhilan_workspace', '织岚'))
        if not ws:
            self.report({'WARNING'}, '工作区已改名或移除，请在场景列表中选择对应场景')
            return {'CANCELLED'}
        picked = []
        if not model:
            root = context.scene.get('zhilan_wardrobe')
            if (isinstance(root, bpy.types.Collection)
                    and context.scene.get('zhilan_design_layer') == context.view_layer.name):
                picked = [ob['paper_id'] for ob in context.selected_objects
                          if ob.get('paper_id') and root.all_objects.get(ob.name) == ob]
            with context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
                g = CB.garment(context)
                state = ('READY' if is_ready(g) else 'FITTED') if g else panel_states.state(store.get(context)[0])
                if state != self.target and bpy.ops.zhilan.fit_switch(target=self.target) != {'FINISHED'}:
                    self.report({'WARNING'}, '无法恢复指定的服装状态，原场景已保留')
                    return {'CANCELLED'}
        # Blender changes workspaces on the event loop. Setting scene first would
        # pin the destination scene to the tab we are leaving.
        def enter():
            try:
                if win.workspace == ws:
                    win.scene = scene
                    if model:
                        layer = scene.view_layers.get(scene.get('zhilan_design_layer', ''))
                        if layer:
                            win.view_layer = layer
                    elif picked:
                        from ..tools import selection
                        with bpy.context.temp_override(window=win):
                            selection.project(bpy.context, picked)
            except ReferenceError:
                pass  # The user closed the window or loaded another file.

        if win.workspace == ws:
            enter()
        else:
            win.workspace = ws
            bpy.app.timers.register(enter, first_interval=.1)
        return {'FINISHED'}


def draw_design(layout, context):
    scene = context.scene
    if _design(scene) is not None and scene.get('zhilan_design_layer', context.view_layer.name) == context.view_layer.name:
        row = layout.row(align=True)
        row.operator('zhilan.design_view', text='初始摆放', icon='MOD_CLOTH').target = 'READY'
        row.operator('zhilan.design_view', text='成衣制版', icon='CURVE_BEZCURVE').target = 'FITTED'


def draw(layout, context):
    from .. import store
    from ..garment import panel_states
    g = CB.garment(context)
    local = panel_states.state(store.get(context)[0]) if g is None else None
    ready = is_ready(g) or (g is None and local != 'FITTED')
    row = layout.row(align=True)
    row.operator_context = 'INVOKE_DEFAULT'
    row.enabled = bool((g or local) and context.mode == 'OBJECT' and not D.ZHILAN_OT_SimDress.running())
    for value, label, icon, active in [('READY', '初始摆放', 'MOD_CLOTH', ready),
                                       ('FITTED', '成衣', 'CHECKMARK', not ready)]:
        col = row.row(align=True)
        col.enabled = not active
        col.operator(ZHILAN_OT_FitSwitch.bl_idname, text=label, icon=icon, depress=active).target = value
    from ..ui import toolbar
    from ..tools import draft_tool
    edit = layout.row(align=True)
    edit.enabled = not D.ZHILAN_OT_SimDress.running()
    toolbar.tool_button(edit, context, draft_tool.TOOL_ID, '改版', 'CURVE_BEZCURVE')
    props = context.scene.zhilan
    edit.prop(props, 'follow_edits', text='跟随版型', toggle=True)
    if props.sync_pending:
        edit.operator('zhilan.sync_3d', text='同步', icon='FILE_REFRESH')
    if _wardrobe(context.scene):
        sync = layout.row(align=True)
        sync.enabled = not D.ZHILAN_OT_SimDress.running()
        sync.prop(props, 'wardrobe_auto_sync', text='自动同步衣橱', toggle=True)
        publish = sync.row(align=True)
        publish.enabled = not ready and not context.scene.get(WS.PENDING, False)
        publish.operator('zhilan.sync_wardrobe', text='', icon='FILE_REFRESH')
        sync.operator('zhilan.design_view', text='衣橱', icon='RENDER_STILL').target = 'WARDROBE'
        message = context.scene.get(WS.STATUS)
        if message:
            from ..i18n import wrap
            from ..ui.panels import _wrap_width
            for i, line in enumerate(wrap(message, max(16, _wrap_width(context) - 8))):
                layout.label(text=line, icon='INFO' if i == 0 else 'BLANK1', translate=False)


def register():
    for cls in (ZHILAN_OT_FitSwitch, ZHILAN_OT_FitMark, ZHILAN_OT_SyncWardrobe, ZHILAN_OT_DesignView):
        bpy.utils.register_class(cls)


def unregister():
    for cls in (ZHILAN_OT_DesignView, ZHILAN_OT_SyncWardrobe, ZHILAN_OT_FitMark, ZHILAN_OT_FitSwitch):
        bpy.utils.unregister_class(cls)


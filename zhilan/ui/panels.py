# SPDX-License-Identifier: GPL-3.0-or-later
import os
from ..core import overlay_policy as OP
from ..i18n import CTX, fabric_name, tx, wrap
from .. import units as U
from ..core import spec as S

import bpy

from .. import store
from ..tools import selection as SEL
from ..runtime import diagnosis as DIAG
from .. import messages as MSG
from .precision import ZHILAN_PT_precision


class ZHILAN_UL_SimSeams(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        # the seam's color on the pattern (a click on it changes nothing: properties.py puts it back), its id, the
        # pieces (their names when they have one), the lengths and their difference. Widths fixed for the default
        # sidebar (~270 px): the pieces take what is left
        row = layout.row(align=True)
        sw = row.row(align=True)
        sw.ui_units_x = 0.9
        sw.prop(item, "color", text="")
        if item.in_group:                             # a later stretch of an M:N seam: under the first
            row.label(text="", icon='BLANK1')
        # the id is in the box under the list (and the filter finds it): the row has no room for it at the default
        # width once the pieces are named
        # a button, not a label: the list's own row click cannot see Shift (user 2026-10-23, every list picks alike)
        nm = row.row(align=True)
        nm.alignment = 'LEFT'                         # the text where a label's is; the rest of the row picks too
        op = nm.operator("zhilan.seam_list_pick", text=item.label, emboss=False,
                          icon='LAYER_ACTIVE' if item.seam_id in store.seam_more else (
                              'CHECKBOX_DEHLT' if not item.enabled else (
                                  'ERROR' if item.check else ('GREASEPENCIL' if item.source == 'user' else 'LINKED'))))
        op.seam = item.seam_id
        d = item.len_a - item.len_b
        sub = row.row(align=True)
        sub.ui_units_x = 3.4
        sub.alignment = 'RIGHT'
        # in the scene's unit, one digit fewer than the pattern's boxes (mm 0, cm 1, in 2): the row is narrow
        sub.label(text=f"{U.num(context, item.len_a, body=True)}/{U.num(context, item.len_b, body=True)}"
                  + (f" {U.num(context, d, signed=True, body=True)}" if abs(d) >= 1 else ""))

    def filter_items(self, context, data, propname):
        items = getattr(data, propname)
        flt = [self.bitflag_filter_item] * len(items)
        if self.filter_name:                          # by seam id or piece name / label
            f = self.filter_name.lower()
            flt = [self.bitflag_filter_item if (f in it.label.lower() or f in it.seam_id.lower()) else 0
                   for it in items]
        if getattr(data, 'seams_selected_only', False):
            # only the seams on the selected pieces (user 2026-10-21, off by default: a seam that vanished from the
            # list would read as deleted)
            from ..views import pattern_view as PV
            names = set(SEL.pieces(context))
            spec = store.get(context)[0]
            on = {sm['id'] for sm in (spec or {}).get('seams', [])
                  if sm['a']['piece'] in names or sm['b']['piece'] in names}
            flt = [f if it.seam_id in on else 0 for f, it in zip(flt, items)]
        return flt, []


def view_text_origin(context, top=150):
    """(x, y) for lines of text drawn at a 3D view's upper left, clear of its toolbar and of the view's own text.
    With Region Overlap (Blender's default) the toolbar lies over the view: its width is added (1, 2 columns or
    with names); without it the view starts after the toolbar. The statistics overlay, when shown, pushes the text
    down below it. top: px from the region's top at UI scale 1."""
    area, region = context.area, context.region
    scale = context.preferences.system.ui_scale
    x = 0
    if area is not None and context.preferences.system.use_region_overlap:
        for r in area.regions:
            if r.type == 'TOOLS' and r.width > 1:    # a hidden toolbar keeps a width of 1
                x = r.width
    y = region.height - top * scale
    ov = getattr(context.space_data, 'overlay', None)
    if ov is not None and ov.show_overlays and ov.show_stats:
        y -= 110 * scale
    return int(x + 24 * scale), int(y)


# the steps of a run's own preparation, as the bar names them
PREP_PHASES = {'imports': "Loading the solver", 'device': "Starting the GPU", 'model': "Building the cloth",
               'kernels': "Preparing the compute programs"}


def _draw_run_progress(layout, D):
    """The one row while a run goes: the compute programs built so far (a first run on this PC), the run's own
    preparation step in words (it only jumps between steps), the run's share done as a bar, else an empty row."""
    run = D.ZHILAN_OT_SimDress.running()
    shown = D.ZHILAN_OT_SimDress._shown if run else {}
    prep = D.run_preparing() if run else None
    built = D.run_kernels_built() if prep is not None else 0
    if built:
        # the modules built so far move the bar, which otherwise held at one step for the whole wait
        from ..core import kernel_cache as KC
        layout.progress(factor=min(built / KC.EXPECTED_MODULES, 0.97), type='BAR',
                        text=tx("Building the compute programs for this PC ({0})", built))
    elif prep is not None and prep[1] is not None:
        phase = prep[1][2]
        layout.label(text=tx(PREP_PHASES.get(phase, PREP_PHASES['imports'])), icon='SORTTIME')
    elif shown.get('frac') is not None and not shown.get('starting'):
        layout.progress(factor=shown['frac'], type='BAR', text=tx("{0:.0f} % of the run", shown['frac'] * 100))
    else:
        layout.label(text="", translate=False)

# While Simulate or Local Sim runs, only the values it reads as it runs take effect at once (core/recipe.live_params,
# solver _live_apply): gravity, an internal line's fold angle / direction / end taper, a folded seam's fold angle /
# direction (the seams folded when the run began, user 2026-11-22), a seam's On / Off, a piece's
# Active / Freeze, Strengthen and a whole piece's Elastic. Every other field is read when a run starts, so it is
# grayed while one of these runs, and the fields that act at once carry LIVE_ICON (user 2026-11-16: which values
# can be moved during Simulate was not visible). A new key in live_params needs its field marked here too. The marks and
# the gray are the whole message: the list of those fields under the run buttons came at the press and moved the
# panel down (user 2026-12-01).
LIVE_ICON = 'REC'
LIVE_STATES = ('active', 'freeze')
# the folds' fields come from core/fold_effect (when each fold field takes effect)
from ..core import fold_effect as _FE


def live_running():
    """True while Simulate or Local Sim runs (the runs that take changes as they go)."""
    from .. import dress as D
    return D.ZHILAN_OT_SimDress.running_button() in ('LIVE', 'LOCAL')


def live_icon(live):
    """LIVE_ICON for a field that acts at once while Live runs, else no icon."""
    return LIVE_ICON if live else 'NONE'


def _nedo_field(layout, props, spec, selected, key):
    pcs = S.piece_index(spec)
    row = layout.row(align=True)
    row.enabled = bool(selected)
    row.prop(props, key)
    try:
        if len({S.nedo_value(pcs[n], key) for n in selected}) > 1:
            row.label(text='混合')
    except ValueError as exc:
        layout.label(text=str(exc), icon='ERROR')


def draw_sequence_layers(layout, context, spec, run):
    p = context.scene.zhilan
    head, body = layout.panel('zhilan_sequence_layers', default_closed=True)
    head.label(text='顺序层')
    switch = head.row(align=True)
    switch.enabled = not run
    switch.prop(p, 'nedo_sequential', text='启用')
    if body is None:
        return
    body.enabled = not run
    delay = body.row()
    delay.enabled = p.nedo_sequential
    delay.prop(p, 'nedo_layer_seconds')
    body.label(text='小号先缝，稳定后进入下一层，跳过空层' if p.nedo_sequential else '未启用，各层会同时开始', icon='INFO')

    if spec.get('garments'):
        from ..core import bom_to_spec as BS
        groups = BS.garment_pieces(spec)
        if len(groups) > 1:
            title, group_box = body.panel('zhilan_sequence_groups', default_closed=True)
            title.label(text='按服装组选取')
            if group_box:
                labels = {g['id']: g['name'] for g in spec['garments']}
                rows = group_box.column(align=True)
                rows.operator_context = 'INVOKE_DEFAULT'
                for gid, members in groups.items():
                    label = labels.get(gid) or gid or '未分组'
                    op = rows.operator('zhilan.select_garment', text=f'{label} · {len(members)} 片',
                                       translate=False, icon='RESTRICT_SELECT_OFF')
                    op.garment = gid

    layers = {pc['name']: S.piece_layer(pc) for pc in spec['pieces']}
    selected = SEL.piece_selection(context, spec)[0]
    current = {layers[n] for n in selected}
    if selected:
        where = f'第 {next(iter(current))} 层' if len(current) == 1 else '混合层'
        body.label(text=f'已选 {len(selected)} 片 · {where}')
    else:
        body.label(text='请先在视图中选择裁片，可多选')
    if p.nedo_backend == 'GPU' and p.nedo_sequential:
        _nedo_field(body, p, spec, selected, 'nedo_follow')
        body.label(text='0 立即固定，-1 持续参与')
    buttons = body.column(align=True)
    buttons.enabled = bool(selected)
    buttons.label(text='分配到层号（镜像配对同步）')
    for first in (0, 5):
        row = buttons.row(align=True)
        for k in range(first, first + 5):
            op = row.operator('zhilan.sequence_layer', text=str(k), depress=current == {k})
            op.action, op.layer = 'SET', k

    from collections import Counter
    counts = Counter(layers.values())
    rows = body.column(align=True)
    rows.operator_context = 'INVOKE_DEFAULT'
    for k, count in sorted(counts.items()):
        row = rows.row(align=True)
        op = row.operator('zhilan.sequence_layer', text=f'选取第 {k} 层 · {count} 片',
                          icon='RESTRICT_SELECT_OFF')
        op.action, op.layer = 'SELECT', k
        if k:
            op = row.operator('zhilan.sequence_layer', text='归零')
            op.action, op.layer = 'CLEAR', k
    if any(counts):
        body.operator('zhilan.layers_to_zero', text='全部归零', icon='LOOP_BACK')


def draw_run(layout,context,status=True):
    if context.scene.zhilan.nedo_flat_object:
        from .. import flat_run
        return flat_run.draw(layout,context)
    from .. import dress as D
    from ..operators import fit_state as FS, elastic_edge as EE
    p=context.scene.zhilan
    spec=store.get(context)[0]
    if spec is None:
        return
    run=D.ZHILAN_OT_SimDress.running()
    g=D.garment(spec)
    layout.use_property_decorate=False
    FS.draw(layout,context)
    row=layout.row(align=True)
    row.scale_y=1.48
    row.operator_context='INVOKE_DEFAULT'
    op=row.operator('zhilan.dress',text='停止并保留' if run else '开始模拟',
                    icon='PAUSE' if run else 'PLAY',depress=bool(run))
    op.mode=op.button='LIVE'
    manual=False
    if not run or run in D.LIVE_MODES:
        active=D.ZHILAN_OT_SimDress._active_instance
        manual=getattr(active,'_manual_drag',False)
        drag=layout.row(align=True)
        drag.scale_y=1.25
        drag.operator('zhilan.toggle_manual_drag',text='退出手动拖拽' if manual else '手动拖拽',
                      icon='VIEW_PAN',depress=manual)
    q=layout.row(align=True)
    q.enabled=not run
    q.prop(p,'nedo_backend',expand=True)
    q=layout.row(align=True)
    q.enabled=not run
    q.prop(p,'nedo_mode',expand=True)
    if p.nedo_backend == 'CPU':
        layout.label(text='CPU 预览：此模式与 NeDO 物理模型不同',icon='INFO')
        if p.nedo_tack or p.nedo_pattern_bands:
            layout.label(text='请关闭接触固定与自动闭环回缩',icon='ERROR')
    options=layout.row(align=True)
    options.prop(p,'live_gravity',text='重力',toggle=True,icon='FORCE_FORCE')
    options.prop(p,'nedo_stabilize',toggle=True,icon='MOD_SMOOTH')
    if run:
        if manual:
            b=active._brush
            layout.label(text='左键拉布 · 右键退出',icon='MOUSE_LMB')
            layout.label(text=f'滚轮半径 {b.radius_mm} mm',icon='MOUSE_MMB')
            layout.label(text=f'Shift + 滚轮力度 {b.strength:.1f}×',icon='FORCE_FORCE')
        else:
            layout.label(text='点手动拖拽即可拉布',icon='MOUSE_LMB')
    if status and (run or p.dress_status):
        draw_run_status(layout,context,spec)
    from . import parts
    parts.draw(layout, context)
    if not run:
        openings=EE.opening_edges(spec)
        if openings:
            EE.button(layout,spec,openings,'ALL_OPEN')
    draw_sequence_layers(layout, context, spec, run)
    head,body=layout.panel('zhilan_fit_options',default_closed=True)
    head.label(text='弹性与贴合')
    if body:
        body.enabled=not run
        body.prop(p,'nedo_paper_rest',text='按二维纸样原长受力')
        if p.nedo_backend == 'GPU':
            selected = SEL.piece_selection(context, spec)[0]
            body.label(text=f'已选 {len(selected)} 片 · 镜像配对同步' if selected else '选择裁片调整抗拉与保形，可多选')
            _nedo_field(body, p, spec, selected, 'nedo_tension')
            _nedo_field(body, p, spec, selected, 'nedo_piece_support')
            body.label(text='局部保形适用于预摆出弧度的裁片')
        if p.nedo_backend=='CPU':
            body.prop(p,'nedo_body_recovery_mm')
            if p.nedo_sequential:
                body.prop(p,'nedo_ordered_radial')
                if p.nedo_ordered_radial:
                    body.prop(p,'nedo_radial_center_mm')
        body.prop(p,'nedo_pattern_bands')
        body.prop(p,'nedo_tack')
        row=body.row(align=True)
        row.prop(p,'nedo_grip')
        row.prop(p,'nedo_kinetic')
        body.prop(p,'nedo_support',slider=True)
        body.prop(p,'floor',text='地面碰撞')
    head,body=layout.panel('zhilan_sim_more',default_closed=True)
    head.label(text='版型、缓存与工具')
    if body:
        col=body.column(align=True)
        col.enabled=not run
        col.operator('zhilan.fit_mark',icon='PINNED')
        row=col.row(align=True)
        row.prop(p,'follow_edits',text='跟随版型',toggle=True)
        row.operator('zhilan.sync_3d',text='同步',icon='FILE_REFRESH')
        draw_fix_by_hand(body,context,g,enabled=not run)
        from ..garment import nedo_pins
        nedo_pins.draw(col,context,compact=True)
        draw_frames_rows(body,context)
        body.label(text='拖拽中平滑    Shift + 左键')
        row=body.row(align=True)
        row.prop(p,'stroke_radius_len',text='半径')
        row.prop(p,'stroke_strength',text='力度')
        from . import tool_tab as TT
        sub=TT.fold(body,'zhilan_runs','模拟记录')
        if sub is not None:
            draw_run_log(sub,context)
def _run_button(row, run, btn, mode, text, icon):
    """Simulate's button: Stop while it runs (pressed), off while another runs."""
    sub = row.row(align=True)
    sub.enabled = run is None or btn == mode
    op = sub.operator("zhilan.dress", text="Stop" if btn == mode else text,
                      icon='PAUSE' if btn == mode else icon, depress=btn == mode)
    op.mode, op.button = mode, mode


def draw_hidden_note(layout, context, spec):
    """'n hidden (still simulated)', when pieces of this garment are hidden in 3D (piece_hide)."""
    from ..operators import piece_hide as PH
    k = len(PH.names(context.scene, spec)) if spec is not None else 0
    if not k:
        return
    # the count only: showing them is select + Hide, as the states (user 2026-11-29); Alt+H shows all
    layout.label(text=tx("{0} hidden (still simulated)", k), icon='HIDE_ON')


def draw_hide_buttons(layout, piece=None, context=None):
    """One Hide button for the selected pieces, pressed again it shows them: the same way as the state buttons (select,
    press; Invert Selection for the others), red while the selection is part hidden (user 2026-11-29). Hide Others and
    Show All stay as the keys Shift+H and Alt+H in the viewport."""
    hidden = mixed = False
    if context is not None:
        from ..operators import piece_hide as PH
        from .. import store as ST_
        from ..tools import selection as SEL_
        spec_ = ST_.get(context)[0]
        want = {piece} if piece else set(SEL_.pieces(context))
        if spec_ is not None and want:
            got = want & PH.names(context.scene, spec_)
            hidden, mixed = got == want, bool(got) and got != want
    row = layout.row(align=True)
    row.alert = mixed
    if piece:
        row.operator("zhilan.hide_piece", text="Hide", icon='HIDE_ON' if hidden else 'HIDE_OFF',
                     depress=hidden).piece = piece
    else:
        row.operator("zhilan.hide_pieces", text="Hide", icon='HIDE_ON' if hidden else 'HIDE_OFF',
                     depress=hidden)


def draw_frames_rows(layout, context):
    """Keep Simulate Frames and Delete Frames, the first rows of the run's Settings (user 2026-11-29: one switch for
    what a run leaves on the timeline; whether Fix This Frame shows and whether a run can be played back are both
    this). Delete Frames is gray with no frames and asks first. Names from dress's table."""
    from .. import dress as D
    prefs = D.addon_prefs(context)
    col = layout.column(align=True)
    if prefs is not None:
        opt=col.row(align=True)
        opt.enabled=D.ZHILAN_OT_SimDress.running() is None
        opt.prop(prefs,'keep_frames',text='保留时间轴动画')
    sub = col.row(align=True)
    sub.enabled = D.ZHILAN_OT_SimDress.running() is None
    sub.operator("zhilan.delete_cache", text=D.DELETE_FRAMES_NAME, icon='TRASH')


def draw_saved_runs(layout, context):
    """This file's run folders (user 2026-11-22): how much they take, and the older runs deleted now. Named Saved Runs
    / Delete Old Runs (user 2026-11-29: "Runs" read as the run button), apart from Delete Frames."""
    from .. import dress as D
    from ..runtime import blend_record as BR
    mb, old = BR.usage()
    row = layout.row(align=True)
    row.label(text=tx(D.SAVED_RUNS_TEXT, mb) if mb is not None else tx(D.SAVED_RUNS_MEASURING), icon='DISK_DRIVE')
    sub = row.row(align=True)
    sub.enabled = D.ZHILAN_OT_SimDress.running() is None and bool(old)
    sub.operator("zhilan.clean_up_runs",
                 text=tx(D.DELETE_OLD_RUNS_TEXT, old) if old else tx(D.DELETE_OLD_RUNS_NAME), icon='BRUSH_DATA')
    # Check Start Shapes left this row (user 2026-11-23): Placement > Diagnose reports the same lines


def draw_fix_by_hand(layout, context, g, enabled=True):
    """Fix This Frame (Sculpt Mode) and its Edit Mode button, only while the garment's frames play: with no frames its
    mesh is its shape and Sculpt works on it as it is (REVIEW_fable_edit_frame_ux_2026-11-02 A, D). Red while the
    garment is in Sculpt / Edit Mode with its frames on (B: the hand edits do not show then)."""
    from .. import dress as D
    if g is None or not any(m.type == 'MESH_CACHE' and m.show_viewport for m in g.modifiers):
        return
    row = layout.row(align=True)
    row.enabled = enabled
    row.alert = D.frames_hide_edits(context)
    row.operator("zhilan.edit_frame", text=D.FIX_FRAME_NAME, icon='SCULPTMODE_HLT').mode = 'SCULPT'
    row.operator("zhilan.edit_frame", text="", icon='EDITMODE_HLT').mode = 'EDIT'


def _wrap_width(context):
    """Characters per line at the region's width (the sidebar ~270 px: 38)."""
    r = context.region
    return max(18, int(r.width / (7.0 * context.preferences.system.ui_scale))) if r else 40


def draw_run_status(layout, context, spec):
    """Under the run buttons (user 2026-10-20, the Dress panel gone): the pieces not placed, the run's share done
    as a bar, the status line (the log is under Settings, draw_run_log)."""
    import textwrap
    from .. import dress as D
    from ..core import spec as S
    props = context.scene.zhilan
    on = [pc['name'] for pc in spec['pieces'] if pc.get('enabled', True)]
    placed = set(spec.get('placement', {}))
    for a, b in S.placement_pairs(spec):
        if a in placed or b in placed:
            placed.update((a, b))
    unplaced = [nm for nm in on if nm not in placed]
    if unplaced:
        layout.label(text=tx("Skipping {0} unplaced", len(unplaced)), icon='INFO')
    run = D.ZHILAN_OT_SimDress.running()
    if props.dress_status:
        # wrapped to the region width: an anomaly stop reads "stage 3: anomaly at the end: ... (13 stitches)". A run
        # that ended well shows its first part (and its anomalies); the rest is the same every time and is under
        # Settings (D.status_brief). Errors, refusals and a running run's line stay whole
        col = layout.column(align=True)
        brief = D.status_brief(props.dress_status, props)
        status = brief or MSG.status(props)
        for line in wrap(status, _wrap_width(context)):
            col.label(text=line, icon='CHECKMARK' if brief and line == status else 'NONE', translate=False)


def draw_run_log(body, context):
    """Under Settings > Log and Saved Runs: the whole status when the panel shows it short, Log, and the saved runs.
    The log's last lines are not drawn (user 2026-11-29: the log stays in English, so they put English in the panel;
    Log opens all of it)."""
    from .. import dress as D
    props = context.scene.zhilan
    n = _wrap_width(context)
    if D.status_brief(props.dress_status, props):
        col = body.column(align=True)
        for line in wrap(MSG.status(props), n):
            col.label(text=line, translate=False)
    body.operator("zhilan.log", text=tx("Log"), icon='TEXT')
    draw_saved_runs(body, context)


class ZHILAN_PT_SimMissing(bpy.types.Panel):
    """The deleted piece objects, above every panel of the tab and only while there are some: no header to fold it
    away (Setup is often folded)."""
    # user 2026-10-27
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "织岚"
    bl_label = "Deleted Pieces"
    bl_options = {'HIDE_HEADER'}

    @classmethod
    def poll(cls, context):
        from ..views import pattern_view as PV
        spec = store.get(context)[0]
        return spec is not None and not PV.integrity(context, spec)['ok']

    def draw(self, context):
        draw_missing_pieces(self.layout, context, store.get(context)[0])


class ZHILAN_PT_SimLegacyOwner(bpy.types.Panel):
    """An unresolved saved 3D result must not silently look like an absent result."""
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "织岚"
    bl_label = "Garment Ownership"
    bl_options = {'HIDE_HEADER'}

    @classmethod
    def poll(cls, context):
        from ..garment import legacy_garment
        return bool(legacy_garment.notices(context))

    def draw(self, context):
        from ..garment import legacy_garment
        box = self.layout.box()
        box.alert = True
        entries = legacy_garment.notices(context)
        width = max(16, _wrap_width(context) - 8)  # box padding and the leading warning icon
        for i, line in enumerate(wrap(tx("A garment result has unclear ownership"), width)):
            box.label(text=line, icon='ERROR' if i == 0 else 'NONE')
        for name, reason in entries[:3]:
            for line in wrap(name + ': ' + tx(reason), width):
                box.label(text=line)
        if len(entries) > 3:
            box.label(text=tx("{0} more garment result(s)", len(entries) - 3))
        for line in wrap(tx("Check the original result folder and pattern, then recheck ownership"), width):
            box.label(text=line)
        box.operator("zhilan.recheck_garment_owner", icon='FILE_REFRESH')


def draw_bom_box(layout, context):
    """The BOM's actions in one box: Import BOM; for a BOM garment, whether the FBX exported with it decided the seams
    (or why not, with the seams the import switched off) and Update Seams / Add FBX. Where the FBX has to be is in
    Import BOM's tooltip and dialog (operators.DRAPE_HELP), not drawn here before a BOM is read."""
    from ..operators.garment import DRAPE_HELP, drape_note_text
    box = layout.box()
    box.label(text_ctxt=CTX, text="BOM", icon='FILE')
    box.operator("zhilan.import_bom", icon='IMPORT')
    spec, _ = store.get(context)
    width = _wrap_width(context)
    if spec is None or not S.from_bom(spec):
        return          # where the FBX has to be: Import BOM's tooltip and dialog, not the panel (user 2026-11-29)
    dr = spec['source'].get('drape')
    col = box.column(align=True)
    if dr:
        near = len(dr.get('near') or {})
        found, total = dr.get('seams', 0), len(dr.get('pairs', {}))
        text = tx("FBX: {0} / {1} seams", found, total) + (tx(", {0} apart (off)", near) if near else "")
        col.label(text=text, translate=False, icon='CHECKMARK' if found == total and not near else 'INFO')
    else:
        for i, ln in enumerate(wrap(drape_note_text(spec), width)):
            col.label(text=ln, translate=False, icon='INFO' if i == 0 else 'BLANK1')
        why = (spec['source'].get('drape_note') or {}).get('why', 'none')
        hint = DRAPE_HELP[1] if why in ('none', 'several') else DRAPE_HELP[2] if why == 'unmatched' else None
        if hint:
            for ln in wrap(tx(hint), width):
                col.label(text=ln, translate=False, icon='BLANK1')
    row = box.row(align=True)
    row.operator("zhilan.seams_from_bom", icon='FILE_REFRESH')
    row.operator("zhilan.read_drape", text=tx("Replace FBX") if dr else tx("Add FBX"), translate=False,
                 icon='IMPORT')


class ZHILAN_PT_SimMain(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "织岚"
    bl_label = "织岚"

    def draw(self, context):
        layout = self.layout
        props = context.scene.zhilan
        spec,_=store.get(context)
        if spec is None:
            from ..views.thickness_preview import exported_pieces
            from ..operators.parts import wardrobe
            root = wardrobe(context.scene)
            if root is not None or exported_pieces(context.scene):
                from . import parts
                parts.draw(layout, context, wardrobe=root)
                layout.separator()
        if spec is not None:
            row=layout.row(align=True)
            row.operator_menu_enum('zhilan.switch_garment','garment',text='服装' if spec['name']=='Garment' else spec['name'],translate=False,icon='MOD_CLOTH')
            row.operator('zhilan.work_screen',text='',icon='WORKSPACE')
            draw_run(layout,context)
            from . import mesh_budget_ui
            mesh_budget_ui.draw(layout, context, spec)
            head,body=layout.panel('zhilan_pattern_file',default_closed=True)
            head.label(text='制版与导入')
            if body is None:
                return
            layout=body
        row=layout.row(align=True)
        row.prop(props,'pattern_tools',text='制版工具',icon='TOOL_SETTINGS')
        row.operator("zhilan.work_screen",text='工作区',icon='WORKSPACE')
        moved = context.screen.get('ac9_view_moved', 0) if context.screen else 0
        if moved:   # the Outliner is not on the Work Screen, so the move is said here (user 2026-11-17)
            text = tx("Moved {0} object(s) from directly under the Scene Collection into \"{1}\"",
                      moved, context.screen.get('ac9_view_moved_into', ''))
            for i, line in enumerate(wrap(text, _wrap_width(context))):
                layout.label(text=line, icon='INFO' if i == 0 else 'BLANK1')
        warning = context.screen.get('ac9_view_warning', '') if context.screen else ''
        if warning:
            box = layout.box()
            for entry in warning.splitlines():
                for i, line in enumerate(wrap(entry, _wrap_width(context))):
                    box.label(text=line, icon='ERROR' if i == 0 else 'NONE')
        draw_units(layout, context)
        # the garment's files (user 2026-10-21: New Garment and the DXF in and out are Setup's; SVG in 2026-10-31)
        layout.operator("zhilan.new_pattern", icon='FILE_NEW')
        row = layout.row(align=True)
        row.operator("zhilan.import_dxf", icon='IMPORT')
        row.operator("zhilan.export_dxf", icon='EXPORT')
        layout.operator("zhilan.import_svg", icon='IMPORT')
        # BOM: its own box, the import, why the seams were or were not decided by the FBX, and the two later steps
        # (user 2026-11-29: the BOM actions were spread over Setup and the FBX not read was never said)
        draw_bom_box(layout, context)
        col = layout.column(align=True)                    # the mesh by eyedropper or name (empty: the active one)
        col.prop(props, "from_mesh_object", text="Mesh")
        col.operator("zhilan.from_mesh", icon='MESH_DATA')
        spec, _ = store.get(context)
        if store.text(context) is not None and spec is None:
            box = layout.box()
            box.alert = True
            box.label(text_ctxt=CTX, text="The spec text is not valid JSON", icon='ERROR')
            box.label(text=(store.error() or '')[:80])
            layout.operator("zhilan.refresh", icon='FILE_REFRESH')
            return
        if spec is None:
            layout.label(text_ctxt=CTX, text="No pattern yet", icon='INFO')
            return
        on = sum(1 for pc in spec['pieces'] if pc.get('enabled', True))
        col = layout.column(align=True)
        # a menu, not the Text field: picking a garment must also show its pieces (zhilan.switch_garment)
        col.label(text=tx("{0}: {1} / {2} pieces on", spec['name'], on, len(spec['pieces'])), icon='MESH_GRID')
        draw_garments(layout, spec)
        draw_overlay_switch(layout.row(align=True), props)
        # handing the dressed garment on to the next tool is not a setting of a run (user 2026-11-23): at Setup's foot
        layout.separator()
        layout.operator("zhilan.export_retopo",text="发送至 AC9 Cloth Retopo",icon="EXPORT")


class ZHILAN_PT_SimBody(bpy.types.Panel):
    """Who the garment is dressed on: the body (one per scene, across garments), the guides found on it and, folded
    under it, its measurements. Right under Setup, so a first garment is Setup and this panel only (user 2026-11-28,
    REVIEW_fable_first_run_flow_2026-11-27: Add Avatar was in the folded Measure panel at the foot of the tab, the body
    field and Detect Guides in Placement)."""
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "织岚"
    bl_label="人体与定位"
    bl_options={"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        props = context.scene.zhilan
        row = layout.row(align=True)
        row.prop(props, "body")
        if props.body is not None:      # Blender's eyedropper shows only in the empty field: ours when it is set
            row.operator("zhilan.pick_object", text="", icon='EYEDROPPER').prop = "body"
        # the add-on's own avatar, one kind for now: a body of the user's own is the usual way (user 2026-11-28)
        layout.operator("zhilan.add_avatar", icon='OUTLINER_OB_ARMATURE')
        spec = store.get(context)[0]
        if spec is None:
            return                      # the guides are the garment's: none to find before a garment is there
        from ..garment import placement as PL
        state = PL.guide_state(context, spec)
        row = layout.row(align=True)
        # found by themselves once a garment and a body are both there (placement.auto_guides); the button makes the
        # six again, e.g. after they were removed or the body was moved or changed (user 2026-12-11: one full row)
        row.operator("zhilan.detect_guides", icon='MESH_CYLINDER')
        if state == 'missing':
            draw_state(layout, context, tx("No guides: Rebuild Auto Guides, or add one"), icon='ERROR')
        elif state == 'other':
            # placed pieces keep the guides they were placed on (user 2026-11-28 b-3)
            draw_state(layout, context, tx("Guides are from {0}: Rebuild Auto Guides to use this body",
                                           (spec.get('body') or {}).get('object', '')), icon='ERROR')
        elif state == 'ok':
            layout.label(text=tx("{0} guides", len(spec.get('guides', {}))), icon='CHECKMARK')
        draw_guide_tools(layout, context, spec)


def draw_guide_tools(layout, context, spec):
    """The guides: shown, edited, added (between two points on the body, at the 3D cursor), removed. In the Body
    panel with Detect, the guides' other way in (user 2026-12-10: they were in Placement, now 3D Placement). Add from
    Bones stays an operator (F3) and is not shown: the work screen hides the armature its bones are chosen on (user
    2026-12-10 b-1)."""
    props = context.scene.zhilan
    from ..operators import guide_edit as GE
    row = layout.row(align=True)
    row.prop(props, "show_guides", text="", icon='HIDE_OFF')
    if not GE.editing():
        row.operator("zhilan.edit_guides", icon='OBJECT_ORIGIN')
        return
    # editing: Done large and red, so it is not forgotten (user 2026-12-11); the tools' headers say it too
    row.alert = True
    row.scale_y = 1.6
    row.operator("zhilan.edit_guides", text="Done", icon='CHECKMARK')
    # the cylinders' left / right mirror only while they are edited: it was taken for the pieces' (Fable
    # review 2026-10-14, a user placing a raglan)
    layout.prop(props, "guide_mirror", text="L/R together", toggle=True, icon='MOD_MIRROR')
    # guides a person adds beside the six found on the body (user 2026-12-08, 2026-12-10): only while editing,
    # since a guide added is always adjusted next (user 2026-12-11)
    row = layout.row(align=True)
    row.operator("zhilan.add_guide_points", icon='CURVE_PATH')
    row.operator("zhilan.add_guide_cursor", icon='PIVOT_CURSOR')
    if spec.get('guides'):
        layout.operator("zhilan.remove_guide", icon='X')


def draw_units(layout, context):
    """Units: mm / cm / m / in, one pressed: every length on the screen in it (user 2026-11-11). The particle
    distance stays mm."""
    from .. import units
    row = layout.row(align=True)
    row.label(text_ctxt=CTX, text="Units")
    cur = units.current(context)
    for key, label, _sy, _lu in units.CHOICES:
        row.operator("zhilan.set_units", text=label, depress=(cur == key)).unit = key


def draw_garments(layout, spec):
    """One row per garment of 2 pieces or more: its name and size (click: select its pieces, Shift: add them), a
    rename button; the pieces alone in one row. Orange: split by the layout, not sure (user 2026-10-25, DECISIONS
    cloth-sim-bom-seams-per-garment-2026-10-25)."""
    from ..core import bom_to_spec as BS
    G = BS.garment_pieces(spec)
    if len(G) < 2:
        return
    info = {g['id']: g for g in spec.get('garments', [])}
    col = layout.column(align=True)
    alone = 0
    for gid, names in G.items():
        if len(names) == 1:
            alone += 1
            continue
        g = info.get(gid, {})
        row = col.row(align=True)
        row.alert = bool(g.get('check'))
        on = sum(1 for pc in spec['pieces'] if pc['name'] in set(names) and pc.get('enabled', True))
        op = row.operator("zhilan.select_garment", icon='STICKY_UVS_LOC',
                          text=f"{g.get('name', gid) or tx('(no garment)')} ({on}/{len(names)})", translate=False)
        op.garment = gid
        row.operator("zhilan.rename_garment", text="", icon='GREASEPENCIL').garment = gid
    if alone:
        col.operator("zhilan.select_garment", icon='STICKY_UVS_DISABLE',
                     text=tx("Pieces alone ({0})", alone)).garment = BS.ALONE
    # fix a wrong split: select the pieces that belong apart and make them a garment (user 2026-10-30)
    col.operator("zhilan.garment_from_selection", icon='ADD')


_twin_cache = {'key': None, 'apart': []}


def twins_apart(spec):
    """Twin pairs whose outlines are no longer mirror images: pattern_build then meshes them apart (quietly)."""
    if _twin_cache['key'] != store._cache['key']:
        from ..core import draft as D
        from ..core import spec as S
        apart = []
        for a, b in S.twins(spec):
            try:
                if D.twin_corner_map(spec, a)[1] is None:
                    apart.append((a, b))
            except Exception:
                apart.append((a, b))
        _twin_cache.update(key=store._cache['key'], apart=apart)
    return _twin_cache['apart']


class ZHILAN_PT_SimDraft(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "织岚"
    bl_label="纸样编辑"
    bl_options={"DEFAULT_CLOSED"}
    bl_translation_context = CTX

    def draw(self, context):
        layout = self.layout
        # the flat pattern view is the Work Screen's (user 2026-10-21: the Pattern View button is no longer needed);
        # New Garment and the DXF are in Setup
        row = layout.row(align=True)        # the length unit is Setup's (user 2026-11-11); the snapping stays here
        from ..tools import shape_tool as ST
        ST.draw_snap_settings(context, row)
        spec, _ = store.get(context)
        from .. import dress as _D
        exp = _D.experimental(context)
        # the toolbar is where a tool is picked: its buttons here are one folded list, closed until opened (user
        # 2026-12-11, DECISIONS cloth-sim-panel-roles-2026-12-11: they were in the way of the toolbar's own)
        tools_head, tools_body = layout.panel("zhilan_pattern_tools", default_closed=True)
        tools_head.label(text_ctxt=CTX, text="Tools", icon='TOOL_SETTINGS')
        if tools_body is not None:
            draw_tool_buttons(tools_body, context, exp)
        if spec is not None and exp:                    # buttons (user 2026-10-22: out of their own panel)
            from . import button_ui as BU
            BU.draw_tools(layout, context, spec)
        elif spec is not None and spec.get('buttons'):  # kept in the file and simulated, their tools hidden: say so
            col = layout.column(align=True)
            col.label(text=tx("Buttons: {0} (Experimental Features to edit)", len(spec['buttons'])), icon='EXPERIMENTAL')
        # what is done to the selected pieces is the Tool tab's Actions and the right-click menu (Mirror Copy,
        # Duplicate, Delete were here: user 2026-12-11, the sidebar keeps what is done before selecting)
        apart = twins_apart(spec) if spec else []
        if apart:
            box = layout.box()
            box.alert = True
            box.label(text=tx("{0} left / right pair(s) no longer mirror images", len(apart)), icon='ERROR')
            for a, b in apart[:3]:
                box.label(text=tx("    {0}  /  {1}", a, b))
            box.label(text_ctxt=CTX, text="Delete one and Mirror Copy the other to make them match")
        draw_keys(layout, context)
        # Simulate is in the Run panel (user 2026-10-14: one place for the run buttons)


def draw_tool_buttons(layout, context, exp):
    """The pattern tools' buttons by what they make (user 2026-10-21); a tool's button shows pressed while it is the
    active tool, and pressed again goes back to Whole Pieces (user 2026-10-14 / 10-21 / 11-17)."""
    from . import toolbar as TB
    row = layout.row(align=True)        # the two pattern tools (user 2026-10-28, DECISIONS cloth-sim-transform-edit-split)
    TB.tool_button(row, context, "zhilan.transform_pattern_tool", "Whole Pieces", 'ORIENTATION_GLOBAL')
    TB.tool_button(row, context, "zhilan.edit_pattern_tool", "Edit Pieces", 'RESTRICT_SELECT_OFF')
    # Update Seams is a labeled button in Setup's BOM box; manual regrouping remains available through F3.
    for title, tools in (
            ("Piece", (("draw_piece_tool", "Draw", 'MESH_DATA'), ("rect_tool", "Rectangle", 'MESH_PLANE'),
                       ("ellipse_tool", "Ellipse", 'MESH_CIRCLE'))),
            ("Internal", (("draw_line_tool", "Line", 'IPO_LINEAR'), ("internal_rect_tool", "Rectangle", 'MESH_PLANE'),
                          ("internal_ellipse_tool", "Ellipse", 'MESH_CIRCLE'))),
            ("Seams", (("edit_seams_tool", "Edit Seams", 'RESTRICT_SELECT_OFF'), ("add_seam_tool", "Add Seam", 'ADD'),
                       ("add_seam_mn_tool", "Add M:N", 'ADD'))),
            # buttons: two tools as the seams' (user 2026-11-29, DECISIONS cloth-sim-buttons-tools-2026-11-29),
            # with Experimental Features only (user 2026-11-29: not tried in the simulation yet)
            ) + ((("Buttons", (("edit_buttons_tool", "Edit Buttons", 'RESTRICT_SELECT_OFF'),
                                ("add_button_tool", "Add Buttons", 'ADD'))),) if exp else ()):
        col = layout.column(align=True)
        row = col.row()
        row.label(text=tx(title))
        for i in range(0, len(tools), 2):
            row = col.row(align=True)
            for tid, text, icon in tools[i:i + 2]:
                TB.tool_button(row, context, "zhilan." + tid, tx(text), icon)


def draw_keys(layout, context):
    """Every key of Edit Pieces, closed until opened: the tool's header shows only the keys for what is under the
    cursor (user 2026-10-23, Fable review REVIEW_fable_tool_hints_2026-10-23)."""
    from ..tools import draft_tool as DT
    head, body = layout.panel("zhilan_pattern_keys", default_closed=True)
    head.label(text_ctxt=CTX, text="Keys", icon='EVENT_K')
    if body is None:
        return
    n = max(12, _wrap_width(context) - 12)
    col = body.column(align=True)
    from ..core import tool_policy as TP
    common = tuple((k, what) for k, what, _, _ in TP.COMMON_KEYS) + (("right-click", "the menu of what is under the cursor"),)
    for title, keys in (("Every Zhilan tool", common), ("Whole Pieces", DT.TRANSFORM_KEYS), ("Edit Pieces", DT.ALL_KEYS)):
        col.label(text=tx(title))
        for key, what in keys:
            for i, ln in enumerate(wrap(tx(what), n)):
                sp = col.split(factor=0.3, align=True)
                sp.label(text_ctxt=CTX, text=(tx(key) if key in ("click", "drag", "right-click") else key) if i == 0 else "")   # a letter as is
                sp.label(text=ln)
    # the other tools: their whole key line (the headers show one short hint each, user 2026-11-29)
    from . import toolbar as TB
    col.separator()
    for tool, keys in TB.KEYS.items():
        col.label(text=tx(TB.NAMES.get(tool, "Tape Around (one point)")), translate=False)
        for ln in wrap(tx(keys), n):
            col.label(text=ln, translate=False)


def draw_seam_list(layout, context, spec):
    """The seam count and the list. A list only shows and picks: Edit Seams / Add Seam and Seams from BOM are in the
    Pattern panel (user 2026-10-21)."""
    props = context.scene.zhilan
    n_flag = sum(1 for sm in spec['seams'] if sm.get('check'))
    row = layout.row()
    row.label(text_ctxt=CTX, text=tx("{0} seams", len(spec['seams'])) + (tx(", {0} to check", n_flag) if n_flag else ""))
    row.prop(props, "seams_selected_only", text="", icon='RESTRICT_SELECT_OFF')
    layout.template_list("ZHILAN_UL_SimSeams", "", props, "seams", props, "seam_index", rows=8)


def draw_seam_attrs(layout, context, spec, act, viewport=True):
    """The selected seam: its sides, lengths, Match length, Flip, On/Off, Confirm, Delete. viewport: drawn in a 3D
    view (the sidebar), where Move A / B can pick the new place; the Properties editor has no viewport to click in"""
    props = context.scene.zhilan
    from ..core import seam_edit as SE
    sel = store.selected_seams(context, spec)
    L = live_running()               # Live takes On / Off as it runs (and a folded seam's angle)
    if len(sel) > 1:                # several picked (Shift+click): only what acts on all of them
        layout.label(text=tx("{0} seams selected", len(sel)), icon='RESTRICT_SELECT_OFF')
        layout.label(text_ctxt=CTX, text=", ".join(sm['id'] for sm in sel[:6]) + (" ..." if len(sel) > 6 else ""))
        row = layout.row(align=True)
        row.operator("zhilan.seam_edit", text="On" if not act.get('enabled', True) else "Off",
                     icon=LIVE_ICON if L else 'CHECKBOX_HLT').action = 'TOGGLE'
        sub = row.row(align=True)
        sub.enabled = not L
        sub.operator("zhilan.seam_edit", text="Delete", icon='TRASH').action = 'DELETE'
        layout.label(text_ctxt=CTX, text="Shift+click: add / take out", icon='INFO')
        return
    n_st = len(SE.stretches(spec, act))
    layout.label(text_ctxt=CTX, text=tx("Seam {0}", act['id']) + (tx("  (M:N, {0} stretches)", n_st) if n_st > 1 else ""))
    if act.get('check'):
        # what happened and what to do (core/seam_checks), wrapped to the region's width. A seam the import switched
        # off itself is a caution, not an error: a tester read the red flag as broken data (user 2026-11-29)
        from ..core import seam_checks as SC
        n = max(18, int(context.region.width / (7.0 * context.preferences.system.ui_scale))) if context.region else 40
        col = layout.column(align=True)
        auto_off = SC.kind(act['check']) in SC.AUTO_OFF
        col.alert = not auto_off
        lines = [ln for s in SC.describe(act['check']) for ln in wrap(s, n)]
        for i, ln in enumerate(lines[:6]):
            col.label(text=ln, translate=False, icon=('INFO' if auto_off else 'ERROR') if i == 0 else 'BLANK1')
    dup = SE.duplicates(spec, act)
    if dup:
        # the same two lines sewn by another seam too (user 2026-10-14: an underarm carried twice, its copy drawn
        # straight over the round one)
        col = layout.column(align=True)
        col.alert = True
        col.label(text=tx("Same lines as {0}", ', '.join(dup[:3])), icon='ERROR')
        col.label(text_ctxt=CTX, text="(a duplicate: delete one)", icon='BLANK1')
    it = props.seams[props.seam_index]
    lab = {pc['name']: pc.get('label') for pc in spec['pieces']}
    # one line a side: the piece and its length, the difference on B's (user 2026-11-29: the edge numbers and the
    # parameters read as noise; the pattern carries the A / B tags)
    for k, Ln in (('a', it.len_a), ('b', it.len_b)):
        sd = act[k]
        nm = lab.get(sd['piece']) or sd['piece']
        r = layout.row(align=True)
        r.label(text=k.upper() + "  " + nm, translate=False)
        val = U.fmt(context, Ln)
        if k == 'b':
            val += "  " + tx("diff {0}", U.fmt(context, abs(it.len_a - it.len_b)))
        sub = r.row()
        sub.alignment = 'RIGHT'
        sub.label(text=val, translate=False)
        if viewport:
            mv = r.row(align=True)
            mv.enabled = not L
            mv.operator("zhilan.seam_move_side", text="", icon='FORWARD').side = k
    if act.get('check'):
        c_ = layout.row()
        c_.enabled = not L
        c_.operator("zhilan.seam_edit", text="Confirm", icon='CHECKMARK').action = 'CONFIRM'
    if L:
        # Live takes On / Off as it runs; the rest waits for the run to end
        layout.operator("zhilan.seam_edit", text="On" if not act.get('enabled', True) else "Off",
                        icon=LIVE_ICON).action = 'TOGGLE'
    else:
        # the right-click menu's rows, one table (user 2026-11-29)
        from . import tool_tab as TT_
        TT_.draw_actions(layout, context, spec, [('seam', act['id'], 'a')])
    if props.nedo_backend == 'CPU':
        g = layout.column(align=True)
        g.enabled = not L and props.nedo_paper_rest
        g.label(text="抽褶缝边 · CPU 实验",icon='MOD_CLOTH')
        row = g.row(align=True)
        for side,text in (('none','普通'),('a','A 边'),('b','B 边')):
            op = row.operator("zhilan.seam_gather",text=text,depress=act.get('gather_side','none')==side)
            op.seam,op.side=act['id'],side
        if not props.nedo_paper_rest:
            g.label(text="需启用二维纸样原长")
    outer = layout
    layout = layout.column()         # the rest is read when a run starts
    layout.enabled = not L
    # which end of a closure is on top is the piece's Ends now (AC9 Piece > Placement, user 2026-11-22); a seam's
    # 'over' from an older file is still read while the piece has no Ends (closure.top_end)
    from . import dart_ui
    from .. import dress as _D
    dart_ui.draw_dart_rows(layout, context, spec, act, viewport)
    # the angle the two sides keep across the seam while simulated (user 2026-10-23), as on internal lines; on
    # every seam alike, a dart's or a one-piece sleeve's too (user 2026-10-23)
    # Live takes the angle and the direction of a seam folded when it began (user 2026-11-22, its fold hinges ease
    # to the new angle), not Turns nor a seam it began with unfolded
    folded = L and str(act['id']) in _D.ZHILAN_OT_SimDress.live_seam_folds()
    live_fold = _FE.live_now("ac9_seam_fold_angle", L, folded)
    # under the Simulation Properties heading, as on internal lines (the three line panels in one grammar, Fable
    # a-9 2026-11-29); what a running Live takes stays live, the rest grays
    ang = context.scene.ac9_seam_fold
    from . import tool_tab as TT_
    sb = TT_.fold(outer, "zhilan_seam_sim", "Simulation",
                  f"{abs(ang):.0f}°" if abs(ang) > 1e-6 else tx("Flat"), default_closed=False)
    later = outer.column()           # Experimental, below the heading
    later.enabled = not L
    if sb is None:
        _seam_experimental(later, context, spec, act)
        return
    layout = sb.column()
    layout.enabled = not L
    f = (sb if live_fold else layout).column()
    f.use_property_split = True
    f.use_property_decorate = False
    # an angle and Mountain / Valley, as on internal lines (user 2026-11-22: a signed angle did not say which way the
    # seam folds), seen from the face of the piece that turns (Turns)
    f.prop(context.scene, "ac9_seam_fold_angle", icon=live_icon(live_fold))
    if abs(context.scene.ac9_seam_fold) > 1e-6:
        f.row(align=True).prop(context.scene, "ac9_seam_fold_dir", expand=True)
    if live_fold:
        f = layout.column()
        f.use_property_split = True
        f.use_property_decorate = False
    if abs(context.scene.ac9_seam_fold) > 1e-6 and act['a']['piece'] != act['b']['piece']:
        # the piece that turns on the adjusted shape (user 2026-10-24: was the Fold button's Tab)
        f.row(align=True).prop(context.scene, "ac9_seam_fold_turn", expand=True)
        from ..operators import place_fold as PF
        PF.draw_why(f, context, PF.seam_turn(spec, act), PF.SEAM_KEY + act['id'])
    from ..core import attach as _AT
    if not _AT.ON_HOLD:
        _seam_attach_rows(layout, spec, act)
    _seam_experimental(later, context, spec, act)


def _seam_experimental(layout, context, spec, act):
    """How the seam is pulled (a test feature, the no-gravity stage of Phase Sim only): under its own folded
    Experimental heading (user 2026-11-29: it read as an ordinary setting)"""
    from .. import dress as _D
    if _D.experimental(context):
        head, body = layout.panel("zhilan_seam_experimental", default_closed=True)
        head.label(text_ctxt=CTX, text="Experimental", icon='EXPERIMENTAL')
        if body is not None:
            _seam_path_rows(body, spec, act)


def _sfold_get(self):
    spec = store.get(bpy.context)[0]
    act = store.active_seam(bpy.context, spec) if spec else None
    if act is None:
        return 0.0
    return float(next((f['deg'] for f in spec.get('folds', []) if f.get('seam') == act['id']), 0.0))


def _sfold_set(self, v):
    """A seam's fold in the spec ({'seam', 'deg'}, 0 removes it): core/recipe.seam_fold_deg gives the solver the
    rest angle of the hinges across it (per seam)."""
    context = bpy.context
    spec = store.get(context)[0]
    act = store.active_seam(context, spec) if spec else None
    if act is None or abs(v - _sfold_get(self)) < 1e-6:
        return
    from ..core import spec as S
    from ..views import overlay
    run = S.seam_run(spec, act)          # the seams continuing it in line take the same angle (the yoke's halves)
    old = {f['seam']: f for f in spec.get('folds', []) if f.get('seam') in run}
    folds = [f for f in spec.get('folds', []) if f.get('seam') not in run]
    if abs(v) > 1e-6:
        folds += [dict(old.get(r, {}), seam=r, deg=round(float(v), 2)) for r in run]
    store.put(context, dict(spec, folds=folds), keep=True, seams=False)       # only the folds change
    # folded on the adjusted shape already: folded again now, the same piece turning (user 2026-10-23)
    from ..operators import place_fold as PF
    PF.refold_seam(context, act['id'], float(v))
    overlay.invalidate()


def _sfangle_get(self):
    return abs(_sfold_get(self))


def _sfangle_set(self, v):
    _sfold_set(self, -abs(v) if _sfold_get(self) < 0 else abs(v))          # Mountain from flat


def _sfdir_get(self):
    return 1 if _sfold_get(self) < 0 else 0


def _sfdir_set(self, v):
    a = abs(_sfold_get(self))
    _sfold_set(self, -a if v == 1 else a)


def _sturn_items(self, context):
    spec = store.get(context)[0]
    act = store.active_seam(context, spec) if spec else None
    if act is None:
        return [('A', "A", ""), ('B', "B", "")]
    return [('A', act['a']['piece'][:16], "This piece turns over the seam on the adjusted shape"),
            ('B', act['b']['piece'][:16], "This piece turns over the seam on the adjusted shape")]


def _sturn_get(self):
    spec = store.get(bpy.context)[0]
    act = store.active_seam(bpy.context, spec) if spec else None
    if act is None:
        return 0
    from ..operators import place_fold as PF
    return 1 if PF.seam_turn(spec, act) == act['b']['piece'] else 0


def _sturn_set(self, v):
    context = bpy.context
    spec = store.get(context)[0]
    act = store.active_seam(context, spec) if spec else None
    if act is None or v == _sturn_get(self):
        return
    from ..operators import place_fold as PF
    turn = act['b']['piece'] if v == 1 else act['a']['piece']
    PF.write_angle(context, turn, PF.SEAM_KEY + act['id'], _sfold_get(self))
    PF.refold_seam(context, act['id'], _sfold_get(self), turn)
    from ..views import overlay
    overlay.invalidate()


def _seam_path_rows(box, spec, act):
    """How the seam is pulled together (TEST, core/seam_path.py): Straight / Round with the side, and the part"""
    from ..core import seam_path as SPATH
    pth = act.get('path')
    row = box.row(align=True)
    row.label(text=tx("Pull"))
    side = (pth or {}).get('side', 'auto')
    txt = tx("Straight") if not pth else tx("Round: {0}", tx(side.capitalize()))
    row.operator_menu_enum("zhilan.seam_path", "side", text=txt)
    if pth:
        gname, _g = SPATH.guide_of(spec, act)
        row = box.row(align=True)
        row.label(text_ctxt=CTX, text="Part")
        row.operator_menu_enum("zhilan.seam_path_part", "guide", text=gname or "none")
        if gname is None:
            box.label(text_ctxt=CTX, text="No body part: pulled straight", icon='ERROR')


def _seam_attach_rows(box, spec, act):
    """The tape on the body the seam is held to while simulated (core/attach.py): its name, and for how long"""
    att = next((a for a in spec.get('attach', []) if str(a.get('seam')) == str(act['id'])), None)
    row = box.row(align=True)
    row.label(text_ctxt=CTX, text="Tape")
    from ..tools.measure_tool import LABEL
    row.operator_menu_enum("zhilan.seam_attach", "tape", text=tx(LABEL.get(att['tape'], att['tape'])) if att else "None")
    if att:
        row = box.row(align=True)
        row.label(text=tx("Hold"))
        row.operator_menu_enum("zhilan.seam_attach_until", "until",
                               text="While sewing" if att.get('until') == 'sewn' else "To the end")


ROLE_ROWS = 24          # rows of the Piece Roles list (the uncertain ones first)


class ZHILAN_PT_SimRoles(bpy.types.Panel):
    """What each piece is (core/roles.py): it decides the stage the piece is sewn in. Reads the spec only (no proposal
    in draw)."""
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "织岚"
    bl_label = "Piece Roles"
    bl_options = {'DEFAULT_CLOSED'}

    @classmethod
    def poll(cls, context):
        # under Experimental Features (user 2026-11-22, DECISIONS cloth-sim-roles-auto-dressing-2026-11-22)
        from .. import dress as D
        return store.get(context)[0] is not None and D.experimental(context)

    def draw(self, context):
        from ..core import roles as RO
        layout = self.layout
        spec, _ = store.get(context)
        on = [p for p in spec['pieces'] if p.get('enabled', True)]
        set_ = [p for p in on if p.get('role_by')]
        ask = [p for p in on if p.get('role_ask')]
        g = (spec.get('garment') or {}).get('kind')
        layout.label(text_ctxt=CTX, text=(tx("{0}: ", tx(RO.GARMENTS.get(g, g))) if g else "") + tx("{0} / {1} set, {2} to check", len(set_), len(on), len(ask)))
        layout.operator("zhilan.propose_roles", icon='LIGHT')
        col = layout.column(align=True)
        for p in sorted(on, key=lambda p: (not p.get('role_ask'), p['name']))[:ROLE_ROWS]:
            # name | role | start (the third column, user 2026-11-02; As Placed, the usual case, greyed): the name
            # keeps the wider share so it is not cut more than with two columns
            sp = col.row(align=True).split(factor=0.42, align=True)
            nm = p['name'] if len(p['name']) <= 14 else p['name'][:7] + '..' + p['name'][-5:]
            sp.label(text=nm, icon='ERROR' if p.get('role_ask') else
                     ('USER' if p.get('role_by') == 'user' else 'BLANK1'))
            sp = sp.split(factor=0.5, align=True)
            sp.label(text_ctxt=CTX, text=tx(RO.EN.get(RO.role_of(p), "Other")) if p.get('role_by') or p.get('role') else "-")
            stt = RO.start_of(p)
            sub = sp.row(align=True)
            sub.active = stt != 'placed'
            sub.label(text=tx(RO.START_EN[stt]))
        if len(on) > ROLE_ROWS:
            col.label(text=tx("... {0} more", len(on) - ROLE_ROWS))


class ZHILAN_PT_SimDiagnosis(bpy.types.Panel):
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "织岚"
    bl_label = DIAG.NAME

    @classmethod
    def poll(cls, context):
        return store.get(context)[0] is not None

    def draw(self, context):
        from ..operators import place_check as PCK
        from ..runtime import diagnosis
        spec, _outlines = store.get(context)
        self.layout.operator("zhilan.diagnose_placed", text=PCK.NAME, icon='VIEWZOOM')
        diagnosis.draw_result(self.layout, context, spec)


def draw_placed_state(layout, context, spec):
    """The garment's placed pieces with no objects (Place and the guides found again make them): nothing to click in
    3D. A state, not a how-to: shown with Show Hints off too (Fable review 2026-11-23 a-7). In the Tool tab's AC9
    Garment since the sidebar's 3D Placement panel went (user 2026-12-15, DECISIONS cloth-sim-panel-roles-2026-12-11):
    its tools are the toolbar's and what is done to a placed piece is its right-click menu and the Tool tab's
    Actions; its guide and piece counts were dropped."""
    on = [pc['name'] for pc in spec['pieces'] if pc.get('enabled', True)]
    placed = [n for n in on if n in spec.get('placement', {})]
    if not placed:
        return
    from ..views import placed_view as PLV
    from .. import dress as D
    if not {ob.name for ob in PLV.objects(spec).values()} and not D.has_result(D.garment(spec)):
        draw_state(layout, context, tx("No placed shapes: Place the pieces again"), icon='ERROR')


def lr_state(spec, name):
    """(label lines, kind) of piece `name`'s left / right: 'twin' (drawn as a mirrored copy: placing one places the
    other), 'unlinked' (a twin set apart by Unlink), 'paired' (Pair), 'none'. Fable review 2026-10-14: the panel did
    not say which, and a user could not find how to place a raglan's sleeves as a pair."""
    from ..core import spec as S
    pl = spec.get('placement', {})
    # the second line is a how-to (Show Hints): with hints off only the state shows, none with no pair
    for a, b in S.pair_relations(spec):
        if name in (a, b):
            o = b if name == a else a
            if S.pair_unlinked(spec, a, b):
                return ([tx("Set apart from {0}", o), tx("Link: place as a pair")], 'unlinked')
            return ([tx("Pair: {0} follows", o), tx("as its mirror image")], 'twin')
    return ([None, tx("No pair: select two pieces, then Pair")], 'none')


def show_hints(context):
    """The add-on preference Show Hints (the panels' how-to lines), on when it cannot be read."""
    from .. import dress as D
    prefs = D.addon_prefs(context)
    return True if prefs is None else prefs.show_hints


def draw_hint(layout, context, text, icon='INFO'):
    """A how-to line, wrapped to the region, only with Show Hints on."""
    if not show_hints(context):
        return
    col = layout.column(align=True)
    for i, line in enumerate(wrap(tx(text), max(12, _wrap_width(context) - 4))):
        col.label(text=line, icon=icon if i == 0 else 'BLANK1')


def draw_state(layout, context, text, icon='INFO'):
    """A state line (already translated), wrapped to the region, shown whatever Show Hints is."""
    col = layout.column(align=True)
    for i, line in enumerate(wrap(text, max(12, _wrap_width(context) - 4))):
        col.label(text=line, icon=icon if i == 0 else 'BLANK1', translate=False)


# the eye is the 3D display's alone (piece_hide); Off is a cross: it left the simulation, it is not just hidden
# (user 2026-11-15, the closed eye read as "hidden")
STATE_ICON = {'active': 'PLAY', 'freeze': 'FREEZE', 'off_all': 'X'}
_gsum = {'gen': None, 'cur': None, 'rows': {}}


def garment_rows(context):
    """[(Text name, garment name, {state: count}, is current)] for every garment spec Text. The other garments'
    Texts are parsed only when the spec store changes (store.GEN), never on a plain redraw (a jacket's spec is 3.6 M
    characters, AGENTS: the sidebar redraws on every mouse move)."""
    from ..core import spec as S
    cur = store.text(context)
    if _gsum['gen'] != store.GEN[0]:
        rows = {}
        for t in bpy.data.texts:
            if not t.name.startswith(store.TEXT_NAME) or t == cur:
                continue
            k = (t.as_pointer(), hash(t.as_string()))
            old = _gsum['rows'].get(t.name)
            if old is not None and old[0] == k:
                rows[t.name] = old
                continue
            try:
                sp = S.loads(t.as_string())
            except Exception:
                continue
            c = {s: 0 for s in S.PIECE_STATES}
            for pc in sp['pieces']:
                c[S.piece_state(pc)] += 1
            rows[t.name] = (k, sp['name'], c)
        _gsum.update(gen=store.GEN[0], rows=rows)
    out = []
    spec = store.get(context)[0]
    if cur is not None and spec is not None:
        c = {s: 0 for s in S.PIECE_STATES}
        for pc in spec['pieces']:
            c[S.piece_state(pc)] += 1
        out.append((cur.name, spec['name'], c, True))
    out += [(n, r[1], r[2], False) for n, r in sorted(_gsum['rows'].items())]
    return out


def draw_garment_rows(layout, context):
    """A row per garment: its name (the current one's dot filled), the state counts, three buttons for all its
    pieces."""
    from ..core import spec as S
    rows = garment_rows(context)
    col = layout.column(align=True)
    for tname, gname, c, is_cur in rows:
        box = col.box()
        r = box.row(align=True)
        r.label(text=gname[:22], icon='RADIOBUT_ON' if is_cur else 'RADIOBUT_OFF')
        r = box.row(align=True)
        for st in S.PIECE_STATES:    # the counts by their states' icons (no second name)
            r.label(text=str(c[st]), icon=STATE_ICON[st])
        if is_cur:
            from ..operators import piece_hide as PH
            k = len(PH.names(context.scene, store.get(context)[0]))
            if k:
                r.label(text=str(k), icon='HIDE_ON')
        for st in S.PIECE_STATES:
            op = r.operator("zhilan.piece_state", text="", icon=STATE_ICON[st])
            op.state, op.scope, op.text = st, 'GARMENT', tname
    if len(rows) > 1:
        layout.label(text_ctxt=CTX, text="Other garments: obstacles, not moved", icon='INFO')


def draw_selected_states(layout, current=None, title="Selected pieces:", states=None, piece=None):
    """The three state buttons (core/spec.py STATE_NAMES) for the selected pieces (current: the one shown pressed):
    Active across the first row (the state a piece goes back to), Freeze | Off below (the two that stop it). Two
    buttons a row at most: the sidebar's default width cuts a third (user 2026-11-30)."""
    if title:
        layout.label(text=tx(title))
    col = layout.column(align=True)
    rows = {'active': col.row(align=True)}
    rows['freeze'] = rows['off_all'] = col.row(align=True)
    L = live_running()
    from ..core import spec as S
    states = set(states) if states is not None else {current}
    mixed = len(states) > 1
    for st in S.PIECE_STATES:
        txt = S.state_name(st)
        c = rows[st].row(align=True)
        # Live takes Active / Freeze as it runs, for a piece in its stage; not Off, nor a piece Off now
        c.enabled = not L or (st in LIVE_STATES and states <= set(LIVE_STATES))
        c.alert = mixed
        op = c.operator("zhilan.piece_state", text=txt, icon=STATE_ICON[st],
                        depress=(not mixed and current == st))
        op.state, op.scope = st, 'PIECE' if piece else 'SELECTED'
        if piece: op.piece = piece


def draw_piece_list(layout, spec, select=False):
    """The current garment's pieces with their three state buttons. select: the name is a button that selects the
    piece in the viewport (the Properties editor then shows it)."""
    from ..core import spec as S
    # the Off pieces folded into one line: a BOM keeps every piece of the file (a jacket's 133, 8 on), and
    # 133 rows took 1.4 ms a redraw; opened, they list with their state buttons
    n_off = sum(1 for pc in spec['pieces'] if S.piece_state(pc) == 'off_all')
    # a piece object deleted with Blender's own X (the pattern still has it; user 2026-10-21): marked, Restore
    from ..tools import draft_tool as DT
    from ..views import pattern_view as PV
    gone = set(DT.missing_pieces(bpy.context, spec))
    picked = set(SEL.pieces(bpy.context)) if select else set()
    from ..operators import piece_hide as PH
    hid = PH.names(bpy.context.scene, spec)
    col = layout.column(align=True)
    L = live_running()

    def eye(r, n):
        # at the row's left, apart from the three states on its right: seen in 3D or not (still simulated)
        r.operator("zhilan.hide_piece", text="", icon='HIDE_ON' if n in hid else 'HIDE_OFF',
                   emboss=False).piece = n
    for pc in spec['pieces']:
        s = S.piece_state(pc)
        if s == 'off_all':
            continue
        def states(r, pc=pc, s=s):
            for st in S.PIECE_STATES:
                b = r.row(align=True)
                b.enabled = not L or (st in LIVE_STATES and s in LIVE_STATES)    # a piece in the running stage
                op = b.operator("zhilan.piece_state", text="", icon=STATE_ICON[st], depress=(s == st))
                op.state, op.scope, op.piece = st, 'PIECE', pc['name']
        if select:
            # the rows of every list (REVIEW_fable_lists_ui_2026-10-25 section 2): the name picks (pressed while the
            # piece is selected), the three states are the row's own toggles
            c = col.row(align=True)
            c.alert = pc['name'] in gone
            eye(c, pc['name'])
            c.active = pc['name'] not in hid
            draw_pick_row(c, "zhilan.select_piece", (pc.get('label') or pc['name'])[:16], depress=pc['name'] in picked,
                          extra=states).piece = pc['name']
        else:
            r = col.row(align=True)
            r.alert = pc['name'] in gone
            eye(r, pc['name'])
            r.active = pc['name'] not in hid
            r.label(text_ctxt=CTX, text=(pc.get('label') or pc['name'])[:16])
            states(r)
    if n_off and hasattr(layout, 'panel'):
        # folded by default: a BOM keeps every piece of the file (a jacket's 125 unused ones); opened, each piece
        # has its state buttons like the rows above (user 2026-11-11: the old line said "click one" but was a label)
        head, body = layout.panel("zhilan_off_all_pieces", default_closed=True)
        head.label(text=tx("{0}: {1}", tx(S.state_name('off_all')), n_off), icon=STATE_ICON['off_all'])
        if body is not None:
            bc = body.column(align=True)
            for pc in spec['pieces']:
                if S.piece_state(pc) != 'off_all':
                    continue
                r = bc.row(align=True)
                r.alert = pc['name'] in gone
                r.enabled = not L                 # an Off piece is not in the running stage
                r.label(text_ctxt=CTX, text=(pc.get('label') or pc['name'])[:16])
                for st in S.PIECE_STATES:
                    op = r.operator("zhilan.piece_state", text="", icon=STATE_ICON[st], depress=(st == 'off_all'))
                    op.state, op.scope, op.piece = st, 'PIECE', pc['name']
    if gone:
        col.operator("zhilan.restore_pieces", text=tx("Restore {0} Deleted Object(s)", len(gone)), icon='ERROR')


def draw_missing_pieces(layout, context, spec):
    """A red box at the top of Setup and Zhilan when piece objects were deleted with Blender's own X / Del (the
    pattern still has them, user 2026-10-21): which ones and Restore. Only the Pieces list said so, and a tester
    could neither see nor edit a piece for a while (user 2026-10-27: keep X, show it at the top and in the
    viewport)."""
    from ..tools import draft_tool as DT
    from ..views import pattern_view as PV
    if spec is None:
        return
    check = PV.integrity(context, spec)
    severe = any(check[k] for k in PV.ISSUES if k != 'missing')
    if severe:
        box = layout.box()
        box.alert = True
        box.label(text=tx("Pattern object mismatch"), icon='ERROR')
        for line in PV.integrity_lines(check):
            for ln in wrap(line, 32):
                box.label(text=ln, translate=False)
        for ln in wrap(tx("Pattern editing is paused. No objects were deleted."), 32):
            box.label(text=ln, translate=False)
        plan = PV.restore_plan(context, spec, verify_legacy=False)
        if not plan['reason']:
            for ln in wrap(tx("Undo the last change, or restore the pattern display."), 32):
                box.label(text=ln, translate=False)
            box.operator("zhilan.restore_pieces", text=tx("Restore Pieces"), icon='FILE_REFRESH')
        else:
            for ln in wrap(plan['reason'], 32):
                box.label(text=ln, translate=False)
        return
    gone = DT.missing_pieces(context, spec)
    if not gone:
        return
    box = layout.box()
    box.alert = True
    box.label(text=tx("{0} piece object(s) deleted", len(gone)), icon='ERROR')
    for ln in wrap(', '.join(gone[:6]) + (' …' if len(gone) > 6 else ''), 36):
        box.label(text=ln)
    box.operator("zhilan.restore_pieces", text=tx("Restore {0} Deleted Object(s)", len(gone)), icon='FILE_REFRESH')
    # how to delete a piece (user 2026-11-12: it happens with Blender's own tools active, where the right-click menu
    # has no Delete Piece; an Zhilan tool's X deletes the piece)
    for key in ("Delete pieces with X in an Zhilan tool", "(Transform Pattern, Edit Pattern, ...)", "X in Select Box, Move, ... deletes", "only the object"):
        box.label(text=tx(key))


def draw_fabric(layout, context, spec, fabric=True):
    """Particle Distance, the garment's default fabric, Watch, a settings set: one column of fields (Fable UI review
    2026-10-21: the pieces' own distance is set in AC9 Piece, the fabrics are listed in Lists > Fabrics)."""
    props = context.scene.zhilan
    # a settings set saved in this file (core/presets.py, set by a test): Dress runs it, not the default. The
    # panel rows it fixes are grayed out (Fable review 2026-10-08)
    from ..core import presets as PR
    fixed = {k:v for k,v in PR.fixed_fabric(props.preset).items() if k != 'watch'} if props.preset else {}
    col = layout.column()
    col.use_property_split = True
    col.use_property_decorate = False
    col.prop(props, "mesh_size", text="Particle Distance (mm)")
    own = [pc for pc in spec['pieces'] if pc.get('enabled', True) and (pc.get('mesh_mm') or pc.get('mesh_target_faces'))]
    if own:
        r = col.row()
        r.active = False
        r.label(text=tx("{0} piece(s) own distance", len(own)))
    # every piece has one fabric, the default one of the list (user 2026-10-20): no Weight / Bending / Physical here
    if fabric:
        col.prop(props, "garment_fabric")
    if fixed:
        col.label(text_ctxt=CTX, text="Settings fix the fabric", icon='ERROR')
    if props.preset:
        import textwrap
        for i, ln in enumerate(wrap(tx("Settings: {0}", props.preset), 34)[:4]):
            layout.label(text=ln, icon='ERROR' if i == 0 else 'BLANK1')


def draw_pick_row(col, op_id, text, depress=False, icon='NONE', swatch=None, right=None, right_units=1.6, pad=False,
                  extra=None):
    """A row of a list (REVIEW_fable_lists_ui_2026-10-25 §2): a color swatch or nothing, the name as a button that
    picks (pressed when picked: the one mark of "picked" in every tab), a short value on the right. pad: an empty
    swatch's room (the row lines up with rows that have one). extra(row): the row's own toggles on the right (Pieces'
    states, a button's lock). Returns the operator's properties."""
    row = col.row(align=True)
    if swatch is not None or pad:
        sw = row.row()
        sw.ui_units_x = 0.9
        if swatch is not None:
            sw.template_node_socket(color=swatch)
        else:
            sw.label(text="")
    op = row.operator(op_id, text=text, icon=icon, depress=depress)
    if right is not None:
        sub = row.row(align=True)
        sub.ui_units_x = right_units
        sub.alignment = 'RIGHT'
        sub.label(text=right)
    if extra is not None:
        extra(row)
    return op


_fusers = {'k': None, 'v': {}, 'il': [], 'iu': {}}


def _fabric_cache(spec):
    """core/fabric.users_by_fabric, the interlinings and users_by_interlining, per spec version (the sidebar redraws
    on every mouse move; per piece they made the twins again: 10 ms a draw for a 133-piece spec). A garment saved
    before the interlinings' list shows the list migrate() will make (its row's click makes it)."""
    from ..core import fabric as FA
    from ..core import spec as S
    k = (store._cache.get('key'), id(spec))
    if _fusers['k'] != k:
        view = spec
        if any(pc.get('bond') for pc in spec['pieces']):
            view = S.loads(S.dumps(spec))
            FA._migrate_bonds(view, [])
        _fusers.update(k=k, v=FA.users_by_fabric(spec), il=view.get('interlinings', []), iu=FA.users_by_interlining(view))
    return _fusers


def fabric_users(spec):
    return _fabric_cache(spec)['v']


def interlining_users(spec):
    return _fabric_cache(spec)['iu']


def draw_fabric_list(layout, context, spec):
    """The garment's fabrics (core/fabric.py, user 2026-10-20) as rows (user 2026-10-25, REVIEW_fable_lists_ui
    _2026-10-25): its color, the default starred, its name (a click selects its pieces and shows the fabric in
    Properties > Tool, where its numbers and buttons are), how many pieces; New below; the pieces with an interlining."""
    from ..core import fabric as FA
    from . import tool_tab as TT
    props = context.scene.zhilan
    fl = spec.get('fabrics', [])
    d = FA.default_fabric(spec)
    if d is None:          # saved before 2026-10-20: the default is made (core/fabric.migrate) at the next change
        box = layout.box()
        box.label(text_ctxt=CTX, text="Garment (old values)", icon='SOLO_ON')
        box.label(text=tx("{0:g} g/m², {1:g} µN·m", props.fabric_weight, props.fabric_bending))
    from ..views import piece_look as PL
    cols = PL.fabric_colors(spec)
    us = fabric_users(spec)
    cur = TT.focused_item(spec, 'FABRIC', context)
    layout.label(text=tx("{0} fabric(s)", len(fl)))
    col = layout.column(align=True)
    for f in fl:
        is_d = d is not None and f['id'] == d['id']
        draw_pick_row(col, "zhilan.fabric_select", fabric_name(f['name'])[:22], depress=(f['id'] == cur),
                      icon='SOLO_ON' if is_d else 'BLANK1', swatch=cols.get(f['id'], (0.5, 0.5, 0.5, 1.0)),
                      right=str(len(us.get(f['id'], [])))).fabric_id = f['id']
    layout.operator("zhilan.fabric_new", text="New", icon='ADD')
    # the interlinings, the lower half (user 2026-10-25, b-3: not a seventh tab); a row picks its pieces and shows
    # it in Properties > Tool, the pieces get one in AC9 Piece > Interlining
    c = _fabric_cache(spec)
    cur = TT.focused_item(spec, 'BOND', context)
    layout.separator()
    layout.label(text=tx("{0} interlining(s)", len(c['il'])))
    col = layout.column(align=True)
    for it in c['il']:
        draw_pick_row(col, "zhilan.interlining_select", fabric_name(it['name'])[:22], depress=(it['id'] == cur),
                      icon='MOD_SOLIDIFY', right=str(len(c['iu'].get(it['id'], []))), pad=True).interlining_id = it['id']
    layout.operator("zhilan.interlining_new", text="New", icon='ADD')
    layout.separator()
    layout.prop(props, "show_fabric_colors", text=OP.label("show_fabric_colors"), text_ctxt=CTX)


def draw_obstacles(layout, context):
    """The obstacles a person added (objects without a pattern) as rows (a click selects the object, Shift adds it),
    Add Selected / Remove below (REVIEW_fable_lists_ui_2026-10-25 section 2)."""
    from .. import dress as D
    cols = D.collider_objects(context)
    layout.label(text_ctxt=CTX, text=tx("{0} collision object(s)", len(cols)) if cols else "No collision object", icon='MOD_PHYSICS')
    col = layout.column(align=True)
    for ob in cols:
        draw_pick_row(col, "zhilan.collider_select", ob.name[:24], depress=ob.select_get(),
                      icon='MESH_DATA').name = ob.name
    # the eyedropper takes any object whatever the tool (the Work Screen's 3D view selects only pieces and the
    # objects of this list, user 2026-11-17); Add Selected for several at once
    layout.prop(context.scene.zhilan, "collider_pick", text="Add", text_ctxt=CTX)  # not math's "Add"
    r2 = layout.row(align=True)
    r2.operator("zhilan.collider", text="Add Selected").use = True
    r2.operator("zhilan.collider", text="Remove").use = False


def draw_result(layout, spec, box=False):
    """P1 #6: what the result is and where it is kept (user 2026-10-13: "when is the Dress saved?"); each line kept
    to ~24 characters, longer ones were cut at the default sidebar width. False when the garment has no result."""
    from .. import dress as D
    ri = D.result_info(D.garment(spec))
    if not ri:
        return False
    box = layout.box().column(align=True) if box else layout.column(align=True)
    if ri.get('missing'):
        box.label(text_ctxt=CTX, text="Result: folder gone", icon='ERROR')
        box.label(text_ctxt=CTX, text="Shape stays in garment")
        return True
    # CONTINUE was pressed as Phase Sim (the result line names the button)
    what = (S.RUN_NAMES.get(ri.get('button'))
            or S.RUN_NAMES.get({'CONTINUE': 'START'}.get(ri['mode'], ri['mode']), ri['mode']))
    stopped = tx(" (stopped)") if ri.get('error') else ""
    box.label(text=tx("Result: {0}{1} {2}", tx(what), stopped, ri['when']), icon='CHECKMARK')
    box.label(text_ctxt=CTX, text=tx("{0} frames, {1:.0f} s", ri['frames'], ri['wall_s']) if ri.get('wall_s') is not None
              else tx("{0} frames", ri['frames']))
    # the shape is the garment's own vertices: in the blend once it is saved
    if not bpy.data.is_saved:
        box.label(text_ctxt=CTX, text="Shape: file never saved", icon='ERROR')
    elif bpy.data.is_dirty:
        box.label(text_ctxt=CTX, text="Shape: Ctrl+S to keep it", icon='FILE_TICK')
    else:
        box.label(text_ctxt=CTX, text="Shape: saved in the blend", icon='FILE_TICK')
    box.label(text_ctxt=CTX, text=("Frames: on the timeline" if ri['playing'] else
                    "Frames: dropped (shape kept)" if ri.get('dropped') else
                    "Frames: off (shape kept)"), icon='SEQUENCE')
    if ri['playing']:            # to fix a frame by hand, right under the line saying frames play
        draw_fix_by_hand(box, bpy.context, D.garment(spec),
                         enabled=D.ZHILAN_OT_SimDress.running() is None)
    if ri.get('temp'):
        box.label(text_ctxt=CTX, text="Frames in a temp folder", icon='ERROR')
    row = box.row(align=True)
    row.label(text_ctxt=CTX, text=os.path.basename(ri['dir']))
    row.operator("wm.path_open", text="Open", icon='FILE_FOLDER').filepath = ri['dir']
    return True


class ZHILAN_PT_SimLists(bpy.types.Panel):
    """The lists in one panel with tabs: Seams, Pieces, Obstacles, Tapes. A row picked here shows its settings in
    the Properties editor's Tool tab."""
    # user 2026-10-13, b-3
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = "织岚"
    bl_label="裁片与缝线"
    bl_options={"DEFAULT_CLOSED"}

    @classmethod
    def poll(cls, context):
        return store.get(context)[0] is not None

    def draw(self, context):
        layout = self.layout
        props = context.scene.zhilan
        spec, _ = store.get(context)
        # five tabs do not fit one row of the default sidebar ("Obsta..."): 3 + 2
        col = layout.column(align=True)
        from .. import dress as _D
        exp = _D.experimental(context)  # Fasteners (the garment buttons): Experimental Features only (user 2026-11-29)
        for tabs in (('SEAMS', 'PIECES', 'FABRICS'), ('OBSTACLES', 'TAPES', 'PINS') + (('FASTENERS',) if exp else ())):
            row = col.row(align=True)
            for t in tabs:
                row.prop_enum(props, "list_tab", t)
        tab = props.list_tab
        if tab == 'FASTENERS' and not exp:
            tab = 'SEAMS'
        if tab == 'SEAMS':
            draw_seam_list(layout, context, spec)
        elif tab == 'PIECES':
            draw_garment_rows(layout, context)
            draw_piece_list(layout, spec, select=True)
        elif tab == 'FABRICS':
            draw_fabric_list(layout, context, spec)
        elif tab == 'OBSTACLES':
            from .. import dress as D
            me = D.garment(spec, context)
            auto = [ob for ob in context.scene.objects if ob.name.startswith(D.GARMENT_PREFIX) and ob != me
                    and D.job_of(ob)]
            col = layout.column(align=True)
            for ob in auto:
                col.label(text_ctxt=CTX, text=ob.name[len(D.GARMENT_PREFIX):] + tx(" (garment)"), icon='MOD_CLOTH')
            if auto:
                col.label(text_ctxt=CTX, text="Garments with a result: always", icon='INFO')
            draw_obstacles(layout, context)
        elif tab == 'FASTENERS':
            from . import button_ui as BU
            BU.draw_list(layout, context, spec)
        elif tab == 'PINS':
            from . import pin_list as PNL
            PNL.draw_list(layout, context, spec)
        else:
            from ..operators import measure_edit as MEE
            MEE.draw_list(layout, context)


def draw_overlay_switch(row, props, view=None):
    """The eye and the popover with each kind. A Work Screen view ('PATTERN' / 'WORLD') has its own eye (user
    2026-11-29); elsewhere (the sidebar, a plain 3D view) one eye turns both on or off together."""
    if view in OP.MASTER_KEYS:
        key = OP.master_key(view)
        on = getattr(props, key)
        row.prop(props, key, text="", toggle=True, icon='HIDE_OFF' if on else 'HIDE_ON')
    else:
        on = props.show_overlays or props.show_overlays_pattern
        row.operator("zhilan.overlays_toggle", text="", icon='HIDE_OFF' if on else 'HIDE_ON', depress=on)
    row.popover(panel="ZHILAN_PT_SimOverlays", text_ctxt=CTX, text=OP.TITLE)


class ZHILAN_OT_SimOverlaysToggle(bpy.types.Operator):
    """Show or hide the AC9 overlays in both views"""
    bl_idname = "zhilan.overlays_toggle"
    bl_label = "Show Overlays"
    bl_options = {'INTERNAL'}

    def execute(self, context):
        p = context.scene.zhilan
        on = not (p.show_overlays or p.show_overlays_pattern)
        p.show_overlays = on
        p.show_overlays_pattern = on
        return {'FINISHED'}


class ZHILAN_PT_SimOverlays(bpy.types.Panel):
    """What the add-on draws over the viewports, on the pattern and in 3D alike. A HEADER-region panel: never listed
    in the sidebar, opened with layout.popover() (draw_overlay_switch)."""
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'HEADER'
    bl_label = OP.TITLE
    bl_ui_units_x = 15            # a Work Screen view lists only its rows, without the destination icons (was 17)

    def draw(self, context):
        from .display_settings import draw
        draw(self.layout, context)


def _header(self, context):
    """Overlays in the 3D viewport header, only in a scene with a garment (a spec): Cloth Retopo adds its own
    Overlays the same way, and the two add-ons are not used on the same file (user 2026-10-14). The Work Screen's
    views draw it first in their own header (_header_tool_settings)."""
    props = getattr(context.scene, 'zhilan', None)
    if props is None or props.spec_text is None or _work_header(context):
        return
    layout = self.layout
    layout.separator()
    draw_overlay_switch(layout.row(align=True), props)


def _work_header(context):
    """'PATTERN' / 'WORLD': the Work Screen's pattern view / 3D view with its tool settings row hidden
    (work_screen.view_rows; Blender hides that row with the header, so the views keep the header and drop the row),
    in Object Mode; their header is the AC9 one (_header_tool_settings). None elsewhere: Blender's own header."""
    sd = context.space_data
    if sd is None or sd.type != 'VIEW_3D' or sd.show_region_tool_header or context.mode != 'OBJECT':
        return None
    from . import toolbar
    return toolbar._work_view(context)


def _hint_view(context, tool_id):
    """The Work Screen view whose header shows the active tool's settings and hint (user 2026-11-29): a 3D-only tool
    (tool_policy views 'WORLD') in the 3D view, the others in the pattern view, or in the 3D view when the screen
    has no pattern view (the 3D view maximized)."""
    from ..core import tool_policy as TP
    row = TP.BY_ID.get(tool_id) if tool_id else None
    if row is not None and row['views'] == 'WORLD':
        return 'WORLD'
    scr = context.screen
    has_pattern = scr is not None and any(
        a.type == 'VIEW_3D' and a.spaces.active.region_3d is not None and a.spaces.active.region_3d.lock_rotation
        for a in scr.areas)
    return 'PATTERN' if has_pattern else 'WORLD'


def _blender_changed(context):
    """Blender's settings moved into the Blender popover (ZHILAN_PT_ViewBlender) that are not at their defaults: the
    popover's button carries a mark then, as the placed pieces' move / rotate and the gizmo read them and they are the
    scene's, changed in another workspace too."""
    try:
        ts, sd = context.tool_settings, context.space_data
        return bool(ts.use_snap or ts.use_proportional_edit_objects or ts.transform_pivot_point != 'MEDIAN_POINT'
                    or context.scene.transform_orientation_slots[0].type != 'GLOBAL' or not sd.show_gizmo
                    or not sd.overlay.show_overlays or sd.shading.show_xray)
    except AttributeError:
        return False


class ZHILAN_PT_ViewBlender(bpy.types.Panel):
    """Blender's own 3D view settings the Work Screen's 3D view header leaves out: orientation, pivot, snapping,
    proportional editing, object visibility, gizmos, Blender's overlays, X-ray"""
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'HEADER'
    bl_label = "Blender"
    bl_ui_units_x = 12            # the orientation and the popovers' arrows fit (narrower: cut, GUI 2026-11-29)

    @classmethod
    def poll(cls, context):
        return context.space_data is not None and context.space_data.type == 'VIEW_3D'

    def draw(self, context):
        from bl_ui.space_view3d import VIEW3D_HT_header, _toggle_xray_operator
        layout = self.layout
        sd = context.space_data
        row = layout.row(align=True)
        VIEW3D_HT_header.draw_xform_template(row, context)
        row = layout.row(align=True)
        row.popover(panel="VIEW3D_PT_object_type_visibility", icon_value=sd.icon_from_show_object_viewport, text="")
        sub = row.row(align=True)
        sub.prop(sd, "show_gizmo", text="", toggle=True, icon='GIZMO')
        sub.popover(panel="VIEW3D_PT_gizmo_display", text="")
        sub = row.row(align=True)
        sub.prop(sd.overlay, "show_overlays", icon='OVERLAY', text="")
        sub.popover(panel="VIEW3D_PT_overlay", text="")
        _toggle_xray_operator(row, context, text="")


def _tool_header_guide_edit(self, context):
    """Blender's tool settings row (outside the Work Screen) with a tool not AC9's: Edit Guides' red line and Done
    first, as the Zhilan tools draw it (toolbar._with_mismatch)."""
    from . import toolbar
    if toolbar.active_tool(context) not in toolbar.ALL_TOOL_IDS:
        toolbar.guide_edit_header(self.layout, context)


def _header_tool_settings(self, context):
    """The Work Screen views' header (_work_header; user 2026-11-29: Blender's header items ran long and the pattern
    tools read none of them). Both: AC9 Overlays first, then the active tool's settings and one-line hint in the view
    _hint_view picks. The 3D view then has the shading switch and one Blender popover (ZHILAN_PT_ViewBlender) with the
    rest of Blender's settings, which the placed pieces' move / rotate and the gizmo read. Blender's own header is
    not drawn (_skip_blender_header), nor the tool's "Drag" popover: an empty drag is the Zhilan tools' own box select."""
    view = _work_header(context)
    if not view:
        return
    layout = self.layout
    from . import toolbar
    props = getattr(context.scene, 'zhilan', None)
    if props is not None and props.spec_text is not None:
        draw_overlay_switch(layout.row(align=True), props, view)
        layout.separator()
    from bl_ui.space_toolsystem_common import ToolSelectPanelHelper
    try:
        cls = ToolSelectPanelHelper._tool_class_from_space_type('VIEW_3D')
        item, tool, _icon = cls._tool_get_active(context, 'VIEW_3D', 'OBJECT', with_icon=True)
    except Exception:          # a newer Blender's toolbar code: no tool settings in the header
        item = None
    here = item is not None and item.draw_settings is not None and _hint_view(context, item.idname) == view
    if view == 'WORLD' and not (here and item.idname in toolbar.ALL_TOOL_IDS):
        # Edit Guides' red line and Done in this view's header whatever the tool (user 2026-12-11: with Whole
        # Pieces, whose settings are in the pattern view's header, the 3D view showed none)
        toolbar.guide_edit_header(layout, context)
    if here:
        item.draw_settings(context, layout, tool)
    elif view == 'WORLD' and item is not None and item.idname == 'zhilan.transform_pattern_tool':
        # Whole Pieces' settings are in the pattern view; its gizmo is this view's (user 2026-11-29)
        from ..tools import draft_tool
        draft_tool.draw_gizmo_switch(layout, context)
    if view != 'WORLD':
        return
    layout.separator_spacer()
    shading = context.space_data.shading
    row = layout.row(align=True)
    row.prop(shading, "type", text="", expand=True)
    row.popover(panel="VIEW3D_PT_shading", text="")
    # garments / body / garment wireframe and the fabric thickness: what this view shows, not Overlays (view_show)
    from ..views import view_show
    view_show.draw_buttons(layout, context)
    # a mark when one of them is not at its default (a popover button does not take the red of row.alert, GUI
    # 2026-11-29)
    layout.popover(panel="ZHILAN_PT_ViewBlender", text="Blender", translate=False, text_ctxt=CTX,
                   icon='LAYER_ACTIVE' if _blender_changed(context) else 'NONE')


def _blender_header_unless_work(draw):
    """Blender's own 3D header draw, skipped in the Work Screen's views (_work_header)."""
    def own(self, context):
        if _work_header(context):
            return
        draw(self, context)
    own._ac9_blender_header = draw
    return own


def _skip_blender_header(on):
    """Swap Blender's own draw in VIEW3D_HT_header's draw list (prepend/append keep it there, made by the prepend in
    register) for _blender_header_unless_work, or back. Other add-ons' header items stay in their places."""
    funcs = getattr(bpy.types.VIEW3D_HT_header.draw, '_draw_funcs', None)
    if not funcs:
        return
    for i, f in enumerate(funcs):
        orig = getattr(f, '_ac9_blender_header', None)
        if on and orig is not None:            # a reload's leftover wrapper: wrapped again with this module's code
            funcs[i] = _blender_header_unless_work(orig)
            return
        if on and getattr(f, '__qualname__', '') == 'VIEW3D_HT_header.draw':
            funcs[i] = _blender_header_unless_work(f)
            return
        if not on and orig is not None:
            funcs[i] = orig
            return


# the panels' order in the tab is this order (no bl_order): Setup, Body, Pattern, Diagnosis, Lists (user
# 2026-11-28: a first garment is the two panels at the top, then down the tab in the order of the work; the 3D
# Placement panel went 2026-12-15)
CLASSES = (ZHILAN_PT_SimOverlays, ZHILAN_OT_SimOverlaysToggle, ZHILAN_UL_SimSeams, ZHILAN_PT_SimMissing, ZHILAN_PT_SimLegacyOwner, ZHILAN_PT_SimMain, ZHILAN_PT_precision, ZHILAN_PT_SimBody,
           ZHILAN_PT_SimDraft, ZHILAN_PT_SimDiagnosis, ZHILAN_PT_SimLists, ZHILAN_PT_SimRoles,
           ZHILAN_PT_ViewBlender)


def register():
    for c in CLASSES:
        bpy.utils.register_class(c)
    bpy.types.Scene.ac9_seam_fold = bpy.props.FloatProperty(
        name="Fold", min=-180.0, max=180.0, get=_sfold_get, set=_sfold_set, options=set(),
        description="The angle the two pieces keep across this seam while simulated: + mountain, - valley, seen "
                    "from the face of the piece that turns (Turns); 0 = no fold")
    bpy.types.Scene.ac9_seam_fold_angle = bpy.props.FloatProperty(
        name="Fold Angle", translation_context=CTX, min=0.0, max=180.0, precision=1, step=100, get=_sfangle_get, set=_sfangle_set,
        options=set(), description="How far the two pieces fold across this seam while simulated, 0 = no fold "
                                   "(Mountain / Valley below it, seen from the face of the piece that turns)")
    from ..core.spec import FOLD_DIRECTIONS
    bpy.types.Scene.ac9_seam_fold_dir = bpy.props.EnumProperty(
        name="Direction", translation_context=CTX, items=FOLD_DIRECTIONS, get=_sfdir_get, set=_sfdir_set, options=set())
    bpy.types.Scene.ac9_seam_fold_turn = bpy.props.EnumProperty(
        name="Turns", translation_context=CTX, items=_sturn_items, get=_sturn_get, set=_sturn_set, options=set(),
        description="The piece that turns over the seam on the adjusted shape (the other stays)")
    store.register_handlers()
    bpy.types.VIEW3D_HT_header.append(_header)
    bpy.types.VIEW3D_HT_header.prepend(_header_tool_settings)
    bpy.types.VIEW3D_HT_tool_header.prepend(_tool_header_guide_edit)
    _skip_blender_header(True)


def unregister():
    _skip_blender_header(False)
    for k in ('ac9_seam_fold', 'ac9_seam_fold_angle', 'ac9_seam_fold_dir', 'ac9_seam_fold_turn'):
        if hasattr(bpy.types.Scene, k):
            delattr(bpy.types.Scene, k)
    bpy.types.VIEW3D_HT_header.remove(_header)
    bpy.types.VIEW3D_HT_header.remove(_header_tool_settings)
    bpy.types.VIEW3D_HT_tool_header.remove(_tool_header_guide_edit)
    store.unregister_handlers()
    for c in reversed(CLASSES):
        bpy.utils.unregister_class(c)

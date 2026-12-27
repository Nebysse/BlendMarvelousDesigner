# SPDX-License-Identifier: GPL-3.0-or-later
"""Outliner-style view of pattern pieces, shared with baked garment panels."""
from collections import Counter, defaultdict

import bpy
from bpy.props import BoolProperty, StringProperty

from ..core import part_tree as tree
from ..operators import parts


def _edit(layout, group, action, label, icon):
    op = layout.operator('zhilan.part_edit', text=label, translate=False, icon=icon)
    op.group, op.action = group, action
    return op


def _group_menu(layout, doc, group):
    layout.operator_context = 'INVOKE_DEFAULT'
    _edit(layout, group, 'ADD', '新建子集合', 'COLLECTION_NEW')
    row = layout.row()
    row.enabled = bool(doc.selected)
    _edit(row, group, 'MOVE', f'将所选 {len(doc.selected)} 片移入', 'FORWARD')
    layout.separator()
    if group == 'root':
        _view(layout, 'SELECT', 'SELECT_SET', text='选择全部裁片')
        _edit(layout, group, 'RESET', '恢复自动分组', 'RECOVER_LAST')
    else:
        _edit(layout, group, 'RENAME', '重命名', 'GREASEPENCIL')
        op = layout.operator('zhilan.part_menu', text='更换父集合…', icon='OUTLINER_COLLECTION')
        op.group, op.parents = group, True
        _edit(layout, group, 'REMOVE', '解散集合，保留子项', 'REMOVE')


def _parents(layout, doc, group):
    groups = doc.groups
    skip = set(tree.descendants(groups, group))
    skip.add(groups[group]['parent'])
    paths = {'root': '服装根目录'}
    for dest in tree.descendants(groups, 'root'):
        item = groups[dest]
        parent = item['parent']
        if parent:
            paths[dest] = (paths[parent] + '  /  ' if parent != 'root' else '') + item['name']
        if dest not in skip:
            _edit(layout, group, 'PARENT', paths[dest], 'OUTLINER_COLLECTION').target = dest
    if len(skip) == len(groups):
        layout.label(text='暂无可用父集合')


class ZHILAN_OT_part_menu(bpy.types.Operator):
    """新建、重命名或移动集合，也可将选中的裁片收进这个集合"""
    bl_idname = 'zhilan.part_menu'
    bl_label = '集合操作'
    bl_options = {'INTERNAL'}

    group: StringProperty(default='root', options={'SKIP_SAVE'})
    parents: BoolProperty(options={'SKIP_SAVE'})

    def execute(self, context):
        doc = parts.document(context)
        gid = self.group
        if not doc or gid not in doc.groups:
            return {'CANCELLED'}
        fn = _parents if self.parents else _group_menu
        title = '选择新的父集合' if self.parents else (
            '部件集合' if gid == 'root' else doc.groups[gid]['name'])

        def menu(self, context):
            fn(self.layout, doc, gid)

        context.window_manager.popup_menu(menu, title=title, icon='OUTLINER_COLLECTION')
        return {'FINISHED'}


def _view(row, action, icon, gid='root', piece='', **options):
    op = row.operator('zhilan.part_view', text=options.pop('text', ''), translate=False,
                      icon=icon, **options)
    op.action, op.group, op.piece = action, gid, piece


def _lines(doc, query):
    """Children are indexed once. Filtering temporarily reveals all matching paths."""
    labels = {pc['name']: tree.piece_label(pc) for pc in doc.spec['pieces']}
    counts = Counter(labels.values())
    for n, label in labels.items():
        if counts[label] > 1 and label != n:
            labels[n] = f'{label} · {n}'
    nodes = doc.groups
    order = tree.descendants(nodes, 'root')
    children, members = defaultdict(list), {}
    for gid in order:
        node = nodes[gid]
        children[node['parent']].append(gid)
        members[gid] = set(node['pieces'])
    for gid in reversed(order[1:]):
        members[nodes[gid]['parent']].update(members[gid])
    visible, matched = set(nodes), set(labels)
    if query:
        visible = set()
        matched = {n for n, label in labels.items() if query in f'{n} {label}'.casefold()}
        branches = set()
        for gid in order[1:]:
            node = nodes[gid]
            if node['parent'] in branches or query in node['name'].casefold():
                branches.add(gid)
                matched.update(node['pieces'])
        for gid in reversed(order):
            if gid in branches or members[gid] & matched or gid in visible:
                visible.update((gid, nodes[gid]['parent']))
    stack = [('root', '', -1)]
    while stack:
        gid, name, depth = stack.pop()
        if name:
            yield depth, gid, name, labels[name], {name}
            continue
        if gid != 'root':
            yield depth, gid, '', nodes[gid]['name'], members[gid]
            if not query and gid not in doc.opened:
                continue
        stack.extend((gid, n, depth+1) for n in reversed(nodes[gid]['pieces']) if n in matched)
        stack.extend((child, '', depth+1) for child in reversed(children[gid]) if child in visible)


def _line(col, doc, filtering, depth, gid, name, label, members):
    split = col.split(factor=.74, align=True)
    row = split.row(align=True)
    row.alignment = 'LEFT'
    if depth:
        row.separator(factor=min(depth, 5)*1.6)
    if name:
        row.separator(factor=3.4)
    if not name:
        toggle = row.row(align=True)
        toggle.enabled = not filtering
        opened = filtering or gid in doc.opened
        _view(toggle, 'FOLD', 'DISCLOSURE_TRI_DOWN' if opened else 'DISCLOSURE_TRI_RIGHT',
              gid, emboss=False)
    available = doc.available & members
    hidden = available & doc.hidden
    selected = bool(members) and members <= doc.selected
    button = row.row(align=True)
    button.alignment = 'LEFT'
    button.active = bool(available - hidden)
    button.enabled = bool(available) if doc.objects is not None else bool(members)
    icon = 'MESH_DATA' if name else ('OUTLINER_COLLECTION' if depth else 'COLLECTION_COLOR_04')
    _view(button, 'SELECT', icon, gid, name, text=label if name else f'{label}  ·  {len(members)}',
          depress=selected, emboss=selected)
    tools = split.row(align=True)
    tools.alignment = 'RIGHT'
    eyes = tools.row(align=True)
    eyes.enabled = bool(available)
    solo = bool(doc.solo and doc.solo['key'] == [gid, name])
    _view(eyes, 'SOLO', 'SOLO_ON' if solo else 'SOLO_OFF', gid, name, emboss=False)
    eye = 'HIDE_ON' if not available or hidden == available else 'REMOVE' if hidden else 'HIDE_OFF'
    _view(eyes, 'EYE', eye, gid, name, emboss=False)
    if name:
        tools.label(text='', icon='BLANK1')
    else:
        tools.operator('zhilan.part_menu', text='', icon='THREE_DOTS', emboss=False).group = gid


def draw(layout, context, wardrobe=None):
    from ..views import thickness_preview
    if wardrobe is not None and len(context.scene.view_layers) > 1:
        layout.template_search(context.window, "view_layer", context.scene, "view_layers")
    if wardrobe is not None:
        from ..operators import fit_state
        fit_state.draw_design(layout, context)
    if wardrobe is None or any(ob.name in context.view_layer.objects
                               for ob in thickness_preview.exported_pieces(context.scene)):
        thickness_preview.draw(layout, context)
    head, body = layout.panel('zhilan_part_collections', default_closed=False)
    head.label(text='部件集合')
    head.operator_context = 'INVOKE_DEFAULT'
    _edit(head, 'root', 'ADD', '', 'COLLECTION_NEW')
    head.operator('zhilan.part_menu', text='', icon='THREE_DOTS', emboss=False)
    if body is None:
        return
    doc = parts.document(context)
    if not doc:
        return
    body.operator_context = 'INVOKE_DEFAULT'
    row = body.row(align=True)
    wm = context.window_manager
    row.prop(wm, 'zhilan_part_filter', text='', icon='VIEWZOOM')
    focus = row.row(align=True)
    focus.enabled = bool(doc.selected)
    _view(focus, 'REVEAL', 'PIVOT_ACTIVE')
    _view(row, 'EXPAND', 'TRIA_DOWN_BAR')
    _view(row, 'COLLAPSE', 'TRIA_UP_BAR')
    _view(row, 'SHOW', 'HIDE_OFF')
    query = wm.zhilan_part_filter.strip().casefold()
    col = body.column(align=True)
    count = 0
    for line in _lines(doc, query):
        _line(col, doc, bool(query), *line)
        count += 1
    if not count:
        body.label(text='没有匹配的部件' if query else '当前服装没有裁片')
    if doc.selected or doc.hidden:
        unit = '件' if wardrobe is not None else '片'
        body.label(text=f'已选 {len(doc.selected)} / {len(doc.spec["pieces"])} {unit}    隐藏 {len(doc.hidden)} {unit}')


def register():
    for cls in (*parts.CLASSES, ZHILAN_OT_part_menu):
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.zhilan_part_filter = StringProperty(
        name='搜索部件', description='按集合名、裁片名或编号搜索', options={'TEXTEDIT_UPDATE', 'SKIP_SAVE'})


def unregister():
    del bpy.types.WindowManager.zhilan_part_filter
    for cls in reversed((*parts.CLASSES, ZHILAN_OT_part_menu)):
        bpy.utils.unregister_class(cls)

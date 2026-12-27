# SPDX-License-Identifier: GPL-3.0-or-later
"""A document's display collections are independent of simulation layers and Blender parenting."""
from collections import Counter
import json

import bpy
from bpy.props import BoolProperty, EnumProperty, StringProperty

from .. import store
from ..core import part_tree as tree
from ..tools import selection
from . import piece_hide

# Store the organizer alongside the Text, never in its JSON body or its mesh cache key.
GROUPS = 'zhilan_part_groups'
OPEN = 'zhilan_open_groups'
SOLO = 'zhilan_part_solo'
_TRANSIENT = {'HIDDEN', 'SKIP_SAVE'}


def _read(owner, key):
    try:
        return json.loads(owner.get(key, ''))
    except (ValueError, TypeError):
        return None


def _write(owner, key, data):
    owner[key] = json.dumps(data, ensure_ascii=False, separators=(',', ':'))


def wardrobe(scene):
    """Only include ordinary garment objects under an explicitly assigned collection."""
    root = scene.get('zhilan_wardrobe')
    if isinstance(root, bpy.types.Collection) and root in scene.collection.children_recursive:
        return root


def document(context):
    """Use the current drafting document, or individual panels of a baked outfit."""
    spec = store.get(context)[0]
    if spec is not None:
        return Parts(context, store.text(context), spec)
    from ..views.thickness_preview import exported_pieces
    obs = exported_pieces(context.scene)
    counts = Counter(ob['paper_id'] for ob in obs)
    objects = {}
    for ob in sorted(obs, key=lambda ob: ob['first_index']):
        key = ob['paper_id']
        if counts[key] > 1:
            key = f'{key} · {ob.name}'
        objects[key] = ob
    root = wardrobe(context.scene)
    if root is not None:
        exported = set(obs)
        for ob in root.all_objects:
            if ob in exported or ob.type not in {'MESH', 'CURVE'}:
                continue
            key = ob.name
            while key in objects:
                key = '· ' + key
            objects[key] = ob
    if not objects:
        return None
    spec = dict(name=context.scene.name, pieces=[dict(name=n) for n in objects])
    return Parts(context, context.scene, spec, objects)


class Parts:
    def __init__(self, context, owner, spec, objects=None):
        self.owner, self.spec, self.objects = owner, spec, objects
        self.groups = tree.build(spec, _read(owner, GROUPS))
        opened = _read(owner, OPEN)
        self.opened = set(opened or ()) & self.groups.keys()
        if opened is None and len(spec['pieces']) <= 10:
            self.opened = set(self.groups)
        self.opened.add('root')
        self.scope = [context.scene.name, context.view_layer.name]
        if objects is None:
            self.available = piece_hide.hideable(spec)
            self.hidden = set(piece_hide.names(context.scene, spec))
            self.selected = set(selection.pieces(context))
        else:
            vl = context.view_layer
            self.available = {n for n, ob in objects.items() if ob.name in vl.objects}
            self.hidden = {n for n in self.available if objects[n].hide_get(view_layer=vl)}
            self.selected = {n for n in self.available if objects[n].select_get(view_layer=vl)}
        solo = _read(owner, SOLO)
        self.solo = (solo if solo and solo.get('scope') == self.scope
                     and set(solo['hidden']) == self.hidden else None)

    def save_open(self):
        _write(self.owner, OPEN, sorted(self.opened & self.groups.keys()))

    def reveal(self, group):
        while group:
            self.opened.add(group)
            group = self.groups[group]['parent']

    def set_hidden(self, context, hidden):
        if self.objects is None:
            piece_hide.replace_hidden(context, self.spec, hidden)
        else:
            # hide_set is view-layer local; leave animated hide_viewport and render keys alone.
            for key in (hidden ^ self.hidden) & self.available:
                self.objects[key].hide_set(key in hidden, view_layer=context.view_layer)

    def select(self, context, names, extend):
        if self.objects is None:
            mode = ('SUB' if set(names) <= self.selected else 'ADD') if extend else 'SET'
            selection.apply(context, names, mode, active=names[0], interaction=True)
            return
        vl = context.view_layer
        visible = [self.objects[n] for n in names if n in self.available
                   and self.objects[n].visible_get(view_layer=vl)]
        if not visible:
            raise ValueError("该部件当前不可见，请先打开眼睛或切换到它出现的帧")
        if not extend:
            for ob in context.selected_objects:
                ob.select_set(False, view_layer=vl)
        select = not (extend and all(ob.select_get(view_layer=vl) for ob in visible))
        for ob in visible:
            ob.select_set(select, view_layer=vl)
        if select:
            vl.objects.active = visible[0]


def _redraw(context):
    for win in context.window_manager.windows:
        for area in win.screen.areas:
            if area.type in {'VIEW_3D', 'PROPERTIES', 'OUTLINER'}:
                area.tag_redraw()


_VIEW = [
    ('FOLD', '展开或收起', '展开或收起子集合和裁片'),
    ('EXPAND', '全部展开', '展开全部集合'),
    ('COLLAPSE', '全部收起', '仅显示最上层集合和未分组裁片'),
    ('REVEAL', '定位所选', '清空搜索，展开当前选中裁片的所有父集合'),
    ('SELECT', '选取', '选中裁片或整个分支，Shift 点击可加选或取消选择'),
    ('EYE', '显示或隐藏', '切换本分支在三维视图中的显示，不改变模拟状态'),
    ('SOLO', '独显', '只显示这个分支，再点一次恢复之前的可见性'),
    ('SHOW', '全部显示', '显示所有已隐藏的服装部件，退出独显'),
]


class ZHILAN_OT_part_view(bpy.types.Operator):
    bl_idname = "zhilan.part_view"
    bl_label = "查看服装部件"
    bl_options = {'UNDO', 'INTERNAL'}

    action: EnumProperty(items=_VIEW, options=_TRANSIENT)
    group: StringProperty(default="root", options=_TRANSIENT)
    piece: StringProperty(options=_TRANSIENT)
    extend: BoolProperty(options=_TRANSIENT)

    @classmethod
    def description(cls, context, props):
        text = next((tip for key, _, tip in _VIEW if key == props.action), "")
        return f"{props.piece}\n{text}" if props.piece else text

    def invoke(self, context, event):
        self.extend = event.shift
        return self.execute(context)

    def execute(self, context):
        doc = document(context)
        if not doc or self.group not in doc.groups:
            return {'CANCELLED'}
        if self.piece and self.piece not in doc.groups[self.group]['pieces']:
            return {'CANCELLED'}
        names = [self.piece] if self.piece else tree.members(doc.groups, self.group)
        key = [self.group, self.piece]
        action = self.action
        if action == 'SELECT':
            if not names or context.mode != 'OBJECT':
                self.report({'WARNING'}, "请在物体模式选择有裁片的集合")
                return {'CANCELLED'}
            try:
                doc.select(context, names, self.extend)
            except ValueError as exc:
                self.report({'WARNING'}, str(exc))
                return {'CANCELLED'}
        elif action in {'SOLO', 'EYE', 'SHOW'}:
            target = set(names) & doc.available
            if action != 'SHOW' and not target:
                return {'CANCELLED'}
            before, save = doc.hidden, None
            if action == 'SHOW':
                hidden = set()
            elif action == 'EYE':
                hidden = before - target if target <= before else before | target
            elif doc.solo and doc.solo['key'] == key:
                hidden = set(doc.solo['before']) & doc.available
            else:
                hidden = doc.available - target
                save = dict(scope=doc.scope, key=key, hidden=sorted(hidden),
                            before=doc.solo['before'] if doc.solo else sorted(before))
            doc.set_hidden(context, hidden)
            if save:
                _write(doc.owner, SOLO, save)
            else:
                doc.owner.pop(SOLO, None)
        else:
            if action == 'FOLD':
                doc.opened.symmetric_difference_update([self.group])
            else:
                context.window_manager.zhilan_part_filter = ''
                if action == 'EXPAND':
                    doc.opened = set(doc.groups)
                elif action == 'COLLAPSE':
                    doc.opened = {'root'}
                elif action == 'REVEAL':
                    for gid, node in doc.groups.items():
                        if doc.selected.intersection(node['pieces']):
                            doc.reveal(gid)
            doc.save_open()
        _redraw(context)
        return {'FINISHED'}


_EDIT = [
    ('ADD', '新建子集合', '在这个集合中创建子集合'),
    ('RENAME', '重命名集合', '只修改集合名称'),
    ('MOVE', '将所选裁片移入', '将当前所选裁片移到这个集合，保持纸样、缝线和模拟顺序'),
    ('PARENT', '更换父集合', '将这个集合连同其子项移动到新父级下'),
    ('REMOVE', '解散集合', '子项移到上一级，所有裁片和子集合均保留'),
    ('RESET', '恢复自动分组', '移除自定义集合，按当前服装和部件重新分组'),
]


class ZHILAN_OT_part_edit(bpy.types.Operator):
    bl_idname = "zhilan.part_edit"
    bl_label = "管理部件集合"
    bl_options = {'UNDO', 'INTERNAL'}

    action: EnumProperty(items=_EDIT, options=_TRANSIENT)
    group: StringProperty(default="root", options=_TRANSIENT)
    target: StringProperty(options=_TRANSIENT)
    title: StringProperty(name="集合名称", options={'SKIP_SAVE'})

    @classmethod
    def description(cls, context, props):
        return next((tip for key, _, tip in _EDIT if key == props.action), "")

    def invoke(self, context, event):
        doc = document(context)
        if not doc or self.group not in doc.groups:
            return {'CANCELLED'}
        self._owner = doc.owner.session_uid
        title = next(name for key, name, _ in _EDIT if key == self.action)
        if self.action in {'ADD', 'RENAME'}:
            self.title = doc.groups[self.group]['name'] if self.action == 'RENAME' else ''
            return context.window_manager.invoke_props_dialog(self, width=290, title=title)
        if self.action in {'REMOVE', 'RESET'}:
            return context.window_manager.invoke_confirm(
                self, event, title=title, message=self.description(context, self))
        return self.execute(context)

    def execute(self, context):
        doc = document(context)
        if not doc or self.group not in doc.groups or getattr(self, '_owner', doc.owner.session_uid) != doc.owner.session_uid:
            self.report({'WARNING'}, "当前服装已改变，请重新选择集合")
            return {'CANCELLED'}
        groups, group = doc.groups, self.group
        try:
            if self.action == 'ADD':
                group = tree.add_group(groups, group, self.title)
            elif self.action == 'RENAME':
                tree.rename_group(groups, group, self.title)
            elif self.action == 'PARENT':
                tree.move_group(groups, group, self.target)
            elif self.action == 'MOVE':
                if not doc.selected:
                    raise ValueError("请先选择要移动的裁片")
                tree.move_pieces(groups, [p['name'] for p in doc.spec['pieces']
                                          if p['name'] in doc.selected], group)
            elif self.action == 'REMOVE':
                group = groups[group]['parent']
                tree.remove_group(groups, self.group)
            elif self.action == 'RESET':
                groups = tree.build(doc.spec)
                doc.opened = {'root'}
        except ValueError as exc:
            self.report({'WARNING'}, str(exc))
            return {'CANCELLED'}
        if doc.solo:
            doc.set_hidden(context, set(doc.solo['before']) & doc.available)
            doc.owner.pop(SOLO, None)
        if self.action == 'RESET':
            doc.owner.pop(GROUPS, None)
        else:
            _write(doc.owner, GROUPS, groups)
            doc.reveal(group)
        doc.save_open()
        context.window_manager.zhilan_part_filter = ''
        _redraw(context)
        return {'FINISHED'}


CLASSES = (ZHILAN_OT_part_view, ZHILAN_OT_part_edit)

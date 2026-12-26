# SPDX-License-Identifier: GPL-3.0-or-later
"""Edit AC9's native spec.elastic side entries using the selected 2D outline edges."""
import bpy
from bpy.props import BoolProperty, EnumProperty, FloatProperty, StringProperty
import math
from .. import store
from ..core import spec as S


def _zh():
    return True


def _key(entry):
    if entry.get('line') is not None:
        return (entry.get('piece'), entry['line'], 'line')
    side = entry.get('side') or {}
    a, b = side.get('from'), side.get('to')
    if (a and b and a[0] == b[0] and a[1] == 0 and b[1] == 1 and side.get('dir') == 1
            and 'line' not in side):
        return (entry.get('piece'), a[0])
    return None


def opening_edges(spec, names=None):
    return [(pc['name'], e['id']) for pc in spec.get('pieces', ())
            if (names is None or pc['name'] in names) and pc.get('enabled', True)
            for e in pc.get('edges', ()) if str(e.get('id','')).upper() == 'TOP_OPEN']


def _selected(spec, context, scope, reference=''):
    if scope == 'INTERNAL':
        from ..tools import draft_tool as DT
        row = DT.selected_internal(context, spec)
        return [(row[0],row[1],'line')] if row else []
    if scope == 'EDGES':
        from ..tools import draft_tool as DT
        return [(name,edge) for name,edge,_ in DT.selected_edges(spec)]
    if scope == 'ALL_OPEN':
        return opening_edges(spec)
    from ..tools import selection as SEL
    names = [reference] if reference else SEL.piece_selection(context)[0]
    return opening_edges(spec, names)


def _matching(spec, targets):
    return [e for e in spec.get('elastic', ()) if _key(e) in targets and e.get('enabled', True)]


def lengths(spec, targets):
    """The reference is always the authored contour, independent of the current draped shape."""
    pieces = S.piece_index(spec)
    out = {}
    for key in targets:
        name, edge = key[:2]
        paths = pieces.get(name,{}).get('internals' if len(key)==3 else 'edges',())
        path = next((e['pts'] for e in paths if e['id']==edge), ())
        mm = sum(math.dist(a,b) for a,b in zip(path,path[1:]))
        if not mm > 1.e-6:
            raise ValueError('所选边不存在或长度为零')
        out[key] = mm
    return out


def ratios(measured, mode, percent, mm):
    if mode == 'EACH':
        result = {k: mm/v for k,v in measured.items()}
    elif mode == 'TOTAL':
        result = dict.fromkeys(measured,mm/sum(measured.values()))
    else:
        result = dict.fromkeys(measured,percent*.01)
    if any(not .29999 <= v <= 2.00001 for v in result.values()):
        raise ValueError('放松长度需在原长的 30% 至 200% 之间')
    return {k:round(v,5) for k,v in result.items()}


def change(spec, targets, percent, width, strength, mode='RATIO', mm=0.):
    """Preserve other edges, partial spans, internal and whole-panel elastics."""
    keys = set(targets)
    if not keys:
        raise ValueError('请先选择纸样外轮廓边')
    values = ratios(lengths(spec, targets),mode,percent,mm)
    result = S.loads(S.dumps(spec))
    entries = [e for e in result.get('elastic', []) if _key(e) not in keys]
    if not 2. <= width <= 120. or not .05 <= strength <= 1.5:
        raise ValueError('松紧带设置无效')
    for key in sorted(keys):
        ratio = values[key]
        if ratio == 1.:
            continue
        name, edge = key[:2]
        entry = dict(piece=name,ratio=ratio,w=round(float(width),2),strength=round(float(strength),3))
        if len(key) == 3:
            entry['line'] = edge
        else:
            entry['side'] = {'from':[edge,0.], 'to':[edge,1.], 'dir':1}
        entries.append(entry)
    if entries:
        result['elastic'] = entries
    else:
        result.pop('elastic',None)
    return result


def button(layout, spec, targets, scope, reference=''):
    if not targets:
        return
    from ..ui import panels as U
    matched = _matching(spec,set(targets))
    label = (("开口松紧" if _zh() else "Opening Elastic") if scope in ('PIECES','ALL_OPEN') else
             ("弹性边" if _zh() else "Elastic Edge"))
    if matched:
        values = {(round(e['ratio']*100.,1), e.get('w',10.)) for e in matched}
        if len(values) == 1 and len(matched) == len(targets):
            pct, mm = values.pop()
            label += f'  {pct:g}%'
        else:
            label += f'   {len(matched)} / {len(targets)}'
    row = layout.row(align=True)
    row.enabled = not U.live_running()
    row.operator_context = 'INVOKE_DEFAULT'
    op = row.operator('zhilan.elastic_edge',text=label,icon='MOD_CLOTH')
    op.scope = scope
    op.reference = reference or ''


class AC9_OT_ElasticEdge(bpy.types.Operator):
    """沿所选边设置松紧。100% 取消松紧，下次模拟时生效"""
    bl_idname = "zhilan.elastic_edge"
    bl_label = "弹性边"
    bl_options = {'REGISTER','UNDO'}
    scope: EnumProperty(items=[('EDGES','Selected edges',''),('INTERNAL','Internal line',''),('PIECES','Selected openings',''),
                               ('ALL_OPEN','All TOP_OPEN edges','')],options={'HIDDEN','SKIP_SAVE'})
    reference: StringProperty(default='',options={'HIDDEN','SKIP_SAVE'})
    enabled: BoolProperty(name="启用弹性",default=True,options={'SKIP_SAVE'})
    mode: EnumProperty(name="输入方式",items=[('RATIO','比例','以纸样边长为基准设定自然长度'),
        ('EACH','单条长度','每条边使用相同长度'),
        ('TOTAL','总长度','按纸样边长比例分配总长度')],
        default='RATIO',options={'SKIP_SAVE'})
    length_mm: FloatProperty(name="放松长度（毫米）",min=.01,default=140.,precision=2)
    percent: FloatProperty(name="放松比例",subtype='PERCENTAGE',min=30.,max=200.,default=82.,precision=1,
        description="放松长度占纸样原长的比例，100% 取消松紧")
    width: FloatProperty(name="带宽（毫米）",default=36.,min=2.,max=120.,precision=1,
        description="只有距边缘在此范围内的布料受弹力影响")
    strength: FloatProperty(name="回缩强度",min=.05,max=1.5,default=.6,precision=2)
    grip: FloatProperty(name="静摩擦",min=0.,max=4.,default=2.1,precision=2,
        description="本场景所有弹力带的接触摩擦")

    kinetic: FloatProperty(name="动摩擦",min=0.,max=4.,default=1.6,precision=2)
    tack: BoolProperty(name="贴合后固定弹性边", default=False,
        description="弹力边贴合静态人体后仅固定已接触的顶点")
    @classmethod
    def poll(cls, context):
        from ..ui import panels as U
        return not U.live_running() and store.get(context)[0] is not None

    def invoke(self, context, event):
        spec = store.get(context)[0]
        targets = _selected(spec, context, self.scope, self.reference)
        values = _matching(spec,set(targets))
        if values:
            self.percent = 100.*values[0]['ratio']
            self.width = values[0].get('w',10.)
            self.strength = values[0].get('strength',.3)
        if not targets:
            return {'CANCELLED'}
        self.enabled = True
        self.mode = 'RATIO'
        self.length_mm = sum(lengths(spec,targets).values())*self.percent*.01
        self.grip = context.scene.ac9_cloth_sim.nedo_grip
        self.kinetic = context.scene.ac9_cloth_sim.nedo_kinetic
        self.tack = context.scene.ac9_cloth_sim.nedo_tack
        return context.window_manager.invoke_props_dialog(self,width=338)

    def draw(self, context):
        layout = self.layout
        spec = store.get(context)[0]
        targets = _selected(spec,context,self.scope,self.reference)
        zh = _zh()
        measured = lengths(spec,targets)
        total = sum(measured.values())
        layout.label(text=(f'{len(targets)} 条线 · 纸样总长 {total:.1f} mm' if zh else
                           f'{len(targets)} line(s) · pattern {total:.1f} mm'))
        layout.prop(self,'enabled',text='启用弹性' if zh else 'Elastic')
        col = layout.column()
        col.enabled = self.enabled
        col.prop(self,'mode',text='输入' if zh else 'Input')
        if self.mode=='RATIO':
            col.prop(self, 'percent', text="放松比例" if zh else "Relaxed ratio", slider=True)
        else:
            col.prop(self,'length_mm',text=('单条 (mm)' if self.mode=='EACH' else '总长 (mm)') if zh else
                     ('Each (mm)' if self.mode=='EACH' else 'Total (mm)'))
        if measured:
            try:
                rr=ratios(measured,self.mode,self.percent,self.length_mm)
                goal=sum(measured[key]*r for key,r in rr.items())
                col.label(text=('放松后总长' if zh else 'Relaxed total')+f'   {goal:.1f} mm')
            except ValueError:
                col.label(text='30% – 200%',icon='ERROR')
        col.prop(self, 'width', text="带宽 (mm)" if zh else "Width (mm)")
        col.prop(self, 'strength', text="回缩强度" if zh else "Strength")
        col.separator()
        col.label(text="本场景所有弹力带")
        row=col.row(align=True)
        row.prop(self,'grip',text="静摩擦")
        row.prop(self,'kinetic',text="动摩擦")
        col.prop(self,'tack',text="贴合后固定弹性边")
        layout.label(text="100% 取消这条边的松紧" if zh else "100% removes the edge elastic", icon='INFO')

    def execute(self, context):
        spec = store.get(context)[0]
        targets = _selected(spec, context, self.scope, self.reference)
        try:
            updated = change(spec,targets,self.percent if self.enabled else 100.,self.width,self.strength,
                             self.mode if self.enabled else 'RATIO',self.length_mm)
        except ValueError as error:
            self.report({'WARNING'}, str(error))
            return {'CANCELLED'}
        store.put(context, updated)
        if self.enabled:
            props=context.scene.ac9_cloth_sim
            if self.properties.is_property_set('grip'):
                props.nedo_grip=self.grip
            if self.properties.is_property_set('kinetic'):
                props.nedo_kinetic=min(props.nedo_grip,self.kinetic)
            if self.properties.is_property_set('tack'):
                props.nedo_tack=self.tack
        if context.screen:
            for area in context.screen.areas:
                area.tag_redraw()
        self.report({'INFO'}, f'已更新 {len(targets)} 条弹性边')
        return {'FINISHED'}


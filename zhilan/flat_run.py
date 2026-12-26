# SPDX-License-Identifier: GPL-3.0-or-later
"""Explicit batch re-sewing for a PC2 garment that has an accompanying paper job."""
import bpy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

_running = None


def set_replay(obj, scene, report):
    groups = json.loads(obj['zhilan_flat_groups'])
    stages = report['stages']
    starts = [1 + (int(entry['step']) - 1)//6 for entry in stages]
    m = obj.modifiers[obj['zhilan_stage_mask']]
    driver = m.driver_add('threshold').driver
    driver.type = 'SCRIPTED'
    driver.expression = ('(0.5' + ''.join(f'+(frame<{f})' for f in starts[1:])
                         + f')/{len(groups)}')
    obj['zhilan_layer_frames'] = json.dumps(starts)
    for marker in list(scene.timeline_markers):
        if marker.name.startswith('织岚 · '):
            scene.timeline_markers.remove(marker)
    for i, frame in enumerate(starts):
        label = groups[i][1] if len(starts) > 1 else '同时起缝'
        scene.timeline_markers.new('织岚 · '+label, frame=frame)
    scene.frame_start = 1
    scene.frame_end = int(report['frames'])
    scene.render.fps = int(report['fps'])
    scene.render.fps_base = 1.
    scene.sync_mode = 'FRAME_DROP'
    obj.update_tag()
    scene.frame_set(1)


def draw(layout, context):
    p = context.scene.zhilan
    obj = context.scene.objects.get(p.nedo_flat_object)
    layout.use_property_decorate = False
    layout.label(text='平片缝合 · GPU', icon='MOD_CLOTH')
    if obj is None:
        layout.label(text='找不到平片回放对象', icon='ERROR')
        return
    groups = json.loads(obj['zhilan_flat_groups'])
    layout.label(text=f'{sum(g[2] for g in groups)} 片纸样 · 仅使用刚体摆放')
    options = layout.column()
    options.enabled = _running is None
    options.prop(p, 'nedo_layer_seconds', text='每层至少（秒）')
    if p.nedo_layer_seconds < 2.0:
        options.label(text='平片复算每层至少等待 2 秒', icon='INFO')
    options.label(text='缝口收拢且稳定后才放下一层')
    options.label(text='已缝层固定并参与碰撞')
    row = layout.row()
    row.scale_y = 1.45
    row.operator_context = 'INVOKE_DEFAULT'
    row.operator('zhilan.sew_flat', text='取消复算' if _running else '从平片重新缝合',
                 icon='CANCEL' if _running else 'PLAY')
    if _running:
        layout.label(text=_running.status)
    else:
        layout.label(text='空格播放 · 第 1 帧查看平片')
        frames = json.loads(obj['zhilan_layer_frames'])
        layout.separator()
        layout.label(text='当前缓存 · 点击跳转')
        col = layout.column(align=True)
        for (level, title, count), f in zip(groups, frames):
            op = col.operator('screen.frame_offset', text=f'{f:04d}  {title} · {count} 片',
                              icon='KEYFRAME_HLT' if f <= context.scene.frame_current
                              and (f == frames[-1] or context.scene.frame_current < frames[frames.index(f)+1])
                              else 'KEYFRAME')
            op.delta = f - context.scene.frame_current


def _redraw(context):
    for area in context.screen.areas:
        if area.type in {'VIEW_3D', 'PROPERTIES'}:
            area.tag_redraw()


class ZHILAN_OT_SewFlat(bpy.types.Operator):
    """读取原始二维纸样、摆放矩阵与缝点，使用 GPU 重新缝合，成功后切换到新缓存"""
    bl_idname = 'zhilan.sew_flat'
    bl_label = '从平片重新缝合'
    bl_options = {'INTERNAL'}

    def invoke(self, context, event):
        global _running
        if _running:
            _running.abort = True
            return {'FINISHED'}
        from .dress import ZHILAN_OT_SimDress
        if ZHILAN_OT_SimDress.running():
            self.report({'WARNING'}, '请先停止实时模拟')
            return {'CANCELLED'}
        p = context.scene.zhilan
        self.proc = None
        self.timer = None
        self.abort = False
        try:
            self.obj = obj = context.scene.objects[p.nedo_flat_object]
            self.mod = obj.modifiers[obj['zhilan_flat_modifier']]
            if self.mod.type != 'MESH_CACHE' or self.mod.cache_format != 'PC2':
                raise ValueError('平片工程需要 PC2 缓存修改器')
            source = Path(bpy.path.abspath(obj['zhilan_flat_source'])).resolve(strict=True)
            if source.name != 'patterns.npz' or hashlib.sha256(source.read_bytes()).hexdigest() != obj['zhilan_flat_hash']:
                raise ValueError('纸样已改变，请重新建立回放网格')
            self.original = self.mod.filepath
            self.scene = context.scene
            self.folder = Path(bpy.path.abspath('//Zhilan_jobs')).resolve()
            self.folder.mkdir(exist_ok=True)
            self.out = self.folder / ('Flat_' + str(time.time_ns()))
            self.log = self.out.with_suffix('.log')
            script = Path(__file__).resolve().parent / 'solver' / 'sew_flat.py'
            python = Path(sys.prefix) / 'bin' / 'python.exe'
            args = [str(python), '-I', '-B', '-X', 'utf8', str(script), '--job', str(source.parent),
                    '--out', str(self.out), '--delay', str(max(360, round(p.nedo_layer_seconds*30)*6))]
            self.status = '正在校验二维纸样…'
            with self.log.open('xb') as f:
                self.proc = subprocess.Popen(args, cwd=self.folder, stdout=f, stderr=subprocess.STDOUT,
                                             creationflags=subprocess.CREATE_NO_WINDOW)
            self.timer = context.window_manager.event_timer_add(.18, window=context.window)
            context.window_manager.modal_handler_add(self)
            _running = self
            _redraw(context)
            return {'RUNNING_MODAL'}
        except (OSError, KeyError, RuntimeError, ValueError, TypeError) as exc:
            self.cancel(context)
            self.report({'WARNING'}, f'无法启动平片复算，{exc}')
            return {'CANCELLED'}

    def cancel(self, context):
        global _running
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
        if self.timer:
            context.window_manager.event_timer_remove(self.timer)
            self.timer = None
        _running = None
        _redraw(context)

    def modal(self, context, event):
        if event.type == 'ESC' or self.abort:
            self.cancel(context)
            self.report({'INFO'}, '已取消，保留原缓存')
            return {'CANCELLED'}
        if event.type != 'TIMER' or getattr(event, 'timer', self.timer) != self.timer:
            return {'PASS_THROUGH'}
        try:
            rc = self.proc.poll()
            lines = self.log.read_text('utf8', errors='replace').splitlines()
            if rc is None:
                for line in reversed(lines):
                    if line.startswith('STEP ') and len(line.split()) == 4:
                        _, step, end, layer = line.split()
                        self.status = f'第 {layer} 层 · 已解算 {step} 步'
                        break
                _redraw(context)
                return {'RUNNING_MODAL'}
            if rc:
                raise ValueError(lines[-1][:190] if lines else '请查看任务日志')
            report = json.loads((self.out/'done.json').read_text('utf8'))
            frames = int(report['frames'])
            target = self.out / 'cloth.pc2'
            if (context.scene != self.scene or self.mod.filepath != self.original or
                    len(self.obj.data.vertices) != report['vertices'] or
                    target.stat().st_size != 32 + frames * report['vertices'] * 12 or
                    report['source_sha256']['patterns.npz'] != self.obj['zhilan_flat_hash']):
                raise ValueError('工程或网格已改变，原缓存未替换')
            self.mod.filepath = bpy.path.relpath(str(target))
            set_replay(self.obj, self.scene, report)
            self.report({'INFO'}, f'缝合完成，共 {frames} 帧，按空格播放')
        except (OSError, ValueError, KeyError, RuntimeError, ReferenceError, TypeError) as exc:
            self.cancel(context)
            self.report({'WARNING'}, f'平片复算失败，{exc}')
            return {'CANCELLED'}
        self.cancel(context)
        return {'FINISHED'}


def register():
    bpy.utils.register_class(ZHILAN_OT_SewFlat)


def unregister():
    if _running:
        _running.cancel(bpy.context)
    bpy.utils.unregister_class(ZHILAN_OT_SewFlat)

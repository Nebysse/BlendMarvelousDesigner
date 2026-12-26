# SPDX-License-Identifier: GPL-3.0-or-later
"""Stand-alone NeDO child. Reads AC9's indexed garment and publishes Live/Stop/PC2 input."""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from nedo.engine import Preview
from nedo.layered import LayeredPreview, layer_schedule


def _report(stage, report):
    temp = stage / 'run_log_tmp.json'
    temp.write_text(json.dumps(report, allow_nan=False), encoding='utf8')
    temp.replace(stage / 'run_log.json')


class _Change:
    def __init__(self, path):
        self.path = path
        self.key = None

    def poll(self, callback):
        try:
            stat = self.path.stat()
            key = (stat.st_mtime_ns, stat.st_size)
            if self.key != key:
                value = json.loads(self.path.read_text(encoding='utf8'))
                callback(value)
                self.key = key
        except FileNotFoundError:
            if self.key is not None:
                callback(None)
                self.key = None
        except (OSError, json.JSONDecodeError):
            pass  # Windows sharing conflict. Retry after the next step.


def _publish(stage, index, points):
    try:
        temp = stage / 'live_tmp.npy'
        np.save(temp, points, allow_pickle=False)
        temp.replace(stage / 'live.npy')
        temp = stage / 'progress_tmp.txt'
        temp.write_text(f'{index} 1000000000', encoding='ascii')
        temp.replace(stage / 'progress.txt')
    except OSError:
        pass  # An open reader on Windows can briefly prevent replacement.


def _publish_layers(stage, transitions):
    """Publish activation steps before their first frame on either transport."""
    rows = []
    for t in transitions:
        row = dict(level=int(t['level']), first_step=int(t['first_step']))
        if 'locked' in t:
            # An empty list means all prior panels are still available for dragging.
            row['locked'] = t['locked']
        rows.append(row)
    tmp = stage / 'layers_tmp.json'
    try:
        tmp.write_text(json.dumps({'transitions': rows}, separators=(',', ':')), encoding='utf8')
        os.replace(tmp, stage / 'layers.json')
    except OSError:
        return False  # A Windows reader may hold the file. Retry on the next step.
    return True


class _Recording:
    """Append frames sequentially, then patch the count without buffering the run in RAM."""
    def __init__(self, stack, stage, first):
        self.path = stage / 'frames_tmp.npy'
        self.first = first
        self.stream = stack.enter_context(self.path.open('wb', buffering=1024*1024))
        self.count = 0
        self.size = self._header(0)
        self.append(first)

    def _header(self,n):
        self.stream.seek(0)
        np.lib.format.write_array_header_1_0(self.stream,dict(
            descr=self.first.dtype.str, fortran_order=False,shape=(n,*self.first.shape)))
        return self.stream.tell()

    def append(self, frame):
        self.stream.write(memoryview(np.ascontiguousarray(frame)))
        self.count += 1

    def full(self):
        if self.count%32:
            return False
        # Leave room for the additional timeline cache and Blender's own work.
        import shutil
        free=shutil.disk_usage(self.path.parent).free
        return free < (self.count+64)*self.first.nbytes//2 + 256*1024*1024

    def finish(self):
        if self._header(self.count)!=self.size:
            raise ValueError('缓存长度超出文件格式限制。')
        self.stream.close()
        self.path.replace(self.path.with_name('frames.npy'))


def run(idx_file, av_file, config, stage, max_steps=None):
    started = time.perf_counter()
    stage = Path(stage)
    cfg = json.loads(Path(config).read_text(encoding='utf8'))
    backend = cfg.get('nedo_backend', 'GPU')
    if backend not in ('GPU', 'CPU'):
        raise ValueError('Unknown simulation backend: ' + str(backend))
    label = 'CPU / XPBD' if backend == 'CPU' else 'NeDO OpenCL GPU'
    log = dict(solver='织岚 / ' + label, backend=backend, frame_s=[], checkpoint={'status':'shape_only'})
    try:
        with np.load(idx_file, allow_pickle=False) as scene, np.load(av_file, allow_pickle=False) as avatar:
            sequential = bool(layer_schedule(cfg))
            if backend == 'CPU':
                from cpu_preview import CPUPreview
                solver = CPUPreview(scene, avatar, cfg)
            else:
                solver = (LayeredPreview if sequential else Preview)(scene, avatar, cfg)
        from frame_link import connect
        from contextlib import ExitStack
        with ExitStack() as stack:
            stack.enter_context(solver)
            link=connect(len(solver.start))
            if link is not None:
                stack.callback(link.close)
            log['transport']='shared' if link is not None else 'file'
            checkpoint=0.
            publish_count=0
            published_layers=0
            log['nedo'] = solver.diagnostics
            print(label + ' initialized', json.dumps(solver.diagnostics, ensure_ascii=True), flush=True)
            keep = cfg.get('live_keep') or {}
            all_frames = bool(keep.get('all'))
            record=_Recording(stack,stage,solver.start)
            stop = stage / 'stop'
            params = _Change(stage.parent / 'params.json')
            grab = _Change(stage.parent / 'grab.json')
            t0 = time.perf_counter()
            log['setup_s'] = t0-started
            index = 0
            last_live = 0.
            while True:
                if sequential:
                    solver.prepare_step()
                params.poll(lambda d: solver.params(d or {}))
                grab.poll(solver.grab)
                s = time.perf_counter()
                frame = solver.step()
                if frame is solver.start:
                    time.sleep(1. / solver.diagnostics["fps"])
                now = time.perf_counter()
                index += 1
                log['frame_s'].append(now-s)
                changed = sequential and published_layers != len(solver.transitions)
                if changed and _publish_layers(stage, solver.transitions):
                    published_layers = len(solver.transitions)
                stopping = stop.exists()
                if stopping:
                    (stage/'stop_seen').touch()
                done = stopping or (max_steps is not None and index >= max_steps)
                if all_frames or done:
                    record.append(frame)
                    if all_frames and not done and record.full():
                        log['recording_full']=True
                        done=True
                if done or changed or not last_live or now-last_live >= 1./120.:
                    if link is not None:
                        link.write(index,frame)
                        if done or now-checkpoint >= .25:
                            checkpoint=now
                            try:
                                tmp=stage/'progress_tmp.txt'
                                tmp.write_text(f'{index} 1000000000', encoding='ascii')
                                tmp.replace(stage/'progress.txt')
                            except OSError:
                                pass
                    else:
                        _publish(stage,index,frame)
                    publish_count+=1
                    last_live = now
                if done:
                    break
            log['t_total'] = time.perf_counter()-t0
            log['stopped_at'] = index
            log['published'] = publish_count
            kept=record.count-2
            log['live_keep']=dict(sew=False,all=all_frames,kept=kept,
                  first=1 if kept else None,last=kept or None,cap=0,capped_at=None,end=index)
            record.finish()
        log['wall_s'] = time.perf_counter()-started
        _report(stage, log)
        print(label + ' stopped', index, 'frames', round(log['t_total'], 3), 's', flush=True)
    except Exception as exc:
        msg=str(exc)
        if not any('一' <= ch <= '鿿' for ch in msg):
            msg=('请检查显卡的 OpenCL 驱动和模拟组件。' if any(k in msg.lower() for k in ('opencl','gpu','dll','driver','native'))
                 else '无法完成模拟，请检查版型、缝线和碰撞体。')+' 详情见 stdout.txt'
        if backend == 'CPU' and not any('一' <= ch <= '鿿' for ch in str(exc)):
            msg = str(exc) + ' · 详情见 stdout.txt'
        log['error'] = label + ' · ' + msg
        _report(stage, log)
        raise


if __name__ == '__main__':
    run(*sys.argv[1:])

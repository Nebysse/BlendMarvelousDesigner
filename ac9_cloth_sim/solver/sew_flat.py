# SPDX-License-Identifier: GPL-3.0-or-later
"""Strict GPU sewing. One folder per garment. No cached garment or target input."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys
import time
from types import SimpleNamespace

import numpy as np

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from nedo.flat_patterns import place_flat, validate_flat


def require(ok, message):
    if not ok:
        raise ValueError(message)


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf8')


def read_job(job, delay=None, simultaneous=False):
    spec = json.loads((job / 'config.json').read_text('utf-8-sig'))
    with np.load(job / 'patterns.npz', allow_pickle=False) as npz:
        require(set(npz.files) == {'flat', 'offs', 'F', 'E_st', 'placements'},
                '纸样输入只能含二维坐标、分片起点、三角面、缝点与刚体摆放矩阵。')
        q = {k: npz[k] for k in npz.files}
    q['Xinit'] = place_flat(q['flat'], q['offs'], q.pop('placements'))
    with np.load(job / 'avatar.npz', allow_pickle=False) as npz:
        av = {k: npz[k] for k in ('body_co', 'body_tri')}
    body, tri = av['body_co'], av['body_tri']
    require(body.ndim == tri.ndim == 2 and body.shape[1] == tri.shape[1] == 3 and
            np.isfinite(body).all() and tri.dtype.kind in 'iu' and len(tri) and
            tri.min() >= 0 and tri.max() < len(body), '人体碰撞体格式无效。')
    allowed = {'nedo_names', 'layers', 'nedo_layer_delay', 'steps', 'elastic', 'fabric_pieces',
               'mi', 'density', 'friction_epsilon', 'nedo_grip', 'nedo_kinetic', 'sewing'}
    require(not set(spec).difference(allowed), '不支持的纸样配置项 ' + str(sorted(set(spec).difference(allowed))))
    names = spec['nedo_names']
    ranks = spec['layers']
    require(set(ranks) == set(names) and all(type(i) is int and 0 <= i <= 255 for i in ranks.values()),
            '每片纸样必须明确分配到 0–255 层。')
    require(all(e['piece'] in ranks for e in spec.get('elastic', [])), '弹性设置引用了不存在的纸样。')
    levels = sorted(set(ranks.values()))
    delay = spec['nedo_layer_delay'] if delay is None else delay
    steps = spec['steps']
    require(type(delay) is int and 360 <= delay <= 1800 and not delay % 6 and type(steps) is int and steps > 0,
            '每层至少等待 2 秒，步数应为 360–1800 且为 6 的倍数。')
    concurrent = simultaneous or len(levels) == 1
    if concurrent:
        levels = [min(levels)]
    steps = max(steps, len(levels) * delay)
    options = dict(start_radius_mm=None, radius_mm=1.4, body_mm=3.6, body_ke=550., cloth_ke=450.,
                   refresh=4, gravity_start=0, gravity_by_layer={}, thin_start=150, late_age=0, motion='age')
    overrides = spec.get('sewing', {})
    require(not set(overrides).difference(options), '不支持的缝合参数。')
    options.update(overrides)
    a = SimpleNamespace(**options, steps=steps, delay=delay, concurrent=concurrent, levels=levels)
    require(type(a.refresh) is int and a.refresh > 0 and 0 <= a.gravity_start <= steps-115 and 0 <= a.thin_start <= steps and a.motion in ('age','global') and
            0 <= a.late_age < 155 and 0 < a.radius_mm <= 3 and
            (a.start_radius_mm is None or 0 < a.start_radius_mm <= 3.) and
            0 < a.body_mm <= 6 and 0 < a.body_ke <= 1600 and 0 < a.cloth_ke <= 1600, '缝合参数超出范围。')
    require(all(k in {str(i) for i in ranks.values()} and type(t) is int and 0 <= t <= delay-115
                for k,t in a.gravity_by_layer.items()), '分层重力起点无效。')
    cfg = dict(spec, fps=180, nedo_layer_delay=delay, nedo_sequential=not concurrent, live=True,
               nedo_mode='BALANCED', nedo_strict_flat=True, nedo_wait_fit=True, nedo_support=0., nedo_grip=spec.get('nedo_grip', 3.5),
               nedo_tack=False, nedo_pattern_bands=False, nedo_paper_rest=True, nedo_stabilize=True)
    report = validate_flat(q, cfg)
    require(len(q['E_st']), '平片缝合至少需要一对缝点。')
    order = [0 if concurrent else levels.index(ranks[n]) for n in names]
    layers = np.repeat(order, np.diff(np.r_[q['offs'], len(q['flat'])]))
    report['source_sha256'] = {n: hashlib.sha256((job / n).read_bytes()).hexdigest()
                               for n in ('patterns.npz', 'avatar.npz', 'config.json')}
    report.update(steps=steps, delay=delay, simultaneous=concurrent, levels=levels, sewing=options)
    return q, av, cfg, layers, report, a


def strength(age):
    return .008 + 159.992 * np.minimum(1., age / 240.) ** 4


class Physics:
    """Original physical sewing schedule, with an independent spring age for each seam."""
    def __init__(self, a, q, layers):
        self.a = a
        self.E = q["E_st"]
        self.layer = layers
        self.start = q["Xinit"].astype("f") / np.float32(1000.)
        self.records = []
        self.seam_group = self.layer[self.E].max(axis=1)
        self.enter = []
        self.step_number = 1
        self.attempts = {}
        self.retries = []
        self.checkpoint = None

    def hook(self, preview, stage_index, active_global_vertices):
        ids = np.asarray(active_global_vertices, dtype=int)
        layer = int(stage_index)
        a = self.a
        self.enter.append(self.step_number - 1)
        if layer:
            require(self.enter[-1]-self.enter[-2] >= a.delay, "前一层等待不足。")
        require(np.array_equal(np.sort(ids), np.flatnonzero(self.layer <= layer)),
                f"Stage {layer} has incorrect membership")
        self.cur_layer = layer
        self.attempt = self.attempts.get(layer, 0)
        self.inactive = np.flatnonzero(self.layer > layer)
        preview.op.config.enable_self_collision = True
        preview.op.config.enable_dat = False
        op = preview.op
        c = op.config
        c.damping_rate = 14
        c.cloth_friction = .14
        c.friction = .41
        c.tri_ke = 50.
        c.tri_ka = 88.
        c.body_contact_radius = a.body_mm * .001
        c.body_contact_stiffness = a.body_ke
        c.cloth_contact_radius = a.radius_mm * .001
        c.cloth_contact_stiffness = a.cloth_ke
        c.query_radius = max(.0044, 2.5 * c.cloth_contact_radius)
        model = op.model
        require(preview.has_body and not preview.support and not preview.frozen
                and preview.diagnostics["gpu_only"] and preview.substeps == 2
                and preview.iterations == 5 and not preview.diagnostics["merged_stitches"],
                "Unexpected support, weld or solver settings")
        require(not len(op.pin_indices) and preview.force is None, "Position targets are not allowed")
        require(np.all(model.stitch_ratios == 0), "Unexpected stitch topology")
        # The local model may reorder edges or active charts.
        pair = ids[preview.mapping.first[model.stitch_indices[:, :2]]]
        expected = self.E[self.seam_group <= layer]
        def ordered(z):
            return np.sort(np.sort(z.astype(np.int64), axis=1) @ [len(self.layer), 1])
        require(np.array_equal(ordered(pair), ordered(expected)), "Incorrect seam set")
        self.birth = np.array(self.enter)[self.layer[pair].max(axis=1)]
        # Only previously accepted, simulated layers become fixed colliders.
        # Newly arriving paper is never pinned or pulled toward any target.
        self.held = self.layer[ids] < layer
        if layer:
            prev = self.held[preview.mapping.first]
            if self.attempt:
                from nedo.engine import y_up
                held = y_up(self.checkpoint[ids[prev]])
                preview.state.positions[prev] = held
                preview.state.prev_frame_pos[prev] = held
            preview.frozen = frozenset(np.asarray(preview.names)[np.unique(preview.part[self.held])])
            preview._sync_pins()
            preview.state.velocity[prev] = 0
            preview.state.previous_velocity[prev] = 0
        require(np.array_equal(op.model.pinned, self.held[preview.mapping.first]), "固定集合包含新裁片。")
        self.locked = len(op.pin_indices)
        # Sparse hanging panels use continuous contact projection.
        self.sparse = (self.seam_group == layer).sum() * 100 < (~self.held).sum()
        if self.sparse:
            c.damping_rate = 18.
            c.enable_dat = True
        model.hinge_edge_ke[:] *= 2.25
        op._geom_version += 1
        if self.attempt:
            c.enable_dat = (self.sparse or self.attempt == 2)
            c.damping_rate = (22., 10., 35.)[self.attempt-1]
        self.records.append(dict(step=self.step_number, group=a.levels[layer], pieces=len(preview.names), count=len(ids),
                                 seams=len(pair), held=self.locked, gpu=preview.diagnostics["gpu"]))
        print("LAYER", self.records[-1], flush=True)
        self.updated = False

    def before(self, preview, n):
        op = preview.op
        model = op.model
        require(preview.force is None and len(op.pin_indices) == self.locked
                and op.config.enable_self_collision, "Unexpected external constraint")
        t = self.a.gravity_by_layer.get(str(self.a.levels[self.cur_layer]), self.a.gravity_start)
        if not self.sparse and self.attempt == 2:
            op.config.enable_dat = n-self.enter[-1] < 100
        if self.attempt and self.sparse:
            t = (0, 75, 140)[self.attempt-1]
        op.config.gravity = 9.81 * min(1., max(0., (n - self.enter[-1] - t) / 115.))
        if self.a.start_radius_mm is not None:
            u = max(0., min(1., (self.a.thin_start + 150 - (n - self.enter[-1])) / 150.))
            r = self.a.radius_mm + (self.a.start_radius_mm-self.a.radius_mm) * u*u*(3.-2.*u)
            op.config.cloth_contact_radius = r * .001
            op.config.query_radius = max(.0044, 2.5 * op.config.cloth_contact_radius)
        K = float(strength(n - self.enter[-1]))
        if self.sparse:
            # A cape is held by only a few stitches. Suppress pendulum
            # oscillation after the take-up, leaving the constraints active.
            blend = min(1., max(0., (n - self.enter[-1] - 155.) / 90.))
            op.config.damping_rate = 18. + 402. * blend + 480. * min(1., max(0., (n - self.enter[-1]-450)/180.))
        if self.attempt and self.sparse:
            op.config.damping_rate = (25., 15., 45.)[self.attempt-1] + 560.*blend
        op.config.stitch_stiffness = K
        age = n - self.birth
        # All old seams have two fixed endpoints. Restart the physical
        # spring ramp for the newly admitted seams and enable projection
        # only after the initial pull, without age-dependent pseudo-targets.
        project_at = 155
        if self.updated and not np.any(age == project_at):
            return
        idx = model.stitch_indices
        idx[:, 2] = np.where(age < project_at, idx[:, 0], idx[:, 1])
        op._geom_version += 1
        self.updated = True


def run(job, out, args):
    q, av, cfg, layers, report, a = read_job(job, args.delay, args.simultaneous)
    print('PATTERNS', json.dumps(report, ensure_ascii=False), flush=True)
    if args.check:
        return report
    from nedo.engine import Preview
    from nedo.layered import LayeredPreview
    out.mkdir(parents=True, exist_ok=False)
    physics = Physics(a, q, layers)
    start = physics.start
    t0 = time.perf_counter()
    temporary = out / 'cloth.partial'
    stride = 6
    count = 1
    with temporary.open('xb') as f, (
        Preview(q, av, cfg, separate=np.ones(len(start), bool)) if a.concurrent
        else LayeredPreview(q, av, cfg, physics.hook)
    ) as solver:
        f.write(struct.pack('<12siiffi', b'POINTCACHE2\0', 1, len(start), 1., 1., 0))
        f.write(start.tobytes())
        if a.concurrent:
            physics.hook(solver, 0, np.arange(len(start)))
        last_duration = max(a.delay, a.steps - (len(a.levels)-1)*a.delay)
        n = 0
        x = start
        while True:
            n += 1
            physics.step_number = n
            if not a.concurrent:
                if solver.advance:
                    physics.checkpoint = x.copy()
                solver.prepare_step()
            cur = solver if a.concurrent else solver.current
            physics.before(cur, n)
            try:
                x = solver.step()
                if (not a.concurrent and physics.cur_layer == len(a.levels)-1
                        and n - physics.enter[-1] >= last_duration + 900
                        and not solver.transitions[-1].get('settled')):
                    raise ValueError("末层未稳定，已停止。")
            except (RuntimeError, ValueError) as exc:
                if (a.concurrent or physics.attempt >= 3 or
                        not any(word in str(exc) for word in ('未稳定', '超出安全范围'))):
                    raise
                # Only retry the failed group, from its original flat panels
                # and the exact accepted positions of the preceding stage.
                stage = physics.cur_layer
                physics.attempts[stage] = physics.attempt + 1
                physics.retries.append(dict(level=a.levels[stage], reason=str(exc), step=n))
                print('RETRY', a.levels[stage], str(exc), flush=True)
                n = physics.enter.pop()
                physics.records.pop()
                solver.close()
                solver.transitions.pop()
                solver.index, solver.advance, solver.steps = stage-1, True, n
                count = 1 + n // stride
                f.seek(32 + start.nbytes * count)
                f.truncate()
                x = physics.checkpoint if stage else start
                continue
            require(x.shape == start.shape and np.isfinite(x).all(), '求解输出无效。')
            require(cur.force is None and len(cur.op.pin_indices) == physics.locked, '固定点状态异常。')
            if n % stride == 0:
                ii = physics.inactive
                if len(ii):
                    require(np.array_equal(x[ii], start[ii]), '等待中的裁片发生了位移。')
                f.write(x.tobytes())
                count += 1
            stage = physics.cur_layer
            age = n - physics.enter[-1]
            if n == 1 or n % 30 == 0:
                print('STEP', n, a.steps, a.levels[stage], flush=True)
            if not a.concurrent and age >= a.delay and (age-a.delay) % 90 == 0:
                print("CHECK",solver.transitions[-1],flush=True)
            if stage == len(a.levels)-1 and age >= last_duration and n % stride == 0:
                if a.concurrent or solver.transitions[-1].get('settled'):
                    break
                require(age < last_duration + 900, "末层未达到稳定条件，已中止。")
        f.seek(28)
        f.write(struct.pack('<i', count))
        if not a.concurrent:
            report['transitions'] = solver.transitions
    require(not len(physics.inactive) and len(physics.records)==len(a.levels), '存在未激活的层。')
    if args.npy:
        np.save(out/'frames.npy', np.memmap(temporary, mode='r', dtype='<f4', offset=32,
                                             shape=(count,len(start),3)))
    E = q['E_st']
    def gap(y):
        d = np.linalg.norm(y[E[:, 0]] - y[E[:, 1]], axis=1)*1000.
        return dict(zip(('p50','p95','max'), np.quantile(d, [.5,.95,1.]).tolist()))
    report.update(retries=physics.retries, seconds=time.perf_counter()-t0, stages=physics.records, new_panel_pins=0, targets=0,
                  frames=count, steps=n, fps=30, solver_hz=180, start_gap_mm=gap(start), end_gap_mm=gap(x))
    temporary.rename(out/'cloth.pc2')
    dump(out/'done.json', report)
    print('DONE', json.dumps(report['end_gap_mm']), flush=True)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--job', type=Path, help='一个纸样任务目录')
    g.add_argument('--batch', type=Path, help='批量模式，按名称逐一计算子目录')
    p.add_argument('--out', type=Path, help='新的输出目录，禁止覆盖')
    p.add_argument('--check', action='store_true', help='只检查版型和输入')
    p.add_argument('--simultaneous', action='store_true', help='全部同时起缝，用于对照')
    p.add_argument('--delay', type=int, help='替换层间等待步数')
    p.add_argument('--npy', action='store_true', help='另存全精度 float32 逐步坐标')
    a = p.parse_args()
    if not a.check and (not a.out or a.out.exists()):
        p.error('请选择尚不存在的输出目录。')
    if a.job:
        run(a.job, a.out, a)
        return
    jobs = sorted(x for x in a.batch.iterdir() if x.is_dir())
    if not jobs:
        p.error('批量目录下没有纸样任务。')
    results = {}
    if not a.check:
        a.out.mkdir(parents=True)
    for job in jobs:
        try:
            data = run(job, None if a.check else a.out/job.name, a)
            results[job.name] = dict(ok=True, report=data)
        except Exception as exc:
            results[job.name] = dict(ok=False, error=str(exc))
        print('JOB', job.name, results[job.name]['ok'], flush=True)
    if not a.check:
        dump(a.out/'batch.json', results)
    if any(not r['ok'] for r in results.values()):
        raise ValueError({k:v['error'] for k,v in results.items() if not v['ok']})


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print('ERROR', str(exc), file=sys.stderr, flush=True)
        sys.exit(1)

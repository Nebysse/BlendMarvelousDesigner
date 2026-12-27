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

if __package__:
    from .nedo.flat_patterns import place_flat, validate_flat
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from nedo.flat_patterns import place_flat, validate_flat


def require(ok, message):
    if not ok:
        raise ValueError(message)


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf8')


def read_job(job):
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
    # Obsolete scheduling metadata in saved jobs must never reach the solver.
    for key in ('layers', 'nedo_sequential', 'nedo_layer_delay'):
        spec.pop(key, None)
    allowed = {'nedo_names', 'steps', 'elastic', 'fabric_pieces',
               'mi', 'density', 'friction_epsilon', 'nedo_grip', 'nedo_kinetic', 'sewing'}
    require(not set(spec).difference(allowed), '不支持的纸样配置项 ' + str(sorted(set(spec).difference(allowed))))
    names = spec['nedo_names']
    require(all(e['piece'] in names for e in spec.get('elastic', [])), '弹性设置引用了不存在的纸样。')
    steps = spec['steps']
    require(type(steps) is int and steps > 0, '模拟步数必须为正整数。')
    # At least two seconds for take-up, ending on a complete 30 fps sample.
    steps = max(360, (steps + 5) // 6 * 6)
    options = dict(start_radius_mm=None, radius_mm=1.4, body_mm=3.6, body_ke=550., cloth_ke=450.,
                   refresh=4, gravity_start=0, thin_start=150, late_age=0, motion='age')
    overrides = spec.pop('sewing', {})
    overrides.pop('gravity_by_layer', None)
    require(not set(overrides).difference(options), '不支持的缝合参数。')
    options.update(overrides)
    a = SimpleNamespace(**options, steps=steps)
    require(type(a.refresh) is int and a.refresh > 0 and 0 <= a.gravity_start <= steps-115 and 0 <= a.thin_start <= steps and a.motion in ('age','global') and
            0 <= a.late_age < 155 and 0 < a.radius_mm <= 3 and
            (a.start_radius_mm is None or 0 < a.start_radius_mm <= 3.) and
            0 < a.body_mm <= 6 and 0 < a.body_ke <= 1600 and 0 < a.cloth_ke <= 1600, '缝合参数超出范围。')
    cfg = dict(spec, fps=180, live=True,
               nedo_mode='BALANCED', nedo_strict_flat=True, nedo_support=0., nedo_grip=spec.get('nedo_grip', 3.5),
               nedo_tack=False, nedo_pattern_bands=False, nedo_paper_rest=True, nedo_stabilize=True)
    report = validate_flat(q, cfg)
    require(len(q['E_st']), '平片缝合至少需要一对缝点。')
    report['source_sha256'] = {n: hashlib.sha256((job / n).read_bytes()).hexdigest()
                               for n in ('patterns.npz', 'avatar.npz', 'config.json')}
    report.update(steps=steps, simultaneous=True, sewing=options)
    return q, av, cfg, report, a


def strength(age):
    return .008 + 159.992 * np.minimum(1., age / 240.) ** 4


class Physics:
    """Every seam takes up slack from the first step, with no pre-pinned panels."""
    def __init__(self, preview, a, q):
        self.a = a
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
        # The solver may reorder edges or active charts.
        pair = preview.mapping.first[model.stitch_indices[:, :2]]
        n = len(q['flat'])

        def ordered(z):
            return np.sort(np.sort(z.astype(np.int64), axis=1) @ [n, 1])

        require(np.array_equal(ordered(pair), ordered(q['E_st'])), "Incorrect seam set")
        require(not np.any(op.model.pinned), "固定集合包含新裁片。")
        # Sparse hanging panels use continuous contact projection.
        self.sparse = len(pair) * 100 < n
        if self.sparse:
            c.damping_rate = 18.
            c.enable_dat = True
        model.hinge_edge_ke[:] *= 2.25
        op._geom_version += 1
        self.record = dict(step=1, pieces=len(preview.names), count=n, seams=len(pair),
                           held=0, gpu=preview.diagnostics["gpu"])
        print("SEW", self.record, flush=True)

    def before(self, preview, n):
        op = preview.op
        model = op.model
        require(preview.force is None and not len(op.pin_indices)
                and op.config.enable_self_collision, "Unexpected external constraint")
        op.config.gravity = 9.81 * min(1., max(0., (n - self.a.gravity_start) / 115.))
        if self.a.start_radius_mm is not None:
            u = max(0., min(1., (self.a.thin_start + 150 - n) / 150.))
            r = self.a.radius_mm + (self.a.start_radius_mm-self.a.radius_mm) * u*u*(3.-2.*u)
            op.config.cloth_contact_radius = r * .001
            op.config.query_radius = max(.0044, 2.5 * op.config.cloth_contact_radius)
        op.config.stitch_stiffness = float(strength(n))
        if self.sparse:
            # A cape is held by only a few stitches. Suppress pendulum
            # oscillation after the take-up, leaving the constraints active.
            blend = min(1., max(0., (n - 155.) / 90.))
            op.config.damping_rate = 18. + 402. * blend + 480. * min(1., max(0., (n - 450)/180.))
        # Start seam projection only after the initial pull.
        if n in (1, 155):
            idx = model.stitch_indices
            idx[:, 2] = idx[:, 0 if n == 1 else 1]
            op._geom_version += 1


def run(job, out, args):
    q, av, cfg, report, a = read_job(job)
    print('PATTERNS', json.dumps(report, ensure_ascii=False), flush=True)
    if args.check:
        return report
    if __package__:
        from .nedo.engine import Preview
    else:
        from nedo.engine import Preview
    out.mkdir(parents=True, exist_ok=False)
    start = q['Xinit'].astype('f') / np.float32(1000.)
    t0 = time.perf_counter()
    temporary = out / 'cloth.partial'
    stride = 6
    count = 1
    with temporary.open('xb') as f, Preview(q, av, cfg, separate=np.ones(len(start), bool)) as solver:
        physics = Physics(solver, a, q)
        f.write(struct.pack('<12siiffi', b'POINTCACHE2\0', 1, len(start), 1., 1., 0))
        f.write(start.tobytes())
        for n in range(1, a.steps + 1):
            physics.before(solver, n)
            x = solver.step()
            require(x.shape == start.shape and np.isfinite(x).all(), '求解输出无效。')
            require(solver.force is None and not len(solver.op.pin_indices), '固定点状态异常。')
            if n % stride == 0:
                f.write(np.ascontiguousarray(x, dtype='<f4').tobytes())
                count += 1
            if n == 1 or n % 30 == 0:
                print('STEP', n, a.steps, flush=True)
        f.seek(28)
        f.write(struct.pack('<i', count))
    if args.npy:
        np.save(out/'frames.npy', np.memmap(temporary, mode='r', dtype='<f4', offset=32,
                                             shape=(count,len(start),3)))
    E = q['E_st']
    def gap(y):
        d = np.linalg.norm(y[E[:, 0]] - y[E[:, 1]], axis=1)*1000.
        return dict(zip(('p50','p95','max'), np.quantile(d, [.5,.95,1.]).tolist()))
    report.update(seconds=time.perf_counter()-t0, stages=[physics.record], new_panel_pins=0, targets=0,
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

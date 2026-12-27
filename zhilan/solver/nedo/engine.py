# SPDX-License-Identifier: GPL-3.0-or-later
"""NeDO for one static-avatar AC9 Live stage. No bpy, one solver per child process."""
import ctypes
import math
import time
import numpy as np

from .core import LearnedOptimizer, load_weights, build_cloth_model, NedoSolver, SimConfig
from .core.native_bridge import require_native_backend
from .seams import close_seams
from .elastic import Elasticity, support_scales, tension_scales


def y_up(points):
    """Blender Z up to NeDO Y up. A proper rotation preserves triangle winding."""
    p = np.asarray(points, dtype=np.float32)
    return np.ascontiguousarray(np.stack((p[..., 0], p[..., 2], -p[..., 1]), axis=-1))


def z_up(points):
    p = np.asarray(points, dtype=np.float32)
    return np.ascontiguousarray(np.stack((p[..., 0], -p[..., 2], p[..., 1]), axis=-1))


def _points(p, name):
    p = np.ascontiguousarray(p, dtype=np.float32)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError(name + "的坐标无效。")
    return p


def _indices(indices, n, width, name):
    a = np.asarray(indices)
    if not a.size:
        return np.empty((0, width), np.int32)
    if (a.ndim != 2 or a.shape[1] != width or a.dtype.kind not in "iu" or
            a.min() < 0 or a.max() >= n or n > np.iinfo(np.int32).max):
        raise ValueError(name + "的索引无效。")
    return np.ascontiguousarray(a, np.int32)



def _open_backend():
    """The Windows NVIDIA compiler misses its cache when dep-*.d cannot use a Unicode TEMP."""
    import os
    if os.name != 'nt' or all(os.getenv(k, '').isascii() and len(os.getenv(k, '')) < 190
                               for k in ('TMP', 'TEMP', 'TMPDIR')):
        return require_native_backend()
    root = os.environ.get('LOCALAPPDATA')
    if not root:
        return require_native_backend()
    folder = os.path.join(root, 'Temp')
    if not folder.isascii():
        from compiler_paths import ascii_alias
        folder = ascii_alias(folder)
    if not folder.isascii() or not os.path.isdir(folder):
        return require_native_backend()
    old = {key: os.getenv(key) for key in ('TMP', 'TEMP', 'TMPDIR')}
    try:
        # Only this isolated solver child, only during driver initialization.
        os.environ.update({key: folder for key in old})
        return require_native_backend()
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

class _LiveSolver(NedoSolver):
    fixed_query = False

    def _effective_sc_radii(self, state=None, substeps=1):
        # Dense garments use short trust regions. Lighter sheets can afford
        # the original velocity-aware radius and multiple predictions to fall.
        self.extra_predictions = 0
        if getattr(self, 'manual_pull', False) and self.fixed_query:
            self.extra_predictions = 5
            return self.config.cloth_contact_radius, self.config.query_radius
        if self.fixed_query or self.config.moving_base:
            return self.config.cloth_contact_radius, self.config.query_radius
        radius, query = super()._effective_sc_radii(state, substeps)
        # On a fast fall an enlarged broadphase sphere fills the pair list
        # with non-contacting neighbours. Spend the extra distance on bounded,
        # conditional GPU projection passes instead of quadratic pair growth.
        limit = max(self.config.query_radius, min(.012, 1.55 * self._p5_rest_edge))
        if query > limit:
            self.extra_predictions = min(15, math.ceil(6*(query / limit - 1.)))
            query = limit
        return radius, query


class Preview:
    """A resident OpenCL cloth simulation. Public arrays use metres in AC9 vertex order."""
    def __init__(self, scene, avatar, cfg, *, separate=None, fitted=None, network=None, collider=None):
        tier = cfg['nedo_mode']
        if tier not in ('QUICK', 'BALANCED') or not cfg.get('live'):
            raise ValueError('请选择快速或精细模式，启动 NeDO 实时模拟。')
        self.start = _points(scene['Xinit'], '服装') / np.float32(1000.)
        n = len(self.start)
        faces = _indices(scene['F'], n, 3, '网格面')
        pairs = _indices(scene['E_st'], n, 2, '缝合点')
        body = _points(avatar['body_co'], '人体模型')
        tris = _indices(avatar['body_tri'], len(body), 3, '人体模型')
        names = list(cfg['nedo_names'])
        starts = np.asarray(scene['offs'])
        if (not names or len(names) != len(set(names)) or starts.shape != (len(names),) or
                starts.dtype.kind not in 'iu' or starts[0] != 0 or
                (starts[1:] < starts[:-1]).any() or starts[-1] >= n):
            raise ValueError('裁片的排列与网格不一致，请重新生成服装网格。')
        self.names = names
        self.part = np.repeat(np.arange(len(names), dtype='i'), np.diff(np.r_[starts, n]))
        self.frozen = frozenset(cfg.get('frozen_pieces', ()))
        self.hard = np.zeros(n, bool)
        for pin in cfg.get('pins', []):
            inds = _indices(np.asarray(pin['verts']).reshape(-1, 1), n, 1, '固定点').ravel()
            weight = np.broadcast_to(np.asarray(pin.get('w', 1.)), inds.shape)
            self.hard[inds[weight > 0.]] = True
        pin = self.hard | self._held(self.frozen)
        no_merge = pin if separate is None else pin | separate
        scales = tension_scales(names, cfg.get('nedo_tension', {}))
        if scales is not None:
            # A gathered seam must be able to shorten on the reinforced side.
            # Keep the two charts coupled by stitches, without sharing mass.
            no_merge = no_merge | (scales[self.part] > 1.)
        mapping = self.mapping = close_seams(y_up(self.start), faces, pairs, pinned=no_merge)
        s = mapping.pairs
        stitch = np.column_stack((s, s[:, 1])), np.zeros(len(s), 'f')
        count = len(mapping.x)
        fps = float(cfg.get('fps', 60.))
        if not (1 <= fps <= 1000):
            raise ValueError('模拟帧率无效。')
        self.substeps = (1 if tier == 'QUICK' else 2) * max(1, int(np.ceil(50./fps)))
        self.support = float(cfg.get('nedo_support', 0.))
        if not (0 <= self.support <= 1):
            raise ValueError('支撑强度无效。')
        local_support = cfg.get('nedo_piece_support', {})
        support = support_scales(names, local_support, self.support)
        self.has_body = len(tris) > 0
        if fitted is None:
            fitted = bool(cfg.get('elastic')) or (self.has_body and (bool(len(pairs)) or count >= 12000))
        supported = fitted and self.support >= .5
        if self.has_body and not fitted:
            # A free sheet can cross the collider shell in one 1/60 s fall.
            # Keep the body query interval <= 1/120 s even in the quick tier.
            self.substeps = max(self.substeps, int(np.ceil(120./fps)))
        self.iterations = 4 if tier == 'QUICK' else 5
        # NeDO uses an isotropic 3D rest mesh. Keep relative piece density and bending
        # differences within a well-conditioned range around the preview material.
        defs = cfg.get('fabric_pieces') or {}
        d_ref = float((cfg.get('mi') or {}).get('D', 2e-6))
        fabrics = [defs.get(name, {}) for name in names]
        density = np.clip([float(f.get('rho', cfg.get('density', .1))) for f in fabrics], .05, .35)
        bending = np.sqrt(np.clip([float(f.get('D', d_ref))/max(d_ref, 1e-10) for f in fabrics], .16, 9.))
        if not np.isfinite(density).all() or not np.isfinite(bending).all():
            raise ValueError('面料参数无效。')
        def mapped(values):
            sums = np.bincount(mapping.forward, weights=values[self.part], minlength=count)
            return (sums / np.bincount(mapping.forward, minlength=count)).astype('f')
        # AC9 solves with its own strain law, rest charts and a seam ramp. This is
        # deliberately a separate preview preset, not an AC9 material conversion.
        self.gravity = abs(float(cfg.get('gravity_z', -9.81))) or 9.81
        # At a seam sewn against a fixed panel, the two sides approach zero
        # distance. Use the fitted garment's shorter initial contact search
        # here too. The velocity-aware expansion still applies to free sheets.
        anchored = np.any(pin[pairs[:, 0]] != pin[pairs[:, 1]])
        query_radius = .0019 if supported else (.0023 if fitted or anchored else .004)
        settings = SimConfig(
            dt=1. / (fps * self.substeps), iterations=self.iterations,
            stabilize=bool(cfg.get('nedo_stabilize', True)),
            initialization='adaptive' if fitted else 'gravity',
            gravity=self.gravity if cfg.get('gravity_z', -9.81) else 0.,
            gravity_dir=(0., -1., 0.), density=.1, tri_ke=12., tri_ka=24., edge_ke=.000045,
            damping_rate=10. if supported else (4. if fitted else 1.5), friction=.8, cloth_friction=.5,
            friction_eps=float(np.clip(cfg.get('friction_epsilon',.001),.0001,.1)),
            body_contact_radius=float(np.clip(cfg.get('body_gap', .002), .0005, .005)),
            body_contact_stiffness=130., cloth_contact_stiffness=80., stitch_stiffness=30.,
            cloth_contact_radius=.00025, query_radius=query_radius,
            enable_self_collision=True, enable_dat=True, reuse_contacts=True)
        t_backend = time.perf_counter()
        backend = _open_backend()
        t_mesh = time.perf_counter()
        if not backend.has_gpu:
            raise RuntimeError('找不到支持 OpenCL 的显卡，请检查显卡驱动。织岚仅支持 GPU 模拟。')
        batches = 1 if supported else (2 if fitted else 6)
        if not hasattr(backend.lib, 'zhilan_gpu_abi') or backend.lib.zhilan_gpu_abi() != 3:
            raise RuntimeError('GPU 动态库与插件版本不匹配，请重新安装织岚并重启 Blender。')
        ptr = ctypes.c_void_p
        self._copy = backend.lib.zhilan_copy_frame
        self._copy.argtypes = (ctypes.c_int, ctypes.c_int, ptr, ptr, ptr, ctypes.c_float)
        self._copy.restype = ctypes.c_int
        self._mask = backend.lib.zhilan_grip_mask
        self._mask.argtypes = (ctypes.c_int, ptr, ctypes.c_float, ptr)
        self._mask.restype = ctypes.c_int
        select = backend.lib.ac9_nedo_dat_batches
        select.argtypes = [ctypes.c_int]
        select.restype = None
        select(batches)
        self._set_batches, self._normal_batches = select, batches
        self._pulling = False
        model = build_cloth_model(mapping.x, mapping.faces, pinned=pin[mapping.first],
                                  stitches=stitch, vertex_density=mapped(density),
                                  vertex_edge_ke=mapped(.000045 * bending))
        paper_rest = bool(cfg.get('nedo_paper_rest'))
        if paper_rest:
            from .paper_metric import apply_paper_metric
            anchors = self.frozen.intersection(cfg.get('assembly_anchors', ()))
            apply_paper_metric(backend, scene, faces, mapping, model,
                               static=self._held(anchors) if anchors else None)
        self.elastic = Elasticity(cfg, scene, faces, self.part, model)
        t_weights = time.perf_counter()
        op = self.op = _LiveSolver(model, network or LearnedOptimizer(*load_weights()), settings)
        op.fixed_query = fitted
        self.state = op.create_state(mapping.x)
        # Plasticity is disabled. The resident cloth must see the current rest
        # metric, including every AC9 elastic adjustment, not the initial copy.
        self.state.dm_inv_runtime = model.dm_inverse
        if not op.can_gpu_step_frame(self.has_body):
            raise RuntimeError('NeDO GPU 求解器不可用，请检查显卡驱动及插件版本。')
        if self.has_body and not backend.gpu_set_colliders(collider or op._mesh_uid, True, None, y_up(body), tris):
            raise RuntimeError('无法将人体模型上传到显卡，请检查网格或显存。')
        self.pin_targets = mapping.x[op.pin_indices].copy()
        self._prepare_tack(cfg)
        self.rest_force = None
        if self.support or support is not None:
            self.rest_force = np.zeros((count, 4), dtype='f')
            self.rest_force[:, :3] = mapping.x
            if support is None:
                self.rest_force[:, 3] = op.vertex_mass * (1200. * self.support)
            else:
                self.rest_force[:, 3] = op.vertex_mass * 1200. * mapped(support)
        self.force = self.rest_force
        self._selection = None
        self._pull_goals = None
        # Keep a frame's spring target inside the contact search and below
        # half a short edge, including on fine meshes and at high frame rates.
        self._pull_limit = min(.8 * settings.query_radius, .5 * op._p5_rest_edge,
                               .12 * settings.dt * self.substeps)
        # An unforced, horizontal single sheet starts at exact rest. Learned
        # updates have a small bias at zero strain, so don't integrate noise.
        self._flat_rest = (not paper_rest and not self.elastic.counts and not self.has_body and not len(pairs) and len(names) == 1 and
                           np.ptp(self.start[:, 2]) < 1.e-7)
        t_done = time.perf_counter()
        self._motion_start = 0
        self._limit = 3. + float(np.max(np.abs(self.start)))
        self.diagnostics = dict(backend_s=t_mesh-t_backend, geometry_s=t_weights-t_mesh, weights_body_s=t_done-t_weights,
                                stabilize=settings.stabilize, gpu_only=True, tier=tier, fps=fps, substeps=self.substeps,
                                iterations=self.iterations, gpu=str(backend.gpu_name), support=self.support,
                                particles=count, verts=n, faces=len(faces), body_faces=len(tris),
                                self_collision=True, dat_batches=batches, elastic=self.elastic.counts,
                                nedo_tension=dict(self.elastic.tension),
                                nedo_piece_support=dict(local_support),
                                grip=self.elastic.grip, kinetic=self.elastic.kinetic,
                                tack_requested=bool(cfg.get('nedo_tack')), tack_count=0,
                                tack_candidates=len(self._tack_wait), merged_stitches=mapping.joined,
                                spring_stitches=len(s), model='nedo_2026_12_05.npz',
                                rest='paper pattern' if paper_rest else 'current 3D garment', gravity=settings.gravity)

    def _held(self, names):
        return np.array([name in names for name in self.names], bool)[self.part]

    def params(self, live):
        self.elastic.params(live.get('elastic'))
        if 'nedo_stabilize' in live:
            self.op.config.stabilize = bool(live['nedo_stabilize'])
            self.diagnostics['stabilize'] = self.op.config.stabilize
        if 'gravity' in live:
            if live['gravity'] and not self.op.config.gravity:
                self._motion_start = self.state.frame
            self.op.config.gravity = self.gravity if live['gravity'] else 0.
        held = frozenset(live.get('frozen', self.frozen))
        if held == self.frozen:
            return
        self.frozen = held
        self._sync_pins()

    def _sync_pins(self):
        new = self.tacked.copy()
        new[self.mapping.forward[self.hard | self._held(self.frozen)]] = True
        op = self.op
        op.model.pinned[:] = new
        op.pin_indices = np.flatnonzero(new).astype('i')
        op.has_pins = bool(len(op.pin_indices))
        op._pin_prev_buf = np.zeros_like(self.mapping.x) if op.has_pins else None
        op._pin_full_buf = np.zeros_like(self.mapping.x) if op.has_pins else None
        op._geom_version += 1
        self.pin_targets = self.state.positions[op.pin_indices].copy()

    def _prepare_tack(self, cfg):
        """Only explicitly enabled elastic lines on a static Live collider can attach."""
        self.tacked = np.zeros(len(self.mapping.x),bool)
        self._tack_frame = 0
        self._tack_age = None
        self._tack_wait = np.empty(0,'i')
        self._tack_pending = False
        if not (cfg.get('nedo_tack') and self.has_body and self.elastic.edge):
            return
        from .elastic import band_faces
        # Distances are evaluated on the full, original flat chart, not the welded proxy.
        rows = []
        for e in self.elastic.edge:
            if e['piece'] not in self.names:
                continue
            ii = np.flatnonzero(self.part == self.names.index(e['piece']))
            near, _ = band_faces(self.elastic.uv[ii], e['line'], min(.8, .5*float(e.get('w',10.))))
            rows.extend(self.mapping.forward[ii[near]])
        self._tack_wait = np.unique(np.asarray(rows,dtype='i'))
        if len(self._tack_wait):
            self._tack_pending = True

    def _inherit_tack(self, old, into):
        """Resume the contact windows of earlier layers at their original ages."""
        if not self._tack_pending:
            return
        age = np.zeros(len(self.tacked), dtype=np.int32)
        age[into] = 36  # Already attached or out of time. Never reopen these.
        if old._tack_pending:
            age[into[old._tack_wait]] = (old._tack_frame if old._tack_age is None
                                         else old._tack_age)
        age = age[self._tack_wait]
        keep = age < 36
        self._tack_wait = self._tack_wait[keep]
        self._tack_age = age[keep]
        self._tack_pending = bool(len(self._tack_wait))

    def _try_tack(self):
        """Tack a touching rim at its relaxed fit. No snaps across air gaps or back faces."""
        self._tack_frame += 1
        age = self._tack_age
        if age is None:
            if self._tack_frame not in (12,18,24,30,36):
                return
            ii = self._tack_wait
        else:
            age += 1
            due = (age >= 12) & (age % 6 == 0)
            if not due.any():
                return
            ii = self._tack_wait[due]
        src = np.ascontiguousarray(self.state.positions[ii], 'f')
        contact = np.empty(len(ii), dtype=bool)
        if self._mask(len(ii), src.ctypes.data, self.op.config.body_contact_radius, contact.ctypes.data):
            raise RuntimeError('显卡无法计算弹力边和身体的接触位置。')
        contact &= ~self.op.model.pinned[ii]
        if contact.any():
            self.tacked[ii[contact]] = True
            self._sync_pins()
            self.diagnostics['tack_count'] = int(self.tacked.sum())
        if age is None:
            self._tack_wait = ii[~contact] if self._tack_frame < 36 else np.empty(0,'i')
        else:
            keep = age < 36
            keep[due] &= ~contact
            self._tack_wait = self._tack_wait[keep]
            self._tack_age = age[keep]
        self._tack_pending = bool(len(self._tack_wait))

    def _pull_mode(self, enabled):
        # Expand the conditional projection budget only for an active drag.
        if self._pulling != enabled:
            self.op.manual_pull = enabled
            self._set_batches(self._normal_batches if not enabled or self.op.fixed_query else 0)
            self._pulling = enabled

    def grab(self, data):
        """Keep the hit point and initial offsets stable across skipped mouse events."""
        self.force = self.rest_force
        self._pull_goals = None
        if not data or data.get('stroke'):
            self._pull_mode(False)
            self._selection = None
        if not data:
            return
        xyz = self.state.positions
        if data.get('stroke'):
            center, direction = y_up(_points([data['center'], data['view']], '笔刷'))
            radius = float(np.clip(data['radius'], .001, .5))
            r2 = np.sum((xyz-center)**2, axis=1)
            idx = np.flatnonzero(r2 < radius*radius)
            if not len(idx):
                return
            w = (1.-r2[idx]/(radius*radius)) ** 2
            target = xyz[idx] + direction * (w[:, None] * min(.01, .15*radius) *
                                             float(np.clip(data['strength'], -1., 1.)))
            force = self.rest_force.copy() if self.rest_force is not None else np.zeros((len(xyz),4), 'f')
            force[idx, :3] = target
            force[idx, 3] = np.maximum(self.op.vertex_mass[idx] * 30000., .15)
            self.force = force
            return
        raw = _indices(np.asarray(data['verts']).reshape(-1, 1), len(self.start), 1, '拖拽目标')
        idx = np.unique(self.mapping.forward[raw]).astype(np.int32, copy=False)
        idx = idx[~self.op.model.pinned[idx]]
        if not len(idx):
            self._pull_mode(False)
            return
        point = y_up(_points([data['target']], '拖拽目标'))[0]
        gesture = data.get('id')
        if self._selection is None or self._selection[0] != gesture:
            origin = (y_up(_points([data['origin']], '抓取起点'))[0]
                      if 'origin' in data else xyz[idx].mean(axis=0))
            # Resizing while dragging must not re-center a stretched selection.
            self._selection = (gesture, xyz - origin, np.empty((len(xyz), 4), 'f'))
        _, offsets, force = self._selection
        if self.rest_force is None:
            force.fill(0.)
        else:
            np.copyto(force, self.rest_force)
        radius = float(np.clip(data.get('radius', .04), .005, .15))
        strength = float(np.clip(data.get('strength', 1.), .1, 5.))
        if not math.isfinite(strength + radius):
            raise ValueError('拖拽半径或力度无效')
        off = offsets[idx]
        d2 = np.einsum('ij,ij->i', off, off)
        weights = np.maximum(.05, (1. - np.minimum(d2 / (radius * radius), 1.)) ** 2).astype('f')
        weights[d2.argmin()] = 1.
        # NeDO native soft goal blending. This fine garment mesh needs a
        # stronger spring than a sparse cage. Hard pins keep precedence.
        self.op._native.frame.goals(len(idx), idx, self.op.vertex_mass, weights, point, off,
                                    1./self.op.config.dt**2, 48.*strength, force)
        # Advanced indexing copies just the brush goals, including support.
        self._pull_goals = idx, force[idx, :3]
        self.force = force
        self._pull_mode(True)

    def step(self, *, readback_full=False):
        if self._tack_pending:
            self._try_tack()
        self.elastic.update(self.op)
        if (self._flat_rest and not self.elastic.counts and self.force is self.rest_force and
                (not self.op.config.gravity or len(self.pin_targets) == len(self.mapping.x))):
            return self.start
        self._flat_rest = False
        if self.force is not self.rest_force:
            self._motion_start = self.state.frame
        if self._pull_goals is not None:
            # The GPU predictor bounds its initial guess, but the spring also
            # acts during every solve iteration. A distant cursor can otherwise
            # jam folded edges at the self-contact limit even after release.
            # Advance from the actual cloth position while the mouse is still.
            ids, targets = self._pull_goals
            current = self.state.positions[ids]
            delta = targets - current
            dist = np.linalg.norm(delta, axis=1, keepdims=True)
            self.force[ids, :3] = current + delta * (self._pull_limit / np.maximum(dist, self._pull_limit))
        self.op.config.free_motion = (self.state.frame-self._motion_start) * self.op.config.dt < .70
        self.op.config.moving_base = (not self.has_body and not self.op.has_pins and
                                      self.force is None and not self.op.fixed_query and
                                      len(self.names) == 1 and self.op.config.enable_dat and
                                      self.op.config.enable_self_collision)
        self.op.step_frame(self.state, self.substeps, pin_targets=self.pin_targets,
                           grab_tgt_k=self.force, use_gpu_colliders=self.has_body, readback_full=readback_full)
        result = np.empty_like(self.start)
        if self._copy(len(result), len(self.mapping.x), self.mapping.forward.ctypes.data,
                      self.state.positions.ctypes.data, result.ctypes.data, self._limit):
            raise RuntimeError('模拟超出安全范围，请恢复准备状态并检查裁片和碰撞体。')
        return result

    def close(self):
        self._pull_mode(False)
        self.op._mesh_finalizer()

    def __exit__(self, *args):
        self.close()

    def __enter__(self):
        return self

# SPDX-License-Identifier: GPL-3.0-or-later
"""Ordered garment activation, in solver steps. Only active geometry reaches OpenCL."""
from time import perf_counter
import numpy as np

from .engine import Preview, _indices, _points


def layer_schedule(cfg):
    """Unassigned panels belong to 0. Empty numbers add no delay."""
    if not cfg.get('nedo_sequential'):
        return ()
    ranks = cfg.get('layers') or {}
    used = sorted({int(ranks.get(name, 0)) for name in cfg['nedo_names']})
    if len(used) <= 1:
        return ()
    if used[0] < 0 or used[-1] > 255 or not 1 <= int(cfg['nedo_layer_delay']) <= 36000:
        raise ValueError('顺序层应为 0–255，层间等待应为 1–36000 步。')
    return tuple(used)


class LayeredPreview:
    """Keep the display, grabs and cache in original vertex order throughout."""
    def __init__(self, scene, avatar, cfg, hook=None):
        self.schedule = layer_schedule(cfg)
        if not self.schedule:
            raise ValueError('请至少设置两个不同的顺序层。')
        self.delay = int(cfg['nedo_layer_delay'])
        self.fps = float(cfg.get("fps", 60.))
        self.wait_for_fit = bool(cfg.get('nedo_wait_fit', False))
        self.min_time = float(cfg.get('nedo_live_seconds', 0.))
        self.window = max(1, round(.10 * self.fps))
        self.advance = False
        self.hook = hook
        self.cfg = cfg
        self.names = cfg['nedo_names']
        self.level = np.array([cfg['layers'].get(n, 0) for n in self.names], dtype='i')
        self.initial = _points(scene['Xinit'], '服装')
        self.start = self.initial / np.float32(1000.)
        size = len(self.start)
        self.offs = np.asarray(scene['offs'])
        if (self.offs.shape != (len(self.names),) or self.offs.dtype.kind not in 'iu'
                or self.offs[0] != 0 or not np.all(self.offs[1:] > self.offs[:-1])
                or self.offs[-1] >= size or len(set(self.names)) != len(self.names)):
            raise ValueError('顺序层与裁片拓扑不一致。')
        self.offs = self.offs.astype('i')
        self.flat = np.asarray(scene['flat']) if 'flat' in scene else None
        self.faces = _indices(scene['F'], size, 3, '网格面')
        self.seams = _indices(scene['E_st'], size, 2, '缝合点')
        self.avatar = {key: avatar[key] for key in ('body_co', 'body_tri')}
        self.fitted = bool(cfg.get('elastic')) or bool(len(self.avatar['body_tri']) and
                                                      (len(self.seams) or size >= 12000))
        self.lengths = np.diff(np.r_[self.offs, size])
        self.vlevel = np.repeat(self.level, self.lengths)
        # Never weld a new panel to an old one using its original position.
        # Cross-layer seams enter as springs only when both ends are present.
        cross = self.vlevel[self.seams[:, 0]] != self.vlevel[self.seams[:, 1]]
        self.no_weld = np.full(size, bool(cfg.get("nedo_strict_flat")), bool)
        self.no_weld[self.seams[cross].ravel()] = True
        self.index = -1
        self.steps = 0
        self.live = None
        self.locked = frozenset()
        self.grabbing = None
        self.current = None
        self.transitions = []
        self.diagnostics = {}
        self.prepare_step()

    def _subset(self, level):
        mask = self.level <= level
        vertices = np.flatnonzero(self.vlevel <= level)
        lookup = np.full(len(self.start), -1, dtype='i')
        lookup[vertices] = np.arange(len(vertices), dtype='i')
        faces = np.flatnonzero((lookup[self.faces] >= 0).all(axis=1))
        seams = lookup[self.seams]
        seams = seams[(seams >= 0).all(axis=1)]
        if not len(faces):
            raise ValueError(f'顺序层 {level} 没有可模拟的三角面。')
        scene = dict(Xinit=self.initial[vertices], F=lookup[self.faces[faces]], E_st=seams,
                     offs=np.cumsum(self.lengths[mask], dtype='i') - self.lengths[mask])
        if self.flat is not None:
            scene['flat'] = self.flat[vertices]
        names = [self.names[i] for i in np.flatnonzero(mask)]
        pins = []
        for pin in self.cfg.get('pins', ()):
            ids = _indices(np.asarray(pin['verts']).reshape(-1, 1), len(lookup), 1, '固定点').ravel()
            mapped = lookup[ids]
            active = mapped >= 0
            if active.any():
                w = np.broadcast_to(np.asarray(pin.get('w', 1.)), ids.shape)
                pins.append(dict(pin, verts=mapped[active], w=w[active]))
        cfg = dict(self.cfg, nedo_names=names, pins=pins,
                   elastic=[e for e in self.cfg.get('elastic', ()) if e['piece'] in names])
        return scene, cfg, vertices, faces, lookup

    def _inherit(self, old, new, lookup, faces):
        # Newly activated panels start from their original arrangement. Old
        # panels retain positions, velocities and neural per-particle history.
        src = old.state
        dst = new.state
        into = new.mapping.forward[lookup[self.vertices[old.mapping.first]]]
        if not np.array_equal(into[old.mapping.forward], new.mapping.forward[lookup[self.vertices]]):
            raise ValueError('顺序层切换时缝线拓扑改变，请检查跨层缝线。')
        dst.positions[into] = src.positions
        if self.cfg.get('nedo_strict_flat') or self.cfg.get('nedo_freeze_done'):
            # Already accepted panels are stationary collision geometry. Each
            # new independent paper group starts with its own optimizer scale.
            dst.prev_frame_pos[into] = src.positions
        else:
            for key in ('velocity', 'previous_velocity', 'prev_frame_pos'):
                getattr(dst, key)[into] = getattr(src, key)
            for key in ('last_gradient', 'last_update'):
                getattr(dst.history, key)[into] = getattr(src.history, key)
            dst.log_scale6[:] = src.log_scale6
            dst.frame = src.frame
            dst.prev_frame_substeps = src.prev_frame_substeps
        new._flat_rest = False
        new._motion_start = dst.frame
        new.tacked[into] = old.tacked
        new._sync_pins()
        new.diagnostics['tack_count'] = int(new.tacked.sum())
        new._inherit_tack(old, into)
        new.elastic.inherit(old.elastic, np.searchsorted(faces, self.faces_active))
        if old._selection is not None and self.grabbing:
            gid, relative, _ = old._selection
            offsets = np.zeros_like(dst.positions)
            offsets[into] = relative
            new._selection = (gid, offsets, np.empty((len(offsets), 4), dtype='f'))

    def prepare_step(self):
        """Enter the next layer before its first step. Idempotent within a step."""
        index = self.index + 1 if self.advance or self.index < 0 else self.index
        if index == self.index:
            return
        t0 = perf_counter()
        level = self.schedule[index]
        scene, cfg, vertices, faces, lookup = self._subset(level)
        old = self.current
        network = old.op.network if old else None
        collider = getattr(self, 'collider', None)
        if old:
            old.close()
            self.current = None
        new = Preview(scene, self.avatar, cfg, separate=self.no_weld[vertices],
                      fitted=self.fitted, network=network, collider=collider)
        self.collider = new.op._mesh_uid if collider is None else collider
        try:
            if self.live is not None:
                new.params(self.live)
            if old:
                self._inherit(old, new, lookup, faces)
            if old and self.cfg.get('nedo_freeze_done'):
                self.locked = frozenset(old.names)
                new.params({'frozen': self.locked | new.frozen})
                held = new.op.model.pinned
                new.state.velocity[held] = 0.
                new.state.previous_velocity[held] = 0.
            self.index = index
            self.advance = False
            self.entered = self.steps
            self.entered_at = perf_counter()
            self.reference = None
            self.calm = 0
            self.moving = np.flatnonzero(self.vlevel == level)
            self.sewn = self.seams[np.max(self.vlevel[self.seams], axis=1) == level]
            self.vertices, self.faces_active, self.lookup = vertices, faces, lookup
            self.current = new
            if self.hook:
                self.hook(new, index, vertices)
            if self.grabbing:
                self.grab(self.grabbing)
            self.transitions.append(dict(level=int(level), first_step=self.steps+1,
                pieces=len(new.names), vertices=len(vertices), faces=len(faces),
                seams=len(scene['E_st']), setup_s=round(perf_counter()-t0, 4)))
            self.diagnostics.update(new.diagnostics)
            self.diagnostics.update(verts=len(self.start), faces=len(self.faces),
                                    layer_delay=self.delay, layers=self.transitions)
        except Exception:
            new.close()
            self.current = None
            raise

    def params(self, live):
        self.live = {**(self.live or {}), **live}
        if self.locked and 'frozen' in live:
            live = dict(live, frozen=self.locked.union(live['frozen']))
        self.current.params(live)

    def grab(self, data):
        if data and not data.get('stroke'):
            ids = _indices(np.asarray(data['verts']).reshape(-1, 1), len(self.start), 1, '拖拽目标').ravel()
            ids = ids[self.lookup[ids] >= 0]
            data = dict(data, verts=ids) if len(ids) else None
        self.grabbing = data
        self.current.grab(dict(data, verts=self.lookup[ids]) if data and not data.get('stroke') else data)

    def _settled(self, x, age):
        # Compare two 100 ms samples, not a noisy single substep. Check this
        # group's own stitches even when there are many closed inner seams.
        v = x[self.moving]
        prev = self.reference
        self.reference = v
        if prev is None:
            return False
        delta = np.linalg.norm(v - prev, axis=1)
        speed = float(np.quantile(delta, .95)) * self.fps / self.window
        p95 = peak = 0.
        if len(self.sewn):
            gap = np.linalg.norm(x[self.sewn[:,0]]-x[self.sewn[:,1]], axis=1) * 1000.
            p95, peak = float(np.quantile(gap, .95)), float(np.max(gap))
        stable = speed <= .10 and p95 <= 6. and peak <= 12. and not self.grabbing
        self.calm = self.calm + 1 if stable else 0
        self.transitions[-1].update(last_check=age, speed95_m_s=round(speed,5),
                                    seam95_mm=round(p95,4), seam_max_mm=round(peak,4),
                                    settled=self.calm >= 3)
        return self.calm >= 3

    def step(self):
        self.prepare_step()
        age = self.steps - self.entered + 1
        pending = self.index+1 < len(self.schedule)
        sample = (not self.wait_for_fit or
                  (age >= self.delay-3*self.window and (age-self.delay) % self.window == 0))
        candidate = (pending and sample and age >= self.delay
                     and perf_counter() - self.entered_at >= self.min_time)
        live = self.current.step(readback_full=candidate)
        self.steps += 1
        self.diagnostics['tack_count'] = self.current.diagnostics.get('tack_count', 0)
        if not pending:
            frame = live
        elif live is self.current.start and self.index == 0:
            frame = self.start
        else:
            frame = self.start.copy()
            frame[self.vertices] = live
        if sample:
            settled = not self.wait_for_fit or self._settled(frame, age)
            self.advance = candidate and settled
            if pending and self.wait_for_fit and not self.min_time and not self.grabbing and not settled and age > self.delay+round(5*self.fps):
                r = self.transitions[-1]
                raise ValueError(f"第 {r['level']} 层未稳定，未放出下一层。"
                                 f"缝隙最大 {r.get('seam_max_mm',0):.1f} 毫米，"
                                 f"速度 {r.get('speed95_m_s',0):.3f} 米/秒，请检查缝线、摆放及碰撞。")
        return frame

    def close(self):
        if self.current is not None:
            self.current.close()
            self.current = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

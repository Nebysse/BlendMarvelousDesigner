# SPDX-License-Identifier: GPL-3.0-or-later
"""Keep the original AC9 chart and rebuild only on a seam membership change."""

import ctypes

import numpy as np


class LiveSeams:
    def __init__(self, scene, avatar, cfg):
        self.ids = None
        if "E_seam" not in scene and "E_seam_off" not in scene:
            return
        on = np.asarray(scene["E_st"]).reshape(-1, 2)
        off = np.asarray(scene.get("E_st_off", []), dtype=np.int32).reshape(-1, 2)
        names = np.asarray(scene.get("E_seam", [""] * len(on)), dtype=str)
        disabled = np.asarray(scene.get("E_seam_off", []), dtype=str)
        if names.shape != (len(on),) or disabled.shape != (len(off),):
            raise ValueError("缝线标识数量与缝点不一致，请重新生成裁片。")
        if not (len(on) or len(off)):
            return
        self.ids = np.concatenate((names, disabled))
        self.pairs = np.vstack((on, off)).astype(np.int32)
        if self.pairs.size and (self.pairs.min() < 0 or self.pairs.max() >= len(scene["Xinit"])):
            raise ValueError("待切换缝线的顶点索引无效。")
        self.off = frozenset(disabled)
        self.known = frozenset(self.ids) - {""}
        # np.load closes before the Live loop. Retain only reconstruction inputs.
        self.scene = {k: scene[k] for k in ("Xinit", "F", "offs", "flat") if k in scene}
        self.body = {k: avatar[k] for k in ("body_co", "body_tri")}
        self.cfg = cfg
        self.live = {}

    def update(self, solver, values):
        if self.ids is None:
            return False
        self.live.update(values)
        if "seams_off" not in values:
            return False
        off = self.known.intersection(map(str, values["seams_off"]))
        if off == self.off:
            return False
        ids = ~np.isin(self.ids, list(off))
        scene = dict(self.scene, E_st=self.pairs[ids])
        cfg = dict(self.cfg, frozen_pieces=list(self.live.get("frozen", solver.frozen)))
        if cfg.get("gather_rest_edges"):
            sewn = set(scene["E_st"].ravel())
            cfg["gather_rest_edges"] = [
                (a, b, mm) for a, b, mm in cfg["gather_rest_edges"] if a in sewn and b in sewn
            ]
        if "nedo_stabilize" in self.live:
            cfg["nedo_stabilize"] = self.live["nedo_stabilize"]
        # Preserve the original rest metric. Relinking a distant or previously
        # detached pair must not teleport it back to its original welded point.
        if hasattr(solver, "op"):
            new = self._gpu(solver, scene, cfg)
        else:
            new = type(solver)(scene, self.body, cfg)
            new.x[:] = solver.x
            new.v[:] = solver.v
            new.steps = solver.steps
            new.targets[:] = new.x
        new.params(self.live)
        new._live_seams = self
        self.off = off
        stats = solver.diagnostics
        stats.update(new.diagnostics)
        stats["seams_off"] = sorted(off)
        stats["topology_changes"] = stats.get("topology_changes", 0) + 1
        new.diagnostics = stats
        # Keep object identity for SelectedPreview, recording and the context
        # manager. The replacement has its own mesh id and GPU state version.
        solver.close()
        solver.__dict__.update(vars(new))
        return True

    def _gpu(self, old, scene, cfg):
        state = old.state
        indices = old.mapping.forward
        separate = np.zeros(len(indices), bool)
        pairs = scene["E_st"]
        split = indices[pairs[:, 0]] != indices[pairs[:, 1]]
        separate[pairs[split].ravel()] = True
        if state.frame:
            read = old.op._native.lib.zhilan_read_motion
            read.argtypes = (ctypes.c_uint64, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
            read.restype = ctypes.c_int
            if read(
                old.op._mesh_uid,
                len(state.positions),
                state.velocity.ctypes.data,
                state.previous_velocity.ctypes.data,
            ):
                raise RuntimeError("切换缝线时无法读取布料速度。")
        old.grab(None)
        new = type(old)(scene, self.body, cfg, separate=separate, network=old.op.network)
        src = indices[new.mapping.first]
        new.state.positions[:] = state.positions[src]
        new.state.velocity[:] = state.velocity[src]
        new.state.previous_velocity[:] = state.previous_velocity[src]
        new.state.prev_frame_pos[:] = new.state.positions
        new.state.frame = round(state.frame * old.op.config.dt / new.op.config.dt)
        new.tacked[:] = old.tacked[src]
        new._sync_pins()
        new.state.velocity[new.op.pin_indices] = 0.0
        new.state.previous_velocity[new.op.pin_indices] = 0.0
        new._flat_rest = False
        new._motion_start = new.state.frame
        return new

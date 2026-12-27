"""NeDO Iterative Implicit Euler Solver (OpenCL GPU only, zero CPU fallback)."""
from __future__ import annotations

from dataclasses import dataclass
import math
import sys
import time
import weakref

import numpy as np

from .collision import ContactSnapshot
from .energies import lame_parameters, stretching_coefficients
from .geometry import ClothModel, HybridModel, TetModel
from .native_bridge import NativeBackend, require_native_backend
from .network import History, LearnedOptimizer, MeshGraph


@dataclass
class SimConfig:
    # Material (Cloth)
    density: float = 0.2
    tri_ke: float = 10.0
    tri_ka: float = 20.0
    edge_ke: float = 1e-3
    friction: float = 0.6
    cloth_friction: float = 0.6

    # Material (Volumetric Soft Body)
    tet_density: float = 1000.0
    young_modulus: float = 100000.0
    poisson_ratio: float = 0.4
    lame_shift: bool = True

    # Physics
    dt: float = 1.0 / 120.0
    gravity: float = 9.81
    gravity_dir: tuple[float, float, float] = (0.0, -1.0, 0.0)  # Y-up internal
    damping_rate: float = 0.5
    wind_velocity: tuple[float, float, float] = (0.0, 0.0, 0.0)
    wind_strength: float = 0.0

    # Collisions
    body_contact_radius: float = 0.004
    body_contact_stiffness: float = 2000.0
    enable_self_collision: bool = True
    cloth_contact_radius: float = 0.002
    cloth_contact_stiffness: float = 1000.0
    friction_eps: float = 0.01

    # Constraints
    stitch_stiffness: float = 10.0

    # Plasticity & Tearing
    enable_plasticity: bool = False
    plastic_yield: float = 0.15
    plastic_rate: float = 0.1
    enable_tearing: bool = False
    tear_threshold: float = 2.2

    # Solver
    iterations: int = 8
    enable_dat: bool = True
    query_radius: float = 0.012
    dat_gamma: float = 0.85
    reuse_contacts: bool = True
    stabilize: bool = False
    free_motion: bool = False
    moving_base: bool = False
    initialization: str = "adaptive"  # adaptive | inertial | gravity
    edge_eps: float = 1e-5


@dataclass
class SimControl:
    pin_targets: np.ndarray | None = None        # (P, 3) float32
    body_points: np.ndarray | None = None        # (N, K, 3) or (N, 3) float32
    body_disp: np.ndarray | None = None          # (N, K, 3) or (N, 3) float32
    body_normals: np.ndarray | None = None       # (N, K, 3) or (N, 3) float32
    grab_tgt_k: np.ndarray | None = None         # (N, 4) float32 [tx, ty, tz, k_spring]
    surface: object | None = None


@dataclass
class SimState:
    positions: np.ndarray
    velocity: np.ndarray
    previous_velocity: np.ndarray | None = None
    history: History | None = None
    collision_snapshot: ContactSnapshot | None = None
    frame: int = 0
    active_faces: np.ndarray | None = None
    dm_inv_runtime: np.ndarray | None = None
    last_step_ms: float = 0.0
    max_edge_ratio: float = 1.0
    gpu_state_version: int = 0
    log_scale6: np.ndarray | None = None
    prev_frame_pos: np.ndarray | None = None
    prev_frame_substeps: int = 0


# Start from a unique monotonic 64-bit nonce so hot-reloading the addon in Blender
# never collides with stale VRAM mesh/state IDs cached inside the loaded C DLL.
_NEXT_SOLVER_MESH_ID: int = (time.time_ns() & 0x7FFF_FFFF_FFFF_0000) + 1
_NEXT_GPU_STATE_VERSION: int = (time.time_ns() & 0x7FFF_FFFF_FFFF_0000) + 1


def _release_gpu_mesh(native_ref: weakref.ReferenceType[NativeBackend], mesh_id: int) -> None:
    if sys is None or sys.is_finalizing():
        return
    native = native_ref()
    if native is None or getattr(native, "_closed", False) or getattr(native, "lib", None) is None:
        return
    native.gpu_release_mesh(mesh_id)


class NedoSolver:
    """High-performance OpenCL GPU Neural Deformable Optimizer solver."""

    def __init__(
        self,
        model: ClothModel | TetModel | HybridModel,
        network: LearnedOptimizer,
        config: SimConfig | None = None,
    ):
        self.model = model
        self.network = network
        self.config = config or SimConfig()
        self.is_hybrid = isinstance(model, HybridModel)
        self.is_volumetric = isinstance(model, TetModel)
        self.num_cloth_verts = (
            int(model.num_cloth_verts)
            if self.is_hybrid
            else (0 if self.is_volumetric else len(model.rest))
        )
        self.num_cloth_faces = (
            int(model.num_cloth_faces)
            if self.is_hybrid
            else (0 if self.is_volumetric else len(model.faces))
        )

        self._native: NativeBackend = require_native_backend()
        if not self._native.has_gpu:
            raise RuntimeError("NeDO 需要支持 OpenCL 的显卡，请检查驱动。")
        if not self._native.supports_network(self.network):
            raise RuntimeError(
                f"当前 GPU 求解器仅支持深度为 1 的模型，当前深度为 {self.network.depth}。"
            )

        self.pin_indices = np.nonzero(model.pinned)[0].astype(np.int32)
        self.has_pins = len(self.pin_indices) > 0
        # A one-node patch has essentially no neighborhood for the learned
        # gradient normalization. Use the native FEM gradient directly there.
        self._tiny_patch = (self.is_volumetric and not self.config.enable_self_collision
                            and self.has_pins and len(model.rest) - len(self.pin_indices) <= 8
                            and (model.influence is not None or getattr(model, "is_local_patch", False)))
        self._diagonal_sig = None

        g_edges = model.graph_edges if (self.is_volumetric or self.is_hybrid) else model.edges
        self.graph = MeshGraph.build(g_edges, len(model.rest))

        global _NEXT_SOLVER_MESH_ID
        self._mesh_uid: int = _NEXT_SOLVER_MESH_ID
        _NEXT_SOLVER_MESH_ID += 1
        self._mesh_finalizer = weakref.finalize(
            self, _release_gpu_mesh, weakref.ref(self._native), self._mesh_uid
        )
        self._mesh_finalizer.atexit = False
        self._material_sig: tuple | None = None
        self._geom_version: int = 1
        self._update_derived_material()

        n = len(model.rest)
        self._pin_prev_buf = np.zeros((n, 3), dtype=np.float32) if self.has_pins else None
        self._pin_full_buf = np.zeros((n, 3), dtype=np.float32) if self.has_pins else None
        self._inv_rest_e2 = (
            (1.0 / np.maximum(model.rest_edge_length * model.rest_edge_length, 1e-16)).astype(np.float32)
            if len(model.edges) > 0
            else np.empty(0, dtype=np.float32)
        )
        self._p5_rest_edge: float = (
            float(np.percentile(model.rest_edge_length, 5))
            if len(model.rest_edge_length) > 0
            else 0.05
        )

    @property
    def backend_name(self) -> str:
        return self._native.gpu_name

    def _update_derived_material(self) -> None:
        cfg = self.config
        model = self.model
        api = self._native.frame
        if self.is_hybrid:
            sig = ("hybrid", id(model.vertex_mass))
        elif self.is_volumetric:
            sig = ("tet", float(cfg.tet_density))
        else:
            sig = ("cloth", float(cfg.density), float(cfg.edge_ke),
                   model.vertex_density is not None, model.hinge_edge_ke is not None)
        if sig == self._material_sig:
            return
        if self.is_hybrid:
            self.vertex_mass = np.ascontiguousarray(model.vertex_mass, np.float32)
        elif self.is_volumetric:
            self.vertex_mass = api.multiply(model.vertex_volume, cfg.tet_density)
        else:
            self.vertex_mass = api.multiply(model.vertex_area, cfg.density, model.vertex_density)
        if self.is_volumetric:
            self.bending_weight = np.empty(0, np.float32)
        else:
            values = model.hinge_edge_ke
            if values is not None and len(values) != len(model.hinge_length):
                values = None
            self.bending_weight = api.multiply(model.hinge_length, cfg.edge_ke, values)
        self._material_sig = sig
        self._geom_version += 1

    def refresh_hybrid_materials(self) -> None:
        if self.is_hybrid:
            self._material_sig = None
            self._update_derived_material()

    def create_state(self, initial_positions: np.ndarray | None = None) -> SimState:
        global _NEXT_GPU_STATE_VERSION
        sv = _NEXT_GPU_STATE_VERSION
        _NEXT_GPU_STATE_VERSION += 1
        pos = (
            self.model.rest.copy()
            if initial_positions is None
            else np.ascontiguousarray(initial_positions, dtype=np.float32).copy()
        )
        vel = np.zeros_like(pos)
        active_faces = (
            np.ones(self.num_cloth_faces, dtype=bool)
            if (self.num_cloth_faces > 0 and not self.is_volumetric)
            else None
        )
        dm_rt = (
            self.model.tet_dm_inverse.copy()
            if self.is_volumetric
            else (None if self.is_hybrid else self.model.dm_inverse.copy())
        )
        hist = self.network.initial_history(len(pos))
        ls3 = hist.log_scale.reshape(3)
        ls6 = np.ascontiguousarray(np.concatenate([ls3, ls3]), dtype=np.float32)
        return SimState(
            positions=pos,
            velocity=vel,
            previous_velocity=vel.copy(),
            history=hist,
            collision_snapshot=None,
            frame=0,
            active_faces=active_faces,
            dm_inv_runtime=dm_rt,
            gpu_state_version=sv,
            log_scale6=ls6,
            prev_frame_pos=pos.copy(),
        )

    def _effective_sc_radii(self, state: SimState | None = None, substeps: int = 1) -> tuple[float, float]:
        """Clamp contact thickness below edge spacing and size DAT query radius to cover free-flight velocity."""
        cfg = self.config
        sc_r = cfg.cloth_contact_radius
        if self._p5_rest_edge > 0.0:
            sc_r = min(sc_r, max(0.45 * self._p5_rest_edge, 1e-4))
        q_r = max(cfg.query_radius, sc_r * 2.5)
        if cfg.enable_dat and cfg.enable_self_collision and state is not None:
            # 6 conditional DAT pred passes cover 6 * 0.5 * gamma * q_r = 3 * gamma * q_r per substep
            # (~30.6 mm/substep = 2.94 m/s at default q_r=12mm with ZERO broadphase expansion!).
            # Only expand q_r (quantized in 4mm steps, capped at 28mm) during very fast drops (>2.4 m/s).
            est_disp = cfg.gravity * (cfg.dt * cfg.dt) * max(substeps, 1)
            if state.prev_frame_pos is not None and len(state.prev_frame_pos) == len(state.positions):
                max_f_disp = self._native.frame.peak(len(state.positions), state.positions, state.prev_frame_pos)
                # The last displacement and the upcoming catch-up batch can
                # represent different numbers of fixed steps.
                measured_steps = state.prev_frame_substeps or max(substeps, 1)
                est_disp = max(est_disp, max_f_disp / measured_steps + cfg.gravity * cfg.dt * cfg.dt)
            if state.velocity is not None and len(state.velocity) == len(state.positions):
                max_v = self._native.frame.peak(len(state.velocity), state.velocity, None)
                est_disp = max(est_disp, max_v * cfg.dt)
            # Multi-body non-self-colliding soft bodies use OGC body safe radii; cap q_r at 28mm
            # so 3-4 OGC passes cover fast bounces with minimal pair bloat and zero extra tet distortion.
            pure_multibody_soft = (
                self.num_cloth_verts == 0
                and getattr(self.model, "no_self_body", None) is not None
            )
            denom = (1.25 if pure_multibody_soft else 2.4) * cfg.dat_gamma
            q_cap = 0.028 if pure_multibody_soft else 0.028
            needed_q = est_disp / max(denom, 0.5)
            if needed_q > q_r:
                needed_q = math.ceil(needed_q / 0.004) * 0.004
                q_r = max(q_r, min(needed_q, q_cap))
        return float(sc_r), float(q_r)

    def _update_diagnostics(self, state: SimState) -> None:
        if len(self.model.edges) > 0:
            state.max_edge_ratio = self._native.frame.edges(
                len(self.model.edges), self.model.edges, state.positions, self._inv_rest_e2)

    def can_gpu_step_frame(self, use_gpu_colliders: bool = False) -> bool:
        """Check whether the full frame (all substeps + BVH + SC + DAT + Wind + Stitch + Hybrid) runs 100% in GPU VRAM."""
        cfg = self.config
        if not self._native.has_gpu:
            return False
        if cfg.enable_plasticity or cfg.enable_tearing:
            return False
        if hasattr(self._native.lib, "nedo_gpu_step_frame_v4"):
            return True
        return False

    def step_frame(
        self,
        state: SimState,
        substeps: int,
        pin_targets: np.ndarray | None = None,
        prev_pin_targets: np.ndarray | None = None,
        use_gpu_colliders: bool = False,
        readback_full: bool = False,
        grab_tgt_k: np.ndarray | None = None,
    ) -> None:
        """Advance an entire multi-substep frame resident in GPU VRAM (v3.5 Mega-Fused TensorCore + Zero-Sync DAT)."""
        t0 = time.perf_counter()
        self._update_derived_material()
        cfg = self.config
        native = self._native
        substeps = max(1, int(substeps))
        iters = max(1, int(cfg.iterations))

        if state.history is None:
            state.history = self.network.initial_history(len(state.positions))
        if state.previous_velocity is None:
            state.previous_velocity = state.velocity.copy()
        if state.gpu_state_version == 0:
            global _NEXT_GPU_STATE_VERSION
            state.gpu_state_version = _NEXT_GPU_STATE_VERSION
            _NEXT_GPU_STATE_VERSION += 1

        if self.can_gpu_step_frame(use_gpu_colliders=use_gpu_colliders):
            state.positions = np.ascontiguousarray(state.positions, dtype=np.float32)
            state.velocity = np.ascontiguousarray(state.velocity, dtype=np.float32)
            state.previous_velocity = np.ascontiguousarray(state.previous_velocity, dtype=np.float32)
            if not (state.history.last_gradient.dtype == np.float32 and state.history.last_gradient.flags.c_contiguous):
                state.history = History(
                    np.ascontiguousarray(state.history.last_gradient, dtype=np.float32),
                    np.ascontiguousarray(state.history.last_update, dtype=np.float32),
                    np.ascontiguousarray(state.history.log_scale, dtype=np.float32),
                )
            pin_curr_full = None
            pin_prev_full = None
            if self.has_pins and pin_targets is not None and self._pin_full_buf is not None:
                self._pin_full_buf[self.pin_indices] = pin_targets
                pin_curr_full = self._pin_full_buf
                if prev_pin_targets is not None and self._pin_prev_buf is not None:
                    self._pin_prev_buf[self.pin_indices] = prev_pin_targets
                    pin_prev_full = self._pin_prev_buf
                else:
                    pin_prev_full = pin_curr_full

            init_mode = 1 if (cfg.initialization == "inertial" or cfg.gravity == 0.0) else (
                2 if cfg.initialization == "gravity" else 0
            )
            # Preserve the ballistic predictor for a free sheet after a new toss.
            # A fitted garment uses the quieter adaptive warm start immediately.
            if cfg.stabilize and not (cfg.free_motion and init_mode == 2):
                init_mode |= 4  # GPU stabilization flag alongside the predictor mode.
            g_vec = np.asarray(cfg.gravity_dir, dtype=np.float32) * np.float32(cfg.gravity)
            w_dir = np.asarray(cfg.wind_velocity, dtype=np.float32)
            if not native.gpu_set_grab(self._mesh_uid, grab_tgt_k):
                raise RuntimeError("无法更新 GPU 抓取目标，请停止后重新启动模拟。")
            if self._tiny_patch:
                native.gpu_set_tiny_diag(self._mesh_uid, self._patch_diagonal(state, state.positions))
            else:
                native.gpu_set_tiny_diag(0, None)
            no_self_body = getattr(self.model, "no_self_body", None)
            if cfg.enable_self_collision and no_self_body is not None:
                if not native.gpu_set_no_self_body(self._mesh_uid, self._geom_version, no_self_body):
                    raise RuntimeError("无法将自碰撞掩码上传到显卡。")
            else:
                native.gpu_set_no_self_body(0, 0, None)
            eff_sc_r, eff_q_r = self._effective_sc_radii(state=state, substeps=substeps)
            if cfg.moving_base:
                init_mode |= 8
            init_mode |= getattr(self, 'extra_predictions', 0) << 4
            if getattr(self, 'manual_pull', False):
                init_mode |= 256
            monitor = not getattr(self, 'fixed_query', False) and not cfg.moving_base
            prev_pos_snap = state.positions.copy() if (monitor and cfg.enable_dat and cfg.enable_self_collision) else None

            if (
                state.log_scale6 is None
                or state.log_scale6.shape != (6,)
                or state.log_scale6.dtype != np.float32
                or not state.log_scale6.flags.c_contiguous
            ):
                if state.log_scale6 is not None and state.log_scale6.size == 6:
                    state.log_scale6 = np.ascontiguousarray(state.log_scale6.reshape(6), dtype=np.float32)
                else:
                    ls3 = state.history.log_scale.reshape(3)
                    state.log_scale6 = np.ascontiguousarray(np.concatenate([ls3, ls3]), dtype=np.float32)

            # Old-library readback compatibility is enforced by NativeBackend.

            if self.is_hybrid:
                c_bulk, c_slope = stretching_coefficients(cfg.tri_ke, cfg.tri_ka)
                t_mu, t_lam = lame_parameters(cfg.young_modulus, cfg.poisson_ratio, cfg.lame_shift)
                ok = native.gpu_step_frame_v4(
                    self._mesh_uid, self._geom_version, state.gpu_state_version, self.network, self.graph,
                    self.num_cloth_verts, self.num_cloth_faces,
                    substeps, iters, init_mode, cfg.reuse_contacts, readback_full,
                    state.positions, state.velocity, state.previous_velocity, state.history, state.log_scale6,
                    self.vertex_mass, self.model.pinned, pin_prev_full, pin_curr_full,
                    self.model.faces, self.model.dm_inverse, self.model.face_area, self.model.cloth_face_mat,
                    self.model.edges, self.model.vt_filter, self.model.ee_filter,
                    self.model.bending_indices, self.bending_weight,
                    self.model.stitch_indices, self.model.stitch_ratios, cfg.stitch_stiffness,
                    cfg.tri_ke, c_bulk, c_slope,
                    self.model.tets, self.model.tet_dm_inverse, self.model.tet_volume, self.model.tet_lame,
                    t_mu, t_lam,
                    cfg.dt, cfg.damping_rate, cfg.gravity, g_vec, w_dir, cfg.wind_strength,
                    use_gpu_colliders, cfg.body_contact_radius, cfg.body_contact_stiffness,
                    cfg.friction, cfg.friction_eps,
                    cfg.enable_self_collision, cfg.enable_dat,
                    eff_sc_r, cfg.cloth_contact_stiffness, cfg.cloth_friction,
                    eff_q_r, cfg.dat_gamma, cfg.edge_eps,
                )
            elif self.is_volumetric:
                t_mu, t_lam = lame_parameters(cfg.young_modulus, cfg.poisson_ratio, cfg.lame_shift)
                t_dm = state.dm_inv_runtime if state.dm_inv_runtime is not None else self.model.tet_dm_inverse
                ok = native.gpu_step_frame_v4(
                    self._mesh_uid, self._geom_version, state.gpu_state_version, self.network, self.graph,
                    0, 0,
                    substeps, iters, init_mode, cfg.reuse_contacts, readback_full,
                    state.positions, state.velocity, state.previous_velocity, state.history, state.log_scale6,
                    self.vertex_mass, self.model.pinned, pin_prev_full, pin_curr_full,
                    self.model.faces, None, None, None,
                    self.model.edges, self.model.vt_filter, self.model.ee_filter,
                    None, None, None, None, 0.0, 0.0, 0.0, 0.0,
                    self.model.tets, t_dm, self.model.tet_volume, None, t_mu, t_lam,
                    cfg.dt, cfg.damping_rate, cfg.gravity, g_vec, w_dir, 0.0,
                    use_gpu_colliders, cfg.body_contact_radius, cfg.body_contact_stiffness,
                    cfg.friction, cfg.friction_eps,
                    cfg.enable_self_collision, cfg.enable_dat,
                    eff_sc_r, cfg.cloth_contact_stiffness, cfg.cloth_friction,
                    eff_q_r, cfg.dat_gamma, cfg.edge_eps,
                )
            else:
                c_dm = state.dm_inv_runtime if state.dm_inv_runtime is not None else self.model.dm_inverse
                c_bulk, c_slope = stretching_coefficients(cfg.tri_ke, cfg.tri_ka)
                ok = native.gpu_step_frame_v4(
                    self._mesh_uid, self._geom_version, state.gpu_state_version, self.network, self.graph,
                    len(state.positions), len(self.model.faces),
                    substeps, iters, init_mode, cfg.reuse_contacts, readback_full,
                    state.positions, state.velocity, state.previous_velocity, state.history, state.log_scale6,
                    self.vertex_mass, self.model.pinned, pin_prev_full, pin_curr_full,
                    self.model.faces, c_dm, self.model.face_area, self.model.cloth_face_mat,
                    self.model.edges, self.model.vt_filter, self.model.ee_filter,
                    self.model.bending_indices, self.bending_weight,
                    self.model.stitch_indices, self.model.stitch_ratios, cfg.stitch_stiffness,
                    cfg.tri_ke, c_bulk, c_slope,
                    None, None, None, None, 0.0, 0.0,
                    cfg.dt, cfg.damping_rate, cfg.gravity, g_vec, w_dir, cfg.wind_strength,
                    use_gpu_colliders, cfg.body_contact_radius, cfg.body_contact_stiffness,
                    cfg.friction, cfg.friction_eps,
                    cfg.enable_self_collision, cfg.enable_dat,
                    eff_sc_r, cfg.cloth_contact_stiffness, cfg.cloth_friction,
                    eff_q_r, cfg.dat_gamma, cfg.edge_eps,
                )
            if ok:
                if prev_pos_snap is not None:
                    state.prev_frame_pos = prev_pos_snap
                    state.prev_frame_substeps = substeps
                state.frame += substeps
                if readback_full:
                    self._update_diagnostics(state)
                state.last_step_ms = (time.perf_counter() - t0) * 1000.0
                return
            raise RuntimeError("GPU 帧求解失败，请检查显卡驱动与显存。")

        raise RuntimeError("当前设置不支持 NeDO GPU 求解，请关闭撕裂或塑性并检查显卡驱动。")

    def _patch_diagonal(self, state, candidate):
        """Damped diagonal descent on the same implicit Neo-Hookean objective."""
        cfg = self.config
        sig = (self._geom_version, cfg.dt, cfg.young_modulus, cfg.poisson_ratio, cfg.lame_shift)
        if sig != self._diagonal_sig:
            mu, lam = lame_parameters(cfg.young_modulus, cfg.poisson_ratio, cfg.lame_shift)
            n = len(candidate)
            self._diagonal = np.empty(n, np.float32)
            self._native.frame.diag(n, len(self.model.tets), self.model.tets, state.dm_inv_runtime,
                self.model.tet_volume, self.vertex_mass, cfg.dt, 1.5*(mu+lam),
                np.empty(n, np.float64), self._diagonal)
            self._diagonal_sig = sig
        return self._diagonal


"""Data containers (History, MeshGraph, LearnedOptimizer weights) for the native C99/OpenCL NeDO solver."""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import struct
from typing import Any

import numpy as np

MIN_LOG_SCALE = -20.0


@dataclass
class History:
    last_gradient: np.ndarray  # (N, 3) float32
    last_update: np.ndarray    # (N, 3) float32
    log_scale: np.ndarray      # (1, 3) float32

    @classmethod
    def zeros(cls, num_vertices: int, initial_scale: float = 1e-4) -> "History":
        return cls(
            last_gradient=np.zeros((num_vertices, 3), dtype=np.float32),
            last_update=np.zeros((num_vertices, 3), dtype=np.float32),
            log_scale=np.full((1, 3), math.log(initial_scale), dtype=np.float32),
        )


@dataclass(frozen=True)
class MeshGraph:
    """CSR adjacency graph (with self-loops) consumed by native C99/OpenCL kernels."""
    neighbors: np.ndarray   # (E_dir,) int32
    row_ptr: np.ndarray     # (N + 1,) int32
    inv_degree: np.ndarray  # (N, 1) float32
    dst_indices: np.ndarray # (E_dir,) int32
    num_vertices: int

    @classmethod
    def build(cls, edges: np.ndarray, num_vertices: int) -> "MeshGraph":
        """Build undirected CSR graph + self-loops from (E, 2) edge array."""
        edges = np.asarray(edges, dtype=np.int32).reshape(-1, 2)
        loops = np.arange(num_vertices, dtype=np.int32)
        src = np.concatenate([edges[:, 0], edges[:, 1], loops])
        dst = np.concatenate([edges[:, 1], edges[:, 0], loops])
        order = np.argsort(dst, kind="stable")
        neighbors = np.ascontiguousarray(src[order], dtype=np.int32)
        dst_sorted = np.ascontiguousarray(dst[order], dtype=np.int32)
        counts = np.bincount(dst_sorted, minlength=num_vertices).astype(np.int32)
        row_ptr = np.empty(num_vertices + 1, dtype=np.int32)
        row_ptr[0] = 0
        np.cumsum(counts, out=row_ptr[1:])
        inv_degree = (1.0 / np.maximum(counts, 1).astype(np.float32))[:, None]
        return cls(
            neighbors=neighbors,
            row_ptr=row_ptr,
            inv_degree=np.ascontiguousarray(inv_degree, dtype=np.float32),
            dst_indices=dst_sorted,
            num_vertices=num_vertices,
        )


class LearnedOptimizer:
    """113K-parameter NeDO graph neural optimizer weight container for native C99/OpenCL execution."""

    def __init__(self, weights: dict[str, np.ndarray], config: dict[str, Any]):
        self.width = int(config.get("width", 96))
        self.depth = int(config.get("depth", 1))
        self.initial_scale = float(config.get("initial_scale", 1e-4))
        self.raw_weights = weights

        # Pre-transpose linear weights for C-contiguous (N, in) @ (in, out) native GEMM
        self.enc_w0 = np.ascontiguousarray(weights["input_encoder.0.weight"].T, dtype=np.float32)
        self.enc_b0 = np.ascontiguousarray(weights["input_encoder.0.bias"], dtype=np.float32)
        self.enc_w2 = np.ascontiguousarray(weights["input_encoder.2.weight"].T, dtype=np.float32)
        self.enc_b2 = np.ascontiguousarray(weights["input_encoder.2.bias"], dtype=np.float32)

        self.blocks = []
        for i in range(self.depth):
            p = f"blocks.{i}."
            self.blocks.append({
                "norm1_w": np.ascontiguousarray(weights[p + "norm1.weight"], dtype=np.float32),
                "norm1_b": np.ascontiguousarray(weights[p + "norm1.bias"], dtype=np.float32),
                "proj_w": np.ascontiguousarray(weights[p + "projection.weight"].T, dtype=np.float32),
                "proj_b": np.ascontiguousarray(weights[p + "projection.bias"], dtype=np.float32),
                "norm2_w": np.ascontiguousarray(weights[p + "norm2.weight"], dtype=np.float32),
                "norm2_b": np.ascontiguousarray(weights[p + "norm2.bias"], dtype=np.float32),
                "mlp_w0": np.ascontiguousarray(weights[p + "mlp.0.weight"].T, dtype=np.float32),
                "mlp_b0": np.ascontiguousarray(weights[p + "mlp.0.bias"], dtype=np.float32),
                "mlp_w2": np.ascontiguousarray(weights[p + "mlp.2.weight"].T, dtype=np.float32),
                "mlp_b2": np.ascontiguousarray(weights[p + "mlp.2.bias"], dtype=np.float32),
            })

        self.out_norm_w = np.ascontiguousarray(weights["output_norm.weight"], dtype=np.float32)
        self.out_norm_b = np.ascontiguousarray(weights["output_norm.bias"], dtype=np.float32)

        self.dir_w0 = np.ascontiguousarray(weights["direction_head.0.weight"].T, dtype=np.float32)
        self.dir_b0 = np.ascontiguousarray(weights["direction_head.0.bias"], dtype=np.float32)
        self.dir_w2 = np.ascontiguousarray(weights["direction_head.2.weight"].T, dtype=np.float32)
        self.dir_b2 = np.ascontiguousarray(weights["direction_head.2.bias"], dtype=np.float32)

        self.scl_w0 = np.ascontiguousarray(weights["scale_head.0.weight"].T, dtype=np.float32)
        self.scl_b0 = np.ascontiguousarray(weights["scale_head.0.bias"], dtype=np.float32)
        self.scl_w2 = np.ascontiguousarray(weights["scale_head.2.weight"].T, dtype=np.float32)
        self.scl_b2 = np.ascontiguousarray(weights["scale_head.2.bias"], dtype=np.float32)

    def initial_history(self, num_vertices: int) -> History:
        return History.zeros(num_vertices, self.initial_scale)

    def export_nedobin(self, out_path: str | Path) -> Path:
        """Export pre-transposed float32 weights into compact raw .nedobin for pure C binaries."""
        if self.depth != 1:
            raise ValueError(f"导出 .nedobin 仅支持深度为 1 的模型，当前深度为 {self.depth}。")
        b0 = self.blocks[0]
        arrays = [
            self.enc_w0, self.enc_b0, self.enc_w2, self.enc_b2,
            b0["norm1_w"], b0["norm1_b"], b0["proj_w"], b0["proj_b"],
            b0["norm2_w"], b0["norm2_b"], b0["mlp_w0"], b0["mlp_b0"],
            b0["mlp_w2"], b0["mlp_b2"], self.out_norm_w, self.out_norm_b,
            self.dir_w0, self.dir_b0, self.dir_w2, self.dir_b2,
            self.scl_w0, self.scl_b0, self.scl_w2, self.scl_b2,
        ]
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("wb") as fh:
            fh.write(struct.pack("<4siif", b"NEDO", self.width, self.depth, float(self.initial_scale)))
            for arr in arrays:
                fh.write(np.ascontiguousarray(arr, dtype="<f4").tobytes())
        return p

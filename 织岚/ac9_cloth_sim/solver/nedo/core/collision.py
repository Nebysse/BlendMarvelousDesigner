"""Contact pair and snapshot containers for the native C99/OpenCL NeDO collision pipeline."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ContactPairs:
    vertex_ids: np.ndarray  # (M_vt,) int32
    face_ids: np.ndarray    # (M_vt,) int32
    edge_a: np.ndarray      # (M_ee,) int32
    edge_b: np.ndarray      # (M_ee,) int32


@dataclass
class ContactSnapshot:
    reference: np.ndarray   # (N, 3) float32
    contacts: ContactPairs

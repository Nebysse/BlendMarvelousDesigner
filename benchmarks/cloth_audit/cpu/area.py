# SPDX-License-Identifier: GPL-3.0-or-later
"""python -B benchmarks/cloth_audit/cpu/area.py <job directory>."""

import sys
from pathlib import Path

import numpy as np

job = Path(sys.argv[1])
for kind, filename, co, tri, scale in [
    ("cloth", "scene.idx.npz", "Xinit", "F", 1.0),
    ("avatar", "avatar.npz", "body_co", "body_tri", 1000.0),
]:
    d = np.load(job / filename)
    a, b, c = np.transpose(d[co].astype(float)[d[tri]] * scale, (1, 0, 2))
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    print(kind, "total", len(area), "<=.5", np.sum(area <= 0.5), "min area", area.min())

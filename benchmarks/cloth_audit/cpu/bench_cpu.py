# SPDX-License-Identifier: GPL-3.0-or-later
"""Run with python -B benchmarks/cloth_audit/cpu/bench_cpu.py <Zhilan_job_directory>. No writes to source assets."""

import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "zhilan/solver"))
from cpu_preview import CPUPreview
from nedo_live import _live_config

job = Path(sys.argv[1])
cfg = _live_config(job / "s1/config.json")
cfg.update(nedo_backend="CPU")
scene = np.load(job / "scene.idx.npz")
avatar = np.load(job / "avatar.npz")
start = perf_counter()
with CPUPreview(scene, avatar, cfg) as s:
    setup_s = perf_counter() - start
    print(platform.python_version(), np.__version__, s.diagnostics, "setup", setup_s, flush=True)
    times = {}
    for name in ["_self_contact", "_body_contact"]:
        original = getattr(s, name)

        def wrapped(*args, method=original, key=name):
            start = perf_counter()
            out = method(*args)
            times[key] = times.get(key, 0) + perf_counter() - start
            return out

        setattr(s, name, wrapped)
    for _ in range(2):
        times.clear()
        start = perf_counter()
        f = s.step()
        print(
            "frame",
            s.steps,
            "s",
            perf_counter() - start,
            times,
            "finite",
            np.isfinite(f).all(),
            flush=True,
        )

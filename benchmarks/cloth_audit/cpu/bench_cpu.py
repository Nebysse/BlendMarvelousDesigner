# SPDX-License-Identifier: GPL-3.0-or-later
"""Run with python -B benchmarks/cloth_audit/cpu/bench_cpu.py <Zhilan_job_directory>. No writes to source assets."""

import argparse
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "zhilan/solver"))
from cpu_preview import CPUPreview
from nedo_live import _live_config

parser = argparse.ArgumentParser()
parser.add_argument("job", type=Path)
parser.add_argument("--frames", type=int, default=2)
args = parser.parse_args()
if args.frames < 1:
    parser.error("--frames must be positive")
job = args.job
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
    start_pins = s.x[s.hard].copy()
    elapsed = []
    for _ in range(args.frames):
        times.clear()
        start = perf_counter()
        f = s.step()
        elapsed.append(perf_counter() - start)
        assert np.isfinite(f).all()
        np.testing.assert_allclose(s.x[s.hard], start_pins, rtol=0, atol=1e-7)
        print(
            "frame",
            s.steps,
            "s",
            elapsed[-1],
            times,
            "finite",
            np.isfinite(f).all(),
            flush=True,
        )
    i, j = s.edges.pairs.T
    uv = scene["flat"]
    rest = np.linalg.norm(uv[i] - uv[j], axis=1)
    ratios = 1000 * np.linalg.norm(f[i] - f[j], axis=1) / np.maximum(rest, 1e-6)
    print("step seconds p50 p95", np.percentile(elapsed, [50, 95]), "total", sum(elapsed))
    print("pins", len(start_pins), "paper ratio p50 p95 max", np.percentile(ratios, [50, 95, 100]))
    if len(s.seams):
        a, b = s.seams.T
        gap = 1000 * np.linalg.norm(f[a] - f[b], axis=1)
        print("gap mm p50 p95 max", np.percentile(gap, [50, 95, 100]))

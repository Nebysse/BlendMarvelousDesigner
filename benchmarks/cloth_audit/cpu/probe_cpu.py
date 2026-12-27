# SPDX-License-Identifier: GPL-3.0-or-later
"""python -B benchmarks/cloth_audit/cpu/probe_cpu.py, run on CPU only."""

import platform
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "zhilan/solver"))
from cpu_preview import CPUPreview, closest_pair

empty = {"body_co": np.empty((0, 3)), "body_tri": np.empty((0, 3), int)}


def make(X, F, cfg, offs=None, mode="QUICK"):
    if offs is None:
        offs = [0]
    sc = {
        "Xinit": np.asarray(X),
        "F": np.array(F),
        "offs": np.array(offs),
        "E_st": [],
        "flat": np.asarray(X)[:, :2],
    }
    return CPUPreview(
        sc,
        empty,
        dict(
            {
                "live": True,
                "nedo_mode": mode,
                "nedo_names": ["cloth"],
                "fps": 60,
                "gravity_z": 0.0,
                "nedo_paper_rest": True,
            },
            **cfg,
        ),
    )


def grab_test(base, steps, mode, mm=20):
    X = [[-10, -7, 5], [10, -7, 5], [0, 12, 5]]
    s = make(
        ([[-100, -100, 0], [100, -100, 0], [100, 100, 0], [-100, 100, 0]] if base else []) + X,
        [[0, 1, 2], [0, 2, 3], [4, 5, 6]] if base else [[0, 1, 2]],
        {"nedo_names": ["base", "cloth"], "frozen_pieces": ["base"]} if base else {},
        [0, 4] if base else [0],
        mode,
    )
    m = lambda: round(s.x[-3:, 2].mean() * 1000, 4)
    track = []
    for i in range(steps):
        s.grab(
            {
                "verts": [4, 5, 6] if base else [0, 1, 2],
                "origin": [0, 0, 0.005],
                "target": [0, 0, 0.005 - 0.001 * mm * (i + 1) / steps],
                "id": 1,
                "strength": 1.0,
            }
        )
        s.step()
        track.append(m())
    s.grab(None)
    print(
        "mode",
        mode,
        "base",
        base,
        "mm",
        mm,
        "steps",
        steps,
        "drag z mm",
        track,
        "released grab",
        s.grabbing,
        "speed z m/s",
        round(s.v[-3:, 2].mean(), 5),
        end=" ",
    )
    for frame in range(1, 61):
        s.step()
        if frame in (1, 10, 60):
            print("free" + str(frame), m(), end=" ")
    if base:
        assert np.allclose(s.x[:4], s.start[:4])
    print()


def density_test(rho, anchor=0):
    X = np.array([[0, 0, 0], [20, 0, 0], [20, 20, 0], [0, 20, 0]])
    F = np.array([[0, 1, 2], [0, 2, 3]])
    cfg = {"gravity_z": -9.81, "pins": [{"verts": [0, 1]}], "density": rho}
    if anchor:
        cfg.update(
            nedo_names=["cloth", "anchor"],
            frozen_pieces=["anchor"],
            fabric_pieces={"anchor": {"rho": anchor}},
        )
        X = np.vstack((X, X + [500, 0, 0]))
        F = np.vstack((F, F + 4))
    s = make(X, F, cfg, [0, 4] if anchor else [0])
    samples = []
    for frame in range(30):
        s.step()
        samples.append(s.x[:4].copy())
    print("rho", rho, "anchor", anchor, "w", s.mass_inv[:4], "z2mm", round(1000 * s.x[2, 2], 5))
    return np.asarray(samples)


def near():
    for mm in (0.9, 9):
        t = 0.001 * mm * np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        center = t.mean(axis=0)
        _q, b, d2 = closest_pair(center, t)
        print(
            "triangle leg mm",
            mm,
            "center nearest error mm",
            round(np.sqrt(d2) * 1000, 6),
            "bary",
            b,
        )


if __name__ == "__main__":
    print(platform.python_version(), np.__version__)
    for mode in ("QUICK", "BALANCED"):
        for base, steps in [(False, 1), (True, 1), (True, 20)]:
            grab_test(base, steps, mode)
    a = density_test(0.05)
    b = density_test(0.2)
    c = density_test(0.05, 0.4)
    print("max uniform density response mm", 1000 * np.max(np.linalg.norm(a - b, axis=-1)))
    print("max distant anchor response mm", 1000 * np.max(np.linalg.norm(c - a, axis=-1)))
    near()

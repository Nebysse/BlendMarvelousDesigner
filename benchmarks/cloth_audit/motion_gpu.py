# SPDX-License-Identifier: GPL-3.0-or-later
"""GPU release after a prolonged freeze, and frictionless near-body drift."""

import numpy as np
from audit_gpu import Preview, plane, settings, sheet


def delayed(split, first_only=False):
    mesh = sheet(split, divisions=10, size=100)
    frozen = ["A"] if not split or first_only else ["A", "B"]
    cfg = settings(mesh, "BALANCED", 60, frozen_pieces=frozen)
    with Preview(mesh, plane(-1), cfg) as s:
        for _ in range(55):
            last = s.step()
        s.params({"frozen": []})
        for _ in range(12):
            current = s.step()
        d = 1000.0 * float((last[:, 2] - current[:, 2]).mean())
        print("delayed release", split, first_only, d, flush=True)
        return d


def drift(gap, scale):
    mesh = sheet(divisions=5, size=50)
    cfg = settings(mesh, "BALANCED", 60, gravity_z=0.0)
    with Preview(mesh, plane(-gap), cfg) as p:
        p.op.config.friction = 0.0
        p.op.config.damping_rate = 0.0
        p.state.velocity[:] = scale
        p.state.previous_velocity[:] = scale
        old = p.state.positions.copy()
        p.step(readback_full=True)
        displacement = 1000.0 * (p.state.positions - old).mean(axis=0)
        speed = 1000.0 * p.state.velocity.mean(axis=0)
        print("gap mm", gap * 1000, "delta mm", displacement, "velocity mm/s", speed, flush=True)
    return np.linalg.norm(speed - 1000.0 * np.asarray(scale))


def paired(tier, gap, fps=60):
    mesh = sheet(divisions=6, size=60)
    x = mesh["Xinit"]
    n = len(x)
    mesh.update(
        offs=np.array([0, n], dtype=np.int32),
        Xinit=np.vstack([x, x + [0.0, 0.0, gap]]),
        flat=np.tile(mesh["flat"], (2, 1)),
        F=np.vstack([mesh["F"], mesh["F"] + n]),
    )
    cfg = settings(mesh, tier, fps, gravity_z=0.0, nedo_stabilize=False)
    with Preview(mesh, plane(-1), cfg) as p:
        p.op.config.friction = p.op.config.damping_rate = 0.0
        p.state.velocity[:] = [0.06, 0.0, 0.0]
        p.state.previous_velocity[:] = p.state.velocity
        start = p.state.positions.copy()
        p.step(readback_full=True)
        delta = 1000.0 * (p.state.positions - start)
        travel = delta[:, 0].reshape(2, n).mean(axis=1)
        separation = 1000.0 * (p.state.positions[n:, 1] - p.state.positions[:n, 1])
        print(
            "parallel",
            tier,
            "gap mm",
            gap,
            "travel mm",
            travel,
            "min gap",
            separation.min(),
            flush=True,
        )
        return travel, separation.min()


if __name__ == "__main__":
    delayed_mm = [delayed(False), delayed(True), delayed(True, True)]
    drift_error = [drift(0.0025, v) for v in ([0.01, 0.0, 0.0], [0.0, 0.01, 0.0])]
    assert min(delayed_mm) > 130 and max(drift_error) < 0.5
    for tier in ("QUICK", "BALANCED"):
        for gap in (0.25, 0.4, 0.75, 1.5, 2.0):
            travel, separation = paired(tier, gap)
            np.testing.assert_allclose(travel, 1.0, atol=0.01)
            assert separation >= gap - 0.01

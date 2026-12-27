# SPDX-License-Identifier: GPL-3.0-or-later
"""Bending load/unload test. Same folded paper chart, different internal friction."""

import numpy as np
from audit_gpu import Preview, plane, settings, sheet


def swing(kappa):
    mesh = sheet(divisions=6, size=60)
    u = mesh["Xinit"][:, 0]
    fixed = np.flatnonzero(u <= 0)
    mesh["Xinit"][:, 2] = np.maximum(u, 0) * np.sin(0.8)
    u[u > 0] *= np.cos(0.8)
    cfg = settings(
        mesh,
        "BALANCED",
        60,
        pins=[{"verts": fixed}],
        gravity_z=0.0,
        bend_fric2={"kappa_per_m": kappa, "ratio": 100.0, "start_mm": 2.0},
    )
    coords = []
    with Preview(mesh, plane(-1.0), cfg) as p:
        for step in range(65):
            if step in (0, 24):
                p.grab(
                    {
                        "id": step,
                        "verts": np.flatnonzero(u == u.max()),
                        "origin": [0.02, 0, 0.02],
                        "target": [0.025, 0, -0.015 if step == 0 else 0.025],
                        "radius": 0.08,
                    }
                )
            if step in (15, 39):
                p.grab(None)
            x = p.step()
            coords.append(float(x[u == u.max(), 2].mean()) * 1000)
            np.testing.assert_allclose(x[fixed], mesh["Xinit"][fixed] * 0.001, atol=1.0e-6)
        active = p.diagnostics.get("bend_hysteresis", False)
        if active:
            state = p._bend_memory(read=True)
            assert np.isfinite(state).all() and np.max(np.abs(state[:, 1])) > 0.001
            assert np.allclose(state[:, 0], p.op.model.hinge_heights.sum(axis=1) * kappa / 3.0)
        return np.array(coords), active


if __name__ == "__main__":
    a, off = swing(0.0)
    b, on = swing(60.0)
    print("tip mm at 15, 39 and 65", a[[14, 38, 64]], b[[14, 38, 64]])
    assert on and not off
    assert np.isfinite(b).all() and np.max(np.abs(a - b)) > 0.001

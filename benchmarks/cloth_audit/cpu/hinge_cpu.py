# SPDX-License-Identifier: GPL-3.0-or-later
"""Isolate a 90 degree hinge unfolding with and without disconnected frozen ballast."""

from probe_cpu import CPUPreview, empty, np


def hinge(anchor=0, rho=0.05, theta=90):
    X = np.array([[0, 0, 0], [20, 0, 0], [0, 20, 0], [0, -20, 0]], dtype=float)
    F = np.array([[0, 1, 2], [1, 0, 3]])
    cfg = {
        "live": True,
        "nedo_mode": "QUICK",
        "nedo_names": ["cloth"],
        "fps": 60,
        "gravity_z": 0.0,
        "nedo_paper_rest": True,
        "pins": [{"verts": [0, 1, 2]}],
        "density": rho,
    }
    if anchor:
        cfg.update(
            nedo_names=["cloth", "anchor"],
            frozen_pieces=["anchor"],
            fabric_pieces={"anchor": {"rho": anchor}},
        )
        X = np.vstack((X, X + [500, 0, 0]))
        F = np.vstack((F, F + 4))
    flat = X[:, :2].copy()
    X[3] = [0, -20 * np.cos(np.deg2rad(theta)), 20 * np.sin(np.deg2rad(theta))]
    sc = {"Xinit": X, "F": F, "offs": np.array([0, 4] if anchor else [0]), "E_st": [], "flat": flat}
    s = CPUPreview(sc, empty, cfg)
    samples = []
    for frame in range(30):
        s.step()
        samples.append(s.x[3].copy())
    print(
        "rho",
        rho,
        "anchor",
        anchor,
        "w",
        s.mass_inv[:4],
        "angles deg",
        np.round(np.rad2deg(np.arctan2(np.array(samples)[:6, 2], -np.array(samples)[:6, 1])), 2),
    )
    return np.asarray(samples)


if __name__ == "__main__":
    a = hinge()
    b = hinge(rho=0.2)
    c = hinge(anchor=0.35)
    print("max uniform density response mm", 1000 * np.max(np.linalg.norm(a - b, axis=-1)))
    print("max distant anchor response mm", 1000 * np.max(np.linalg.norm(c - a, axis=-1)))

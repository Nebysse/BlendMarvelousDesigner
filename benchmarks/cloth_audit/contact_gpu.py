# SPDX-License-Identifier: GPL-3.0-or-later
"""Synthetic GPU crossings. Run at the root of a Zhilan checkout."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_gpu import Preview, plane, sheet


def contact(tier, action, height=0.5, fps=60, drag_steps=20, seam_length=15.):
    base = sheet(divisions=10)
    n = len(base["Xinit"])
    x = np.array([[-7.0, -6.0, height], [13.0, -6.0, height], [-7.0, 14.0, height]])
    release = action.startswith("release")
    stitch = action in ("sew", "control")
    parts = [base["Xinit"], x]
    faces = [base["F"], [[n, n + 1, n + 2]]]
    if stitch:
        parts.append(x + [0.0, 0.0, -seam_length])
        faces.append([[n + 3, n + 4, n + 5]])
    co = np.vstack(parts)
    seam = [[n, n + 3]] if action == "sew" else []
    scene = {
        "Xinit": co,
        "F": np.vstack(faces).astype("i"),
        "flat": co[:, :2].copy(),
        "offs": np.array([0, n, n + 3][: len(parts)], "i"),
        "E_st": np.array(seam, "i").reshape(-1, 2),
    }
    cfg = {
        "live": True,
        "nedo_mode": tier,
        "nedo_names": ["base", "upper", "lower"][: len(parts)],
        "frozen_pieces": ["base"],
        "fps": fps,
        "gravity_z": 0.0,
        "nedo_paper_rest": True,
    }
    with Preview(
        scene, plane(-1.0), cfg, fitted=True if action in ("control", "release_fitted") else None
    ) as p:
        record = {
            "action": action,
            "tier": tier,
            "fps": fps,
            "start_mm": height,
            "fitted": p.op.fixed_query,
            "substeps": p.substeps,
            "welded": p.mapping.joined,
            "device": p.diagnostics["gpu"],
        }
        zs = []
        sign = -1 if release else 1
        origin = x.mean(axis=0) / 1000.0
        for k in range(3 if stitch else drag_steps + (fps // 5 if release else fps)):
            if not stitch and k < drag_steps:
                p.grab(
                    {
                        "verts": [n, n + 1, n + 2],
                        "id": 1,
                        "origin": origin,
                        "target": origin - [0.0, 0.0, 0.02 * sign * (k + 1) / drag_steps],
                        "strength": 1.0,
                        "radius": 0.04,
                    }
                )
            elif not stitch and k == drag_steps:
                p.grab(None)
                if release:
                    p.params({"gravity": True})
                assert not p._pulling and p._pull_goals is None
            xyz = p.step()
            assert np.allclose(xyz[:n], base["Xinit"] * 0.001, atol=1.0e-7)
            assert np.max(np.abs(xyz[n : n + 3, :2])) < 0.1
            zs.append((xyz[n : n + 3, 2] * 1000.0).tolist())
        record.update(
            first_mm=zs[0],
            min_same_side_mm=float(np.min(sign * np.asarray(zs))),
            last_mm=zs[-1],
            crosses=bool(np.min(sign * np.asarray(zs)) < 0),
        )
        if not stitch:
            record.update(drag_steps=drag_steps, held_mm=zs[drag_steps - 1])
        return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("build/audit_cloth/contact_gpu.json"))
    args = parser.parse_args()
    rows = []
    for tier in ("QUICK", "BALANCED"):
        for fps in (60, 120):
            for action in ("sew", "control", "grab", "release", "release_fitted"):
                r = contact(
                    tier,
                    action,
                    height=-5.0
                    if action.startswith("release")
                    else (5.0 if action == "grab" else 0.5),
                    fps=fps,
                )
                rows.append(r)
                print(
                    tier,
                    fps,
                    action,
                    np.round(r["first_mm"], 3),
                    np.round(r["min_same_side_mm"], 3),
                    np.round(r["last_mm"], 3),
                    flush=True,
                )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(rows, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()

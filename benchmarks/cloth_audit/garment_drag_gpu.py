# SPDX-License-Identifier: GPL-3.0-or-later
"""Replay three progressively faster skirt tugs on the 16,075-point Sea_Puff job."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_gpu import Preview


def run(job):
    cfg = json.loads((job / "s1/config.json").read_text("utf8"))
    with np.load(job / "scene.idx.npz") as s, np.load(job / "avatar.npz") as body:
        names = cfg["nedo_names"]
        if (
            len(s["Xinit"]) != 16075
            or names[-2:] != ["Sea_Skirt_F", "Sea_Skirt_B"]
            or list(s["offs"][-2:]) != [10789, 13432]
        ):
            raise ValueError("This benchmark requires the original Sea_Puff skirt topology")
        faces = s["F"]
        edges = np.unique(
            np.sort(np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [0, 2]]]), axis=1),
            axis=0,
        )
        i, j = edges[edges[:, 0] >= s["offs"][-2]].T
        rest = np.linalg.norm(s["flat"][i] - s["flat"][j], axis=1) * 0.001
        assert np.all(rest > 0)
        with Preview(s, body, cfg) as p:
            for _ in range(240):
                x = p.step()
            assert p.op.config.enable_self_collision
            pins = p.op.model.pinned.copy()
            for n, (vertex, offset, steps, radius, strength) in enumerate(
                [
                    (11087, [0.12, 0, 0.14], 12, 0.04, 1),
                    (12677, [0.15, 0, -0.18], 8, 0.025, 1),
                    (12612, [0.18, 0, 0.15], 2, 0.012, 2.5),
                ],
                start=1,
            ):
                origin = x[vertex].copy()
                ids = np.flatnonzero(np.linalg.norm(x - origin, axis=1) < radius)
                for step in range(1, steps + 1):
                    target = origin + np.array(offset) * step / steps
                    p.grab(
                        {
                            "id": n,
                            "verts": ids,
                            "origin": origin,
                            "target": target,
                            "radius": radius,
                            "strength": strength,
                        }
                    )
                    x = p.step()
                for _ in range(85):
                    x = p.step()
                held = x[vertex].copy()
                p.grab(None)
                assert p._pull_goals is None and p.force is p.rest_force and not p._pulling
                np.testing.assert_array_equal(pins, p.op.model.pinned)
                motion = {}
                for step in range(1, 291):
                    x = p.step()
                    if step in (1, 30, 100, 290):
                        assert np.isfinite(x).all()
                        motion[step] = float(1000 * np.linalg.norm(x[vertex] - held))
                stretch = float(np.max(np.linalg.norm(x[i] - x[j], axis=1) / rest))
                assert motion[290] > 6 and stretch < 2, (motion, stretch)
                yield {
                    "pull_frames": steps,
                    "held_displacement_mm": float(1000 * np.linalg.norm(held - origin)),
                    "travel_from_release_mm": motion,
                    "final_skirt_max_ratio": stretch,
                }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", type=Path)
    parser.add_argument("--out", type=Path, default=Path("build/repair/garment_drag.json"))
    args = parser.parse_args()
    data = list(run(args.job))
    print(data)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")

# SPDX-License-Identifier: GPL-3.0-or-later
"""GPU numerical probes. Run at the root of a Zhilan checkout under Windows.

    python benchmarks/cloth_audit/audit_gpu.py --out build/audit_cloth/probes.json

No .blend input or Blender settings are accessed. Each run builds a synthetic
200 mm square unless otherwise specified. The plane sits a metre below the initial sheet unless specified.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "zhilan" / "solver"))
from nedo.engine import Preview


def sheet(split=False, divisions=20, size=200):
    """The same grid, physically identical after the centre seam is merged."""
    n = divisions
    mid = n // 2
    coords = []
    triangles = []
    offsets = []
    seams = []
    for first, last in [(0, mid), (mid, n)] if split else [(0, n)]:
        start = len(coords)
        offsets.append(start)
        width = last - first + 1
        for y in range(n + 1):
            for x in range(first, last + 1):
                a = len(coords)
                coords.append(((x / n - 0.5) * size, (y / n - 0.5) * size, 0.0))
                if x < last and y < n:
                    triangles.extend(((a, a + 1, a + width + 1), (a, a + width + 1, a + width)))
                if first and x == first:
                    seams.append((mid + y * (mid + 1), a))
    x = np.array(coords, float)
    return {
        "Xinit": x,
        "flat": x[:, :2].copy(),
        "F": np.array(triangles, np.int32),
        "offs": np.array(offsets, np.int32),
        "E_st": np.array(seams, np.int32).reshape(-1, 2),
    }


def plane(z):
    return {
        "body_co": np.array([[-1, -1, z], [1, -1, z], [1, 1, z], [-1, 1, z]], float),
        "body_tri": np.array([[0, 1, 2], [0, 2, 3]], np.int32),
    }


def settings(mesh, tier, fps, **options):
    return dict(
        live=True,
        nedo_mode=tier,
        nedo_names=["A", "B"][: len(mesh["offs"])],
        fps=fps,
        nedo_paper_rest=True,
        **options,
    )


def drop(
    split,
    tier,
    fps,
    *,
    floor=-1.0,
    duration=0.2,
    divisions=20,
    size=200,
    stabilize=True,
    override=None,
    predictor=None,
    damping=None,
    iterations=None,
    radius=None,
    batches=None,
    self_collision=True,
):
    mesh = sheet(split, divisions, size)
    cfg = settings(mesh, tier, fps, nedo_stabilize=stabilize)
    with Preview(mesh, plane(floor), cfg, fitted=override) as p:
        c = p.op.config
        if predictor is not None:
            c.initialization = predictor
        if damping is not None:
            c.damping_rate = damping
        if iterations is not None:
            c.iterations = iterations
        if radius is not None:
            c.query_radius = radius
        if batches is not None:
            p._set_batches(batches)
        c.enable_self_collision = self_collision
        v = dist = 0.0
        steps = round(duration * fps)
        decay = math.exp(-c.damping_rate * c.dt)
        zs = []
        edge = p.op.model.edges
        lengths = p.op.model.rest_edge_length
        begin = time.perf_counter()
        for i in range(steps):
            x = p.step()
            # A freely translating sheet should follow the damped predictor.
            # No force from the plane is included in this reference trajectory.
            for _ in range(p.substeps):
                v = decay * v + c.gravity * c.dt
                dist += v * c.dt
            zs.append(x[:, 2].min())
        ms = 1000 * (time.perf_counter() - begin) / steps
        positions = p.state.positions
        assert len(positions) == (divisions + 1) ** 2
        strain = np.linalg.norm(positions[edge[:, 0]] - positions[edge[:, 1]], axis=1) / lengths
        return {
            "split": split,
            "tier": tier,
            "fps": fps,
            "steps": steps,
            "substeps": p.substeps,
            "size_mm": size,
            "predictor": c.initialization,
            "iterations": c.iterations,
            "particles": len(positions),
            "merged": p.mapping.joined,
            "fitted": p.op.fixed_query,
            "override": override,
            "damp": c.damping_rate,
            "stabilize": stabilize,
            "floor_mm": 1000 * floor,
            "min_gap_mm": 1000 * (float(min(zs)) - floor),
            "final_drop_mm": -1000 * float(x[:, 2].mean()),
            "reference_mm": dist * 1000 if dist < -floor else None,
            "final_z_range_mm": 1000 * float(np.ptp(x[:, 2])),
            "peak_edge_ratio_final": float(strain.max()),
            "mean_ms": ms,
            "radius_mm": 1000 * c.query_radius,
            "batches": batches or p._normal_batches,
            "self_collision": self_collision,
            "device": p.diagnostics["gpu"],
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("build/audit_cloth/probes.json"))
    args = parser.parse_args()
    data = []

    def test(*a, **kw):
        try:
            r = drop(*a, **kw)
        except RuntimeError as e:
            if "接触点过多" not in str(e) or kw.get("size") != 200:
                raise
            data.append({"args": a, "settings": kw, "error": str(e)})
            print("ERROR", a, kw, e, flush=True)
            return
        data.append(r)
        print(
            *(r[k] for k in ("tier", "fps", "particles", "split", "fitted", "substeps")),
            *(
                round(r[k], 3) if r[k] is not None else "-"
                for k in (
                    "damp",
                    "final_drop_mm",
                    "reference_mm",
                    "final_z_range_mm",
                    "min_gap_mm",
                    "peak_edge_ratio_final",
                    "mean_ms",
                )
            ),
            flush=True,
        )

    for tier in ["QUICK", "BALANCED"]:
        for fps in [30, 60, 120]:
            for split in [False, True]:
                test(split, tier, fps)
        test(False, tier, 60, override=True)
        test(True, tier, 60, override=False)
        for split in [False, True]:
            test(split, tier, 60, floor=-0.1, duration=0.5)
        for stab in (False, True):
            for predictor in ("gravity", "adaptive"):
                test(True, tier, 60, stabilize=stab, predictor=predictor)
        test(True, tier, 60, predictor="adaptive", iterations=20)
        test(True, tier, 60, predictor="adaptive", damping=1.5)
        for predictor in ("gravity", "adaptive"):
            for stab in (False, True):
                test(True, tier, 60, predictor=predictor, stabilize=stab, self_collision=False)
        for opt in [{"radius": 0.004}, {"batches": 6}, {"batches": 6, "radius": 0.012}]:
            test(True, tier, 60, predictor="gravity", **opt)
    for n in (108, 109):
        test(False, "QUICK", 60, divisions=n, size=1090)
    for n in (108, 109):
        test(False, "QUICK", 60, divisions=n, size=200)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()

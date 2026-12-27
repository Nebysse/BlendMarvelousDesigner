# SPDX-License-Identifier: GPL-3.0-or-later
"""Physical acceptance checks. Run in a new Windows process with OpenCL."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from audit_gpu import Preview, drop
from contact_gpu import contact
from release_gpu import release
from seam_conflicts import blocked_seams


def garment(job, frames, *, collar_offset=None):
    """Read a saved Zhilan task. Report per-frame solver cost, never viewport FPS."""
    with np.load(job / "scene.idx.npz") as s, np.load(job / "avatar.npz") as a:
        cfg = json.loads((job / "s1/config.json").read_text("utf-8"))
        if "selected_pieces" in cfg:
            raise ValueError("Expected a complete garment job")
        if collar_offset is not None:
            # Test fixture only. Never save the candidate arrangement to the source task.
            s = {k: s[k] for k in s.files}
            ends = np.r_[s["offs"], len(s["Xinit"])]
            for side, sign in (("R", 1.0), ("L", -1.0)):
                i = cfg["nedo_names"].index("Sea_Collar_" + side)
                vertices = s["Xinit"][ends[i] : ends[i + 1]]
                u = np.clip((np.abs(vertices[:, 0]) - 45.0) / 27.0, 0.0, 1.0)
                weight = u * u * (3.0 - 2.0 * u)
                # Reposition outer anchors along with their fabric before pinning.
                # The shared inner neckline stays fixed. Only the in-memory fixture changes.
                vertices += weight[:, None] * np.array(
                    [sign * collar_offset[0], 0.0, collar_offset[1]]
                )
        seams = s["E_st"].astype(int)
        f = s["F"]
        edges = np.unique(
            np.sort(np.vstack((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]])), axis=1), axis=0
        )
        uv = s["flat"]
        rest = np.linalg.norm(uv[edges[:, 0]] - uv[edges[:, 1]], axis=1)

        def intersections(positions):
            return len(blocked_seams(positions, s["F"], seams, s["offs"], cfg["nedo_names"]))

        before_hits = intersections(s["Xinit"] * 0.001)
        times = []
        with Preview(s, a, cfg) as p:
            start = time.perf_counter()
            for _ in range(frames):
                before = time.perf_counter()
                x = p.step()
                times.append(1000 * (time.perf_counter() - before))
            elapsed = time.perf_counter() - start
            assert np.isfinite(x).all()
            ratios = (
                1000
                * np.linalg.norm(x[edges[:, 0]] - x[edges[:, 1]], axis=1)
                / np.maximum(rest, 1.0e-6)
            )
            gaps = 1000 * np.linalg.norm(x[seams[:, 0]] - x[seams[:, 1]], axis=1)
            return {
                "n": len(x),
                "frames": frames,
                "seconds": elapsed,
                "device": p.diagnostics["gpu"],
                "blocked_before": before_hits,
                "blocked_after": intersections(x),
                "bend_hysteresis": p.diagnostics.get("bend_hysteresis", False),
                "step_ms_p50_p95": np.percentile(times[min(10, frames - 1) :], [50, 95]).tolist(),
                "seam_mm_p50_p95_max": np.percentile(gaps, [50, 95, 100]).tolist()
                if len(gaps)
                else [],
                "paper_ratio_p50_p95_max": np.percentile(ratios, [50, 95, 100]).tolist(),
            }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", type=Path)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("build/repair/verify.json"))
    args = parser.parse_args()
    if args.frames < 1 or args.repeats < 1:
        parser.error("--frames and --repeats must be positive")
    results = {}
    failures = []

    def check(name, condition, data):
        results[name] = data
        print("OK" if condition else "FAIL", name, data, flush=True)
        if not condition:
            failures.append(name)

    if args.job:
        results["garment"] = garment(args.job, args.frames)
        print(results["garment"], flush=True)
    for tier in ("QUICK", "BALANCED"):
        for split in (False, True):
            for fps in (30, 60, 120):
                d = drop(split, tier, fps)
                check(
                    f"fall-{tier}-{split}-{fps}",
                    abs(d["final_drop_mm"] / d["reference_mm"] - 1) < 0.05,
                    [d["final_drop_mm"], d["reference_mm"], d["final_z_range_mm"]],
                )
            d = drop(split, tier, 60, floor=-0.1, duration=0.5)
            check(f"ground-{tier}-{split}", -0.05 <= d["min_gap_mm"] <= 3.0, d["min_gap_mm"])
            values = [release(split, tier)["drop_mm"][30] for _ in range(args.repeats)]
            check(f"release-{tier}-{split}", min(values) > 30.0, values)
        for fps in (60, 120):
            d = contact(tier, "sew", fps=fps, seam_length=6.0)
            check(
                f"short-seam-{tier}-{fps}",
                not d["crosses"] and not d["welded"],
                d["min_same_side_mm"],
            )
            for action in ("sew", "grab", "control"):
                d = contact(tier, action, height=5.0 if action == "grab" else 0.5, fps=fps)
                check(f"{action}-{tier}-{fps}", not d["crosses"], d["min_same_side_mm"])
    for n in (108, 109):
        d = drop(False, "QUICK", 60, divisions=n, size=1090)
        check(
            f"threshold-{n}",
            abs(d["final_drop_mm"] / d["reference_mm"] - 1) < 0.05,
            d["final_drop_mm"],
        )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(
        json.dumps({"results": results, "failed": failures}, indent=2), encoding="utf-8"
    )
    if failures:
        raise SystemExit(f"{len(failures)} failed: " + ", ".join(failures))


if __name__ == "__main__":
    main()

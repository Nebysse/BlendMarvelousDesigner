# SPDX-License-Identifier: GPL-3.0-or-later
"""Identical sheets under a frozen layer. Check their ability to separate."""

import argparse
import json
from pathlib import Path

import numpy as np
from audit_gpu import Preview, plane, sheet


def release(split, tier, *, contact=True, gravity=True, stabilize=True, divisions=4, override=None):
    base = sheet(divisions=10)
    n = len(base["Xinit"])
    patch = sheet(split, divisions=divisions, size=divisions * 10)
    x = patch["Xinit"] + [3.0, 4.0, -5.0]
    if not contact:
        base["Xinit"][:, 2] = 100.0
    coords = np.vstack([base["Xinit"], x])
    scene = {
        "Xinit": coords,
        "F": np.vstack((base["F"], patch["F"] + n)),
        "flat": coords[:, :2].copy(),
        "offs": np.r_[0, patch["offs"] + n],
        "E_st": patch["E_st"] + n,
    }
    cfg = {
        "live": True,
        "nedo_mode": tier,
        "nedo_names": ["base", "A", "B"][: len(scene["offs"])],
        "frozen_pieces": ["base"],
        "fps": 60,
        "gravity_z": -9.81 if gravity else 0.0,
        "nedo_paper_rest": True,
        "nedo_stabilize": stabilize,
    }
    with Preview(scene, plane(-2.0), cfg, fitted=override) as p:
        idx = np.arange(n, len(coords))
        unique = p.mapping.first[p.mapping.first >= n]
        assert len(unique) == (divisions + 1) ** 2
        origin = x.mean(axis=0) / 1000.0
        pins = p.op.model.pinned.copy()
        assert not pins[p.mapping.forward[idx]].any()
        # Classification is an output of this experiment. Do not require the
        # old solver's mapping from a split panel to its fitted preset.

        def sample():
            frame = p.step()
            assert np.allclose(frame[:n], base["Xinit"] * 0.001, atol=1.0e-7)
            return frame[unique] * 1000.0

        for k in range(20):
            p.grab(
                {
                    "verts": idx,
                    "id": 1,
                    "origin": origin,
                    "strength": 1.0,
                    "radius": 0.1,
                    "target": origin + [0.0, 0.0, 0.001 * (k + 1)],
                }
            )
            held = sample()
        p.grab(None)
        if not gravity:
            p.params({"gravity": True})
        assert not p._pulling and p._pull_goals is None and p._selection is None
        assert p.force is None and np.array_equal(pins, p.op.model.pinned)
        falls = {}
        for k in range(30):
            current = sample()
            if k + 1 in (1, 6, 12, 30):
                falls[k + 1] = float((held[:, 2] - current[:, 2]).mean())
        return {
            "split": split,
            "tier": tier,
            "contact": contact,
            "gravity_during_drag": gravity,
            "stabilize": stabilize,
            "override": override,
            "divisions": divisions,
            "fitted": p.op.fixed_query,
            "merged": p.mapping.joined,
            "held_z_mm": float(held[:, 2].mean()),
            "held_peak_z_mm": float(held[:, 2].max()),
            "drop_mm": falls,
            "device": p.diagnostics["gpu"],
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("build/audit_cloth/release_gpu.json"))
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("At least one repeat required")
    rows = []
    for tier in ("QUICK", "BALANCED"):
        for split in (False, True):
            for options in [{} for _ in range(args.repeats)] + [
                {"contact": False},
                {"gravity": False},
                {"stabilize": False},
                {"override": not split},
                {"divisions": 8},
            ]:
                r = release(split, tier, **options)
                rows.append(r)
                print(
                    tier,
                    split,
                    options,
                    round(r["held_z_mm"], 4),
                    np.round(list(r["drop_mm"].values()), 3),
                    flush=True,
                )
            default = rows[-args.repeats - 5 : -5]
            d = np.asarray([[r["drop_mm"][k] for k in (12, 30)] for r in default])
            print(
                "SUMMARY",
                tier,
                split,
                "min / median / max at 12 & 30 frames",
                np.round(np.percentile(d, [0, 50, 100], axis=0), 3).tolist(),
            )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(rows, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()

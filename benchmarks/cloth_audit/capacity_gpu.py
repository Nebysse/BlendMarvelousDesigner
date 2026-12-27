# SPDX-License-Identifier: GPL-3.0-or-later
"""Use separate processes so the GPU allocation state starts identical."""

import argparse
import subprocess
import sys

import numpy as np
from audit_gpu import Preview, plane, settings, sheet


def probe(mode):
    mesh = sheet(divisions=108, size=200)
    cfg = settings(mesh, "QUICK", 60)
    with Preview(mesh, plane(-1.0), cfg) as p:
        assert not p.op.fixed_query and p._normal_batches == 6
        if mode != "rest":
            p.grab(
                {"verts": [5940], "origin": [0.0, 0.0, 0.0], "target": [0.0, 0.0, 0.001], "id": 1}
            )
            assert p._pulling
            if mode == "drag_with_six_batches":
                p._set_batches(6)
        for k in range(2):
            try:
                x = p.step()
            except RuntimeError as e:
                if "接触点过多" not in str(e):
                    raise
                print(mode, "step", k + 1, "rejected", str(e), flush=True)
                break
            print(
                mode,
                "step",
                k + 1,
                "returned frame",
                len(x),
                "finite",
                np.isfinite(x).all(),
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    modes = ("rest", "drag", "drag_with_six_batches")
    parser.add_argument("--mode", choices=modes)
    args = parser.parse_args()
    if args.mode:
        probe(args.mode)
    else:
        for mode in modes:
            subprocess.run([sys.executable, "-B", __file__, "--mode", mode], check=True)

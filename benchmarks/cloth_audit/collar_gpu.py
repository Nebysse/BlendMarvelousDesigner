# SPDX-License-Identifier: GPL-3.0-or-later
"""Read-only Sea_Collar arrangement sweep for the Xiaolan garment fixture."""

import argparse
import json
from pathlib import Path

from verify_gpu import garment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job", type=Path)
    parser.add_argument("--frames", type=int, default=240)
    parser.add_argument("--out", type=Path, default=Path("build/repair/collar.json"))
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive")
    results = []
    for dx, dz in [(0, 0), (1, 4), (0, 5.5), (0, 6), (0, 7), (0, 8)]:
        row = garment(args.job, args.frames, collar_offset=(dx, dz))
        row.update(dx_mm=dx, dz_mm=dz)
        results.append(row)
        print(
            dx,
            dz,
            row["blocked_before"],
            row["blocked_after"],
            row["seam_mm_p50_p95_max"],
            row["step_ms_p50_p95"],
            flush=True,
        )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

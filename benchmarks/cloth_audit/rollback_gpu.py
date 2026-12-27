# SPDX-License-Identifier: GPL-3.0-or-later
"""Build a throwaway OpenCL library with a one-pair cap. Requires MSVC on Windows."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LIMIT = """    if (ac9_dat_batches == 0 || (ac9_dat_batches == 2 && !replayed)) {
        g_ocl_work.max_sc_pairs = 1;
        g_ocl_work.sc_owner_mesh = 0;
    }
"""


def launch():
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=build, prefix="contact-") as folder:
        work = Path(folder)
        src = ROOT / "zhilan/solver"
        shutil.copytree(
            src / "nedo",
            work / "nedo",
            ignore=shutil.ignore_patterns("*.dll", "*.pyc", "__pycache__"),
        )
        shutil.copy2(src / "seam_conflicts.py", work)
        header = work / "nedo/core/native/nedo_ocl_impl.h"
        contents = header.read_text("utf8")
        point = "    int sc_can_reuse ="
        flag = "    if (sc_ovf) {"
        if contents.count(point) != 1 or contents.count(flag) != 1:
            raise RuntimeError("Inspect the new contact retry path before injecting the test cap")
        contents = contents.replace(point, LIMIT + point)
        contents = contents.replace(
            flag,
            flag
            + r' fprintf(stderr,"AUDIT_REAL_DEVICE_OVERFLOW batches=%d replayed=%d\n",ac9_dat_batches,replayed);',
        )
        header.write_text(contents, encoding="utf8")
        result = subprocess.run(
            [sys.executable, "-B", __file__, "--probe"],
            check=False,
            cwd=work,
            stderr=subprocess.STDOUT,
            stdout=subprocess.PIPE,
            encoding="utf8",
            env={**os.environ, "PYTHONUTF8": "1"},
        )
        print(result.stdout, end="")
        result.check_returncode()
        for mode, retry in [(0, 0), (0, 1), (2, 0)]:
            assert f"AUDIT_REAL_DEVICE_OVERFLOW batches={mode} replayed={retry}" in result.stdout
        assert result.stdout.count("AUDIT_REAL_DEVICE_OVERFLOW") == 3


def probe():
    # Only compile in a disposable child directory, never in the source tree.
    work = Path.cwd()
    assert work.parent == ROOT / "build" and work.name.startswith("contact-")
    sys.path.insert(0, str(work))
    from nedo.core.native_bridge import compile_native_library, native_lib_path

    if not native_lib_path().resolve().is_relative_to(work):
        raise RuntimeError("Expected an isolated test DLL")
    ok, msg = compile_native_library()
    if not ok:
        raise RuntimeError(msg)
    from audit_gpu import plane, settings, sheet
    from nedo.engine import Preview

    mesh = sheet(divisions=6, size=60)
    x = mesh["Xinit"]
    n = len(x)
    u = x[:, 0]
    x[:, 2] = np.maximum(u, 0) * np.sin(0.8)
    u[u > 0] *= np.cos(0.8)
    mesh.update(
        Xinit=np.vstack([x, x + [0, 0, 1.0]]),
        flat=np.vstack([mesh["flat"]] * 2),
        F=np.vstack([mesh["F"], n + mesh["F"]]),
        offs=np.array([0, n], np.int32),
    )
    fixed = np.flatnonzero(mesh["Xinit"][:, 0] <= 0.0)
    cfg = settings(
        mesh,
        "BALANCED",
        60,
        pins=[{"verts": fixed}],
        gravity_z=-9.81,
        bend_fric2={"kappa_per_m": 60.0, "ratio": 100.0, "start_mm": 2.0},
    )

    def state(p):
        s = p.state
        return {
            k: v.copy()
            for k, v in {
                "positions": s.positions,
                "vel": s.velocity,
                "prev": s.previous_velocity,
                "grad": s.history.last_gradient,
                "upd": s.history.last_update,
                "scales": s.log_scale6,
                "bend": p._bend_memory(read=True),
            }.items()
        }

    with Preview(mesh, plane(-1.0), cfg) as p:
        p._set_batches(1)
        for _ in range(8):
            p.step(readback_full=True)
        print(p.diagnostics["gpu"], "bend_hysteresis", p.diagnostics["bend_hysteresis"])
        assert p.diagnostics["bend_hysteresis"]
        a = state(p)
        frame = p.state.frame
        print(
            "before rollback at",
            frame,
            "max bend",
            abs(a["bend"][:, 1]).max(),
            "vel",
            abs(a["vel"]).max(),
        )
        p._set_batches(0)
        try:
            p.step(readback_full=False)
        except RuntimeError as err:
            print("expected", err)
            assert "接触点过多" in str(err)
        else:
            raise AssertionError("expected failure on forced one-pair cap")
        b = state(p)
        print("rollback max abs delta", {k: float(abs(v - b[k]).max()) for k, v in a.items()})
        assert p.state.frame == frame and all(np.array_equal(v, b[k]) for k, v in a.items())
        p._set_batches(2)
        p.step(readback_full=True)
        assert p.state.frame == frame + p.substeps
        c = state(p)
        print(
            "successful capacity retry advanced frames",
            p.state.frame - frame,
            "max changes",
            {k: float(abs(v - c[k]).max()) for k, v in a.items()},
        )
        assert np.any(a["positions"] != c["positions"]) and np.any(a["bend"] != c["bend"])


if __name__ == "__main__":
    if sys.argv[1:] == ["--probe"]:
        probe()
    else:
        launch()

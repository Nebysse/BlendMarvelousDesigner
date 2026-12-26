# SPDX-License-Identifier: GPL-3.0-or-later
"""blender -b --factory-startup --offline-mode --python-exit-code 1 --python tests/simulate.py"""
from pathlib import Path
import sys

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from zhilan import dress
from zhilan.core import allowance, pattern_build, precision, prepare_plan, spec
from zhilan.solver.nedo.engine import Preview
from zhilan.solver.nedo.layered import LayeredPreview


def build_sample():
    garment = spec.new_spec("直线缝合")
    left = precision.add_shape(garment, "RECT", (-30, 0), 40, 60, name="左片")
    right = precision.add_shape(garment, "RECT", (30, 0), 40, 60, name="右片")
    # Both sides run bottom to top. The right panel's left edge winds down.
    garment["seams"].append({
        "id": "center", "enabled": True, "source": "user",
        "a": {"piece": left, "from": ["E2", 0], "to": ["E2", 1], "dir": 1},
        "b": {"piece": right, "from": ["E4", 1], "to": ["E4", 0], "dir": -1},
    })
    for pc in garment["pieces"]:
        pc["seam_allowance_mm"] = 8.0
        np.testing.assert_allclose(np.ptp(allowance.contour(pc, 8.0), axis=0), [56, 76])
    precision.split_outline(garment, left, "E2", parts=3)
    garment = spec.loads(spec.dumps(garment))
    assert garment["seams"][0]["id"] == "center"
    pattern, _ = pattern_build.build(garment, h=10)
    triangles, bad = dress.triangulate(pattern)
    assert not bad, bad
    initial = [np.pad(pattern[f"V{i}"], ((0, 0), (0, 1))) for i in range(2)]
    mesh = prepare_plan.assemble(pattern, triangles, initial)
    assert mesh.names == [left, right] and mesh.stitches.shape == (7, 2)
    a, b = mesh.stitches.T
    np.testing.assert_allclose(mesh.initial[b] - mesh.initial[a], [[20, 0, 0]] * 7, atol=1e-5)
    return mesh


def simulate(mesh, tier):
    scene = dict(Xinit=mesh.initial, F=mesh.triangles, offs=mesh.offsets,
                 E_st=mesh.stitches, flat=mesh.flat)
    avatar = dict(body_co=np.empty((0, 3)), body_tri=np.empty((0, 3), dtype=np.int32))
    cfg = dict(live=True, fps=60, nedo_mode=tier, nedo_names=mesh.names, nedo_paper_rest=True,
               gravity_z=0, frozen_pieces=[mesh.names[0]])
    a, b = mesh.stitches.T
    fixed = slice(0, mesh.offsets[1])
    gaps = []
    with Preview(scene, avatar, cfg) as preview:
        stats = preview.diagnostics
        # A welded seam would measure zero before the first solver step.
        assert stats["gpu_only"] and stats["merged_stitches"] == 0
        assert stats["spring_stitches"] == len(a)
        for step in range(24):
            mm = preview.step() * 1000
            assert mm.shape == mesh.initial.shape and np.isfinite(mm).all(), step
            np.testing.assert_allclose(mm[fixed], mesh.initial[fixed], atol=1e-4, rtol=0)
            p, q, r = mm[mesh.triangles].transpose(1, 0, 2)
            areas = np.linalg.norm(np.cross(q - p, r - p), axis=1) * 0.5
            area_ratio = areas.sum() / (2 * 40 * 60)
            assert areas.min() > 0.01 and 0.7 < area_ratio < 1.3, (tier, step, areas.min(), area_ratio)
            gaps.append(float(np.linalg.norm(mm[a] - mm[b], axis=1).max()))

    assert max(gaps[-6:]) < 1.0, (tier, gaps)
    print(f"{tier} | {stats['gpu']} | {len(mm)} vertices, {len(areas)} faces, {len(a)} stitches, "
          f"{len(gaps)} steps | max gap in mm: start 20, first {gaps[0]:.4f}, last six {max(gaps[-6:]):.4f}")


def simulate_follow(mesh):
    """Use real GPU state at a layer change, including the old sheet's support."""
    scene = dict(Xinit=mesh.initial, F=mesh.triangles, offs=mesh.offsets,
                 E_st=mesh.stitches, flat=mesh.flat)
    avatar = dict(body_co=np.empty((0, 3)), body_tri=np.empty((0, 3), dtype=np.int32))
    sleeve, cuff = mesh.names
    cfg = dict(live=True, fps=60, nedo_mode="BALANCED", nedo_names=mesh.names,
               nedo_paper_rest=True, gravity_z=-9.81, nedo_sequential=True,
               layers={sleeve: 0, cuff: 5}, nedo_layer_delay=4, nedo_freeze_done=True,
               nedo_tension={cuff: 6.}, nedo_piece_support={sleeve: .5})
    split = mesh.offsets[1]
    for follow in (0, 1):
        with LayeredPreview(scene, avatar, dict(cfg, nedo_follow={sleeve: follow})) as sim:
            for _ in range(4):
                start = sim.step().copy()
            assert sim.current.diagnostics["nedo_tension"] == {}
            for _ in range(5):
                end = sim.step()
            assert sim.transitions[-1]["following"] == ([sleeve] if follow else [])
            p = sim.current
            assert p.diagnostics["gpu_only"] and p.diagnostics["nedo_tension"] == {cuff: 6.}
            np.testing.assert_allclose(p.rest_force[:split, 3], 600. * p.op.vertex_mass[:split])
            np.testing.assert_array_equal(p.rest_force[split:, 3], 0.)
            assert np.isfinite(end).all()
            delta = abs(end[:split] - start[:split]).max()
            assert (delta > 1.e-5 if follow else delta < 1.e-7), (follow, delta)
            print(f"GPU layer follow {follow} | previous sheet motion {delta*1000:.4f} mm")


if __name__ == "__main__":
    sample = build_sample()
    for mode in ("QUICK", "BALANCED"):
        simulate(sample, mode)
    simulate_follow(sample)

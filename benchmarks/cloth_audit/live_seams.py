# SPDX-License-Identifier: GPL-3.0-or-later
"""Exercise live topology rebuilds with both backends and a selected subset."""

import numpy as np
from audit_gpu import Preview, plane, settings, sheet
from cpu_preview import CPUPreview
from selected import SelectedPreview


def run(factory, initially_off, selected):
    mesh = sheet(True, divisions=6, size=60)
    labels = np.array(["hem"] * len(mesh["E_st"]))
    if initially_off:
        mesh["E_seam_off"] = labels
        mesh["E_st_off"] = mesh["E_st"]
        mesh["E_st"] = np.empty((0, 2), "i")
    else:
        mesh["E_seam"] = labels
    cfg = settings(mesh, "BALANCED", 60)
    if selected:
        cfg.update(selected_pieces=["A", "B"], assembly_anchors=[])
    solver = (
        SelectedPreview(factory, mesh, plane(-1), cfg)
        if selected
        else factory(mesh, plane(-1), cfg)
    )
    with solver as s:
        preview = s.solver if selected else s
        for _ in range(3):
            prev = s.step()
        for off in (not initially_off, initially_off, not initially_off):
            s.params({"seams_off": ["hem"] if off else []})
            if factory is Preview:
                n = preview.mapping.joined + len(preview.mapping.pairs)
                now = preview.state.positions[preview.mapping.forward][:, 1]
            else:
                n = len(preview.seams)
                now = preview.x[:, 2]
            assert n == (0 if off else len(labels)), (off, n)
            np.testing.assert_allclose(now, prev[:, 2], atol=1.0e-6)
            prev = s.step()
            assert np.isfinite(prev).all() and prev[:, 2].mean() < now.mean() + 1.0e-5
    print(factory.__name__, initially_off, selected, "ok")


if __name__ == "__main__":
    for backend in (CPUPreview, Preview):
        for disabled in (False, True):
            for subset in (False, True):
                run(backend, disabled, subset)

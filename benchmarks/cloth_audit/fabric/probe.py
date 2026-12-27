# SPDX-License-Identifier: GPL-3.0-or-later
"""Standalone CPU probes of Zhilan GPU preprocessing. No Blender or OpenCL context."""

import ctypes
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "zhilan" / "solver"))
import nedo.engine as E
from nedo.core import geometry
from nedo.core.frame import Frame
from nedo.elastic import Elasticity, along

api = Frame(ctypes.CDLL(str(Path(geometry.__file__).parent / "native" / "libnedo_core_amd64.dll")))
geometry.require_native_backend = lambda: SimpleNamespace(frame=api)


class Stop(Exception):
    pass


def stop():
    raise Stop()


E._open_backend = stop
pts = np.array([[0.0, 0, 0], [10, 0, 0], [0, 10, 0], [10, 0, 0], [30, 0, 0], [10, 20, 0]])
scene = {
    "Xinit": pts,
    "flat": pts[:, :2],
    "F": np.array([[0, 1, 2], [3, 4, 5]], "i"),
    "E_st": np.array([[1, 3]], "i"),
    "offs": np.array([0, 3], "i"),
}
avatar = {"body_co": np.empty((0, 3)), "body_tri": np.empty((0, 3), "i")}


def sample(D=2e-6, tension=1.0, coeff=1.0, rhoB=0.30):
    mat = {"ku": coeff * 100, "kv": coeff * 200, "ks": coeff * 10, "kappa_y": coeff}
    cfg = {
        "nedo_names": ["A", "B"],
        "live": True,
        "nedo_mode": "BALANCED",
        "mi": {"D": D},
        "tri_ke": mat["ku"],
        "tri_ka": mat["kv"],
        "tri_ks": mat["ks"],
        "membrane": "bw",
        "bend_fric2": {"kappa_per_m": coeff, "ratio": 100.0, "start_mm": 2.0},
        "density": 0.1,
        "fabric_pieces": {"B": dict(D=8e-6, rho=rhoB, **mat)},
        "nedo_tension": {"A": tension},
    }
    try:
        E.Preview(scene, avatar, cfg)
    except Stop as e:
        z = e.__traceback__.tb_next.tb_frame.f_locals
    m = z["mapping"]
    s = z["settings"]
    rho = z["mapped"](z["density"])
    area = np.array([50.0, 200.0]) * 1.0e-6
    model = geometry.build_cloth_model(m.x, m.faces, vertex_density=rho)
    mass = api.multiply(model.vertex_area, s.density, model.vertex_density)
    return {
        "joined": m.joined,
        "springs": len(m.pairs),
        "density": rho.round(5).tolist(),
        "bend": z["mapped"](45000.0e-9 * z["bending"]).tolist(),
        "tri": [s.tri_ke, s.tri_ka],
        "expected_mg": round(1.0e6 * np.dot(area, z["density"]), 6),
        "native_mg": round(float(1.0e6 * mass.sum()), 6),
    }


def edge_order(order):
    # Same two triangles, different vertex numbering. First shared endpoint
    # belongs to a coalesced sewing vertex with mean ke, other is homogeneous.
    x = np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0.01, -0.01, 0]], "f")
    f = np.array([[0, 1, 2], [1, 0, 3]], "i")
    bend = np.array([6.75e-5, 4.5e-5, 4.5e-5, 4.5e-5], "f")
    m = geometry.build_cloth_model(x[order], np.argsort(order)[f], vertex_edge_ke=bend[order])
    return float(m.hinge_edge_ke[0])


def curved_strip(n):
    # A strip with one radian of total turn. Only the n-1 axial hinges bend.
    k = 4.5e-5
    L = 0.1
    phi = 1.0 / n
    return (n - 1) * 0.5 * k * L * phi**2


def band(width):
    model = SimpleNamespace(dm_inverse=np.eye(2)[None] * 100.0, face_area=np.array([5.0e-5]))
    cfg = {
        "nedo_names": ["A"],
        "elastic": [
            {"piece": "A", "line": [[0, 0], [10, 0]], "ratio": 0.7, "w": width, "ke_scale": 0.6}
        ],
    }
    e = Elasticity(
        cfg, {"flat": scene["flat"][:3], "E_st": []}, scene["F"][:1], np.zeros(3, "i"), model
    )
    return len(e.active)


def live_edit():
    # The same methods as the worker, with a standalone one-face elastic.
    model = SimpleNamespace(dm_inverse=np.eye(2)[None] * 100.0, face_area=np.array([5.0e-5]))
    cfg = {
        "nedo_names": ["A"],
        "elastic": [{"piece": "A", "ratio": 0.7, "dir": [1.0, 0.0], "ke_scale": 0.6}],
    }
    e = Elasticity(
        cfg, {"flat": scene["flat"][:3], "E_st": []}, scene["F"][:1], np.zeros(3, "i"), model
    )
    sim = E.Preview.__new__(E.Preview)
    sim.elastic = e
    sim.frozen = frozenset()
    old = dict(e.whole["A"])
    sim.params({"elastic": {}})
    sim.params({"elastic": {"A": 0.7}})

    class Access(dict):
        def __init__(self):
            super().__init__({"seams_off": ["S"]})
            self.read = []

        def get(self, k, *args):
            self.read.append(k)
            return super().get(k, *args)

        def __contains__(self, k):
            self.read.append(k)
            return super().__contains__(k)

        def __getitem__(self, k):
            self.read.append(k)
            return super().__getitem__(k)

    update = Access()
    sim.params(update)
    return {"before": old, "after": e.whole["A"], "keys_read_for_seam_toggle": update.read}


result = {
    "base": sample(),
    "D_x4": sample(D=8e-6),
    "K_x100": sample(coeff=100),
    "tension_1.01": sample(tension=1.01),
    "rhoB_500gsm": sample(rhoB=0.5),
    "hinge_ke_by_numbering": [edge_order([0, 1, 2, 3]), edge_order([1, 0, 2, 3])],
    "analytical_strip_bend_J": {n: curved_strip(n) for n in (10, 20, 40)},
    "live": live_edit(),
    "band_active_faces": {w: band(w) for w in (2, 3, 4)},
}
result["ratio_30pct_by_initial_3D_ratio"] = {
    stretch: float(
        100.0
        / along(scene["flat"], scene["F"][:1], [[1.0, 0]], np.eye(2)[None] * 100.0 / stretch, 0.30)[
            0, 0, 0
        ]
    )
    for stretch in (1.0, 1.5, 2.0)
}
assert result["K_x100"] == result["base"]
out = json.dumps(result, ensure_ascii=False, indent=2)

print(out)

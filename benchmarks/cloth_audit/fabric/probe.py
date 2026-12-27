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
from nedo.fabric import apply_fabric

lib = ctypes.CDLL(str(Path(geometry.__file__).parent / "native" / "libnedo_core_amd64.dll"))
api = Frame(lib)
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
    area = np.array([50.0, 200.0]) * 1.0e-6
    model = geometry.build_cloth_model(m.x, m.faces)
    owner = np.repeat([0, 1], 3)
    apply_fabric(model, scene, scene["F"], owner, cfg)
    Elasticity(cfg, scene, scene["F"], owner, model)
    mass = api.multiply(model.vertex_area, s.density, model.vertex_density)
    # Use two independent hinges, since the sample above only joins one vertex.
    p = np.array([[0., 0., 0.], [.006, 0., 0.], [0., .006, 0.], [.006, -.006, 0.]])
    x = np.concatenate([p, p + .1])
    f = np.array([[0, 1, 2], [1, 0, 3], [4, 5, 6], [5, 4, 7]])
    hinged = geometry.build_cloth_model(x, f)
    apply_fabric(hinged, {"flat": x[:, :2]*1000}, f, np.repeat([0, 1], 4), cfg)
    return {
        "joined": m.joined,
        "springs": len(m.pairs),
        "density": model.vertex_density.astype(float).round(5).tolist(),
        "bend": hinged.hinge_edge_ke.tolist(),
        "membrane_gains": np.abs(model.cloth_face_mat[0]).tolist(),
        "tension": (model.face_area / area).round(5).tolist(),
        "tri": [s.tri_ke, s.tri_ka],
        "expected_mg": round(1.0e6 * np.dot(area, [.1, min(rhoB, .35)]), 6),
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
    # An n x n grid with one radian of total turn. n*(n-1) axial hinges bend.
    L = 0.1
    h = L/n
    x = h * np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, -1, 0]], float)
    f = np.array([[0, 1, 2], [1, 0, 3]])
    model = geometry.build_cloth_model(x, f)
    apply_fabric(model, {}, f, np.zeros(4, 'i'), {"nedo_names": ["A"]})
    k = float(model.hinge_edge_ke[0])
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
    old = dict(e.whole["A"])
    e.params({})
    e.params({"A": 0.7})
    return {"before": old, "after": e.whole["A"]}


def gradient_probe():
    """Compare every component of the CPU implementation with energy differences."""
    ptr = ctypes.c_void_p
    fn = lib.nedo_cloth_elasticity_grad_per_face
    fn.argtypes = [ptr, ctypes.c_int, ptr, ptr, ptr, ptr, ctypes.c_int, ptr, ptr, ptr]
    fn.restype = None
    x = np.array([[.03, -.12, .04], [.95, .21, .17], [.36, .85, -.05]], 'f')
    faces = np.array([[0, 1, 2]], 'i')
    dm = np.array([[1.15, -.3], [.08, 1.1]], 'f')
    area = np.array([.37], 'f')
    errors = []
    for u0, v0, shear in [(1., 1., 1.), (1.3, .8, 1.8), (.88, 1.2, .72)]:
        mat = np.array([-u0, v0, shear], 'f')
        grad = np.zeros_like(x)
        fn(x.ctypes.data, 1, faces.ctypes.data, dm.ctypes.data, area.ctypes.data,
           mat.ctypes.data, 0, None, None, grad.ctypes.data)

        def energy(z):
            a, b = ((z[1:]-z[0]).T @ dm).T
            u, v = np.linalg.norm(a), np.linalg.norm(b)
            J = np.linalg.norm(np.cross(a, b))
            s = min(u0, v0)
            return float(area[0]) * (s*(6.*(u-v)**2 + 18.*(J-1.)**2) + 12.*shear*(u*v-J)
                                     + 24.*((u0-s)*(u-1.)**2 + (v0-s)*(v-1.)**2))

        numeric = np.empty(x.shape)
        for idx in np.ndindex(x.shape):
            dx = np.zeros(x.shape)
            dx[idx] = 1.e-6
            numeric[idx] = (energy(x+dx)-energy(x-dx)) / (2.e-6)
        np.testing.assert_allclose(grad, numeric, rtol=2.e-5, atol=5.e-6)
        errors.append(float(np.max(np.abs(grad - numeric))))
    return errors


def stitch_probe():
    fn = lib.nedo_stitch_grad
    ptr = ctypes.c_void_p
    fn.argtypes = [ptr, ctypes.c_int, ptr, ptr, ctypes.c_float, ptr]
    fn.restype = None
    x = np.array([[1., 0., 0.], [0., 0., 0.], [0., 1., 0.]], 'f')
    pairs = np.array([[0, 1, 1], [0, 1, 2]], 'i')
    weights = np.array([-.25, .5], 'f')
    grad = np.zeros_like(x)
    fn(x.ctypes.data, 2, pairs.ctypes.data, weights.ctypes.data, 1., grad.ctypes.data)
    np.testing.assert_allclose(grad, [[1.25, -.5, 0.], [-.75, .25, 0.], [-.5, .25, 0.]])
    return grad.tolist()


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
    "native_gradient_max_abs_error": gradient_probe(),
    "native_stitches": stitch_probe(),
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
assert result["K_x100"]["membrane_gains"] != result["base"]["membrane_gains"]
assert result["D_x4"]["bend"][0] > result["base"]["bend"][0]
assert result["D_x4"]["bend"][1] == result["base"]["bend"][1]
assert result["tension_1.01"]["joined"] == result["base"]["joined"] == 1
assert result["live"]["after"] == result["live"]["before"]
assert len(set(result["hinge_ke_by_numbering"])) == 1
assert set(result["band_active_faces"].values()) == {1}
np.testing.assert_allclose(list(result["ratio_30pct_by_initial_3D_ratio"].values()), .30)
for key in ("base", "D_x4", "K_x100", "tension_1.01", "rhoB_500gsm"):
    np.testing.assert_allclose(result[key]["native_mg"], result[key]["expected_mg"], atol=2.e-5)
out = json.dumps(result, ensure_ascii=False, indent=2)

print(out)

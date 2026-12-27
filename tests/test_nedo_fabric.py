# SPDX-License-Identifier: GPL-3.0-or-later
"""CPU-only regression tests for the material data consumed by OpenCL."""

import unittest
from types import SimpleNamespace

import numpy as np

from zhilan.solver.nedo.elastic import Elasticity, band_faces
from zhilan.solver.nedo.fabric import apply_fabric
from zhilan.solver.nedo.seams import close_seams, point_stitches


def rest_model(flat, faces, mapped=None, hinge=None):
    """Right-handed local frame of each triangle, as in nf_triangles."""
    points = np.asarray(flat, float)[faces] * 0.001
    e1, e2 = (points[:, 1:] - points[:, :1]).transpose(1, 0, 2)
    d = np.linalg.norm(e1, axis=1)
    h = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) / d
    area = d * h * 0.5
    dm = np.zeros((len(points), 2, 2), float)
    dm[:, 0, 0] = d
    dm[:, 0, 1] = np.sum(e1 * e2, axis=1) / d
    dm[:, 1, 1] = h
    mapped = faces if mapped is None else mapped
    return SimpleNamespace(
        faces=mapped,
        dm_inverse=np.linalg.inv(dm).astype("f"),
        face_area=area.astype("f"),
        vertex_area=np.bincount(mapped.ravel(), weights=np.repeat(area / 3.0, 3)),
        hinge_faces=np.array([[0, 1]], "i") if hinge is not None else [],
        bending_indices=np.array([hinge], "i") if hinge is not None else None,
        hinge_length=np.empty(1, "f"),
    )


class FabricTests(unittest.TestCase):
    def test_sewn_mass(self):
        flat = np.array([[0.0, 0], [10, 0], [0, 10], [10, 0], [30, 0], [10, 20]])
        faces = np.arange(6).reshape(2, 3)
        model = rest_model(flat, faces, np.array([[0, 1, 2], [1, 3, 4]]))
        cfg = {"nedo_names": ["A", "B"], "density": 0.1, "fabric_pieces": {"B": {"rho": 0.3}}}
        apply_fabric(model, {"flat": flat}, faces, np.repeat([0, 1], 3), cfg)
        self.assertAlmostEqual(model.vertex_density[1], 0.26)
        self.assertAlmostEqual(
            np.dot(model.vertex_density, model.vertex_area) * 1.0e6, 65.0, places=4
        )

    def test_grain_invariance_and_shear(self):
        flat = np.array([[0.0, 0], [10, 10], [0, 20]])
        for order in ([0, 1, 2], [1, 0, 2], [2, 0, 1]):
            faces = np.array([order])
            model = rest_model(flat, faces)
            cfg = {"nedo_names": ["A"], "tri_ke": 6000.0, "tri_ka": 1500.0, "tri_ks": 80.0}
            apply_fabric(model, {"flat": flat}, faces, np.zeros(3, "i"), cfg)
            ref = (flat[faces[0, 1:]] - flat[order[0]]).T * 0.001
            np.testing.assert_allclose(np.abs(ref @ model.dm_inverse[0]), np.eye(2), atol=1.0e-6)
            u, v, s = model.cloth_face_mat[0]
            self.assertGreater(-u, 1.0)
            self.assertLess(v, 1.0)
            self.assertGreater(s, 1.0)
            self.assertEqual(model.cloth_face_mat.dtype, np.float32)
            self.assertTrue(model.cloth_face_mat.flags.c_contiguous)

    def test_reference_material(self):
        flat = np.array([[0.0, 0], [10, 0], [0, 10]])
        faces = np.array([[0, 1, 2]])
        model = rest_model(flat, faces)
        cfg = {"nedo_names": ["A"], "tri_ke": 3000.0, "tri_ka": 3000.0, "tri_ks": 29.0}
        apply_fabric(model, {}, faces, np.zeros(3, "i"), cfg)
        self.assertIsNone(model.cloth_face_mat)
        for key in ("tri_ke", "tri_ka", "tri_ks", "density"):
            with self.assertRaises(ValueError):
                apply_fabric(model, {}, faces, np.zeros(3, "i"), dict(cfg, **{key: float("nan")}))
        with self.assertRaises(ValueError):
            apply_fabric(model, {}, faces, np.zeros(3, "i"), dict(cfg, tri_ke=1000.0))

    def test_hinge_symmetry_resolution_and_absolute_bending(self):
        def hinge(mm, D, override=False, reverse=False):
            p = mm * np.array([[0.0, 0], [1.0, 0], [0.5, np.sqrt(0.75)]])
            flat = np.concatenate((p, p))
            faces = np.arange(6).reshape(2, 3)
            shared = [1, 0] if reverse else [0, 1]
            mapped = np.array([shared + [2], shared[::-1] + [3]])
            model = rest_model(flat, faces, mapped, [2, 3, 0, 1])
            materials = {"A": {"D": 8.0e-6}, "B": {"D": 4.0e-6}} if override else {}
            materials.setdefault("B", {})["kappa_y"] = 20.0
            cfg = {
                "nedo_names": ["A", "B"],
                "mi": {"D": D},
                "bend_fric2": {"kappa_per_m": 40.0},
                "fabric_pieces": materials,
            }
            apply_fabric(model, {"flat": flat}, faces, np.repeat([0, 1], 3), cfg)
            np.testing.assert_allclose(model.hinge_heights, mm * 0.001 * np.sqrt(0.75), rtol=2.0e-6)
            self.assertAlmostEqual(model.hinge_kappa_y[0], 30.0, places=4)
            return float(model.hinge_edge_ke[0] * model.hinge_length[0])

        self.assertAlmostEqual(hinge(6, 6.0e-6), 4.5e-5 * 0.006, places=12)
        self.assertGreater(hinge(6, 8.0e-6), hinge(6, 2.0e-6))
        self.assertAlmostEqual(hinge(3, 6.0e-6), hinge(12, 6.0e-6), places=12)
        self.assertAlmostEqual(hinge(6, 2.0e-6, True), hinge(6, 8.0e-6, True, True), places=12)

    def test_band_capsule(self):
        tris = np.array(
            [
                [[0, 0], [10, 0], [0, 10]],
                [[10.5, -5], [10.5, 5], [20, 0]],
                [[-5, -10], [15, -10], [5, 30]],
                [[12.1, -5], [12.1, 5], [20, 0]],
            ],
            float,
        )
        line = [[0, 0], [0, 0], [10, 0]]
        idx, t = band_faces(tris.mean(axis=1), line, 2.0, triangles=tris)
        np.testing.assert_array_equal(idx, [0, 1, 2])
        np.testing.assert_array_equal(t, [[1.0, 0.0]] * 3)
        edges = np.array([[[2, -10], [2, 30]], [[7, 3], [7, 30]]], float)
        idx, _ = band_faces(edges.mean(axis=1), line, 2.0, triangles=edges)
        np.testing.assert_array_equal(idx, [0])
        idx, _ = band_faces(tris.mean(axis=1), line, 2.0)
        self.assertEqual(len(idx), 0)

    def test_elastic_activation_restores_direction_and_exact_length(self):
        flat = np.array([[0.0, 0], [10, 0], [0, 10]])
        faces = np.array([[0, 1, 2]])
        model = rest_model(2.0 * flat, faces)
        cfg = {
            "nedo_names": ["A"],
            "elastic": [{"piece": "A", "ratio": 0.30, "dir": [1.0, 0.0], "ke_scale": 0.6}],
        }
        e = Elasticity(cfg, {"flat": flat}, faces, np.zeros(3, "i"), model)
        self.assertEqual(e.duration, 30)
        goal, weights = e._ramps[0][2]
        np.testing.assert_allclose(np.linalg.inv(goal[0]), np.diag([0.003, 0.020]), rtol=1.0e-6)
        e.params({})
        e.params({"A": 0.30})
        self.assertEqual(e.whole["A"]["dir"], [1.0, 0.0])
        self.assertEqual(e.whole["A"]["ke_scale"], 0.6)
        np.testing.assert_allclose(e._ramps[0][2][0], goal)
        np.testing.assert_allclose(e._ramps[0][2][1], weights)

    def test_gather_shares_anchor_arc(self):
        flat = np.array([[0.0, 0], [6, 0], [12, 0], [0, 6], [0, 50], [6, 50], [0, 56]])
        faces = np.array([[0, 1, 3], [3, 1, 2], [4, 5, 6]])
        pairs = np.array([[0, 4], [1, 4], [2, 5]])
        x = np.pad(flat, ((0, 0), (0, 1)))
        m = close_seams(0.001 * x, faces, pairs)
        indices, weights = point_stitches({"Xinit": x, "flat": flat, "E_st": pairs}, faces, m)
        np.testing.assert_array_equal(indices[:, :2], pairs)
        np.testing.assert_array_equal(indices[:, 1], indices[:, 2])
        # The total is (12 + 6) / 2 mm divided by the 6 mm reference.
        np.testing.assert_allclose(-weights, [0.375, 0.625, 0.5])
        self.assertAlmostEqual(float(-weights.sum()), 1.5)


if __name__ == "__main__":
    unittest.main()

# SPDX-License-Identifier: GPL-3.0-or-later
"""Compile physical fabric inputs into the calibrated NeDO preview ranges.

Use the poplin preset as a fixed reference. A change of garment defaults must
never change an independently specified fabric. Shape, area and mass are in SI.
"""

import numpy as np


def _gain(value, reference):
    # Monotone, unity at the reference, asymptotes 0.7 / 1.9. Physical values
    # span several orders of magnitude outside the learned optimizer's range.
    return 0.7 + 1.2 * value / (value + 3.0 * reference)


def _grain_basis(model, flat, faces, anisotropic):
    """Align F's first column with paper +X without changing rest lengths.

    Dm is the selected paper or draped metric in a local triangle frame.
    Map paper X through Dm @ inv(paper), then normalize. Adjugates suffice
    because the sign of either fibre is immaterial to the energy.
    """
    if flat is None:
        raise ValueError("经纬和剪切模拟需要二维纸样坐标。")
    uv = np.asarray(flat, dtype=float)
    if uv.ndim != 2 or uv.shape[1] != 2 or len(uv) <= faces.max() or not np.isfinite(uv).all():
        raise ValueError("面料的纸样坐标无效。")
    ids = np.flatnonzero(anisotropic)
    chart = uv[faces[ids]]
    p, q = (chart[:, 1:] - chart[:, :1]).transpose(1, 0, 2)
    dm = model.dm_inverse[ids].astype(float)
    a, b, c, d = dm.reshape(-1, 4).T
    x = d * q[:, 1] + b * p[:, 1]
    y = -c * q[:, 1] - a * p[:, 1]
    length = np.hypot(x, y)
    if (np.abs(p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]) < 1.0e-8).any() or (length < 1.0e-12).any():
        raise ValueError("面料经纬方向无法确定，请检查退化三角形。")
    u = np.column_stack((x / length, y / length))
    basis = np.stack((u, u[:, ::-1] * [-1.0, 1.0]), axis=2)
    model.dm_inverse[ids] = dm @ basis


def _hinges(model, bending, yield_curvature):
    """Effective hinge compliance from the two incident half-strips."""
    pair = model.hinge_faces
    if not len(pair):
        model.hinge_heights = np.empty((0, 2), "f")
        model.hinge_kappa_y = np.empty(0, "f")
        return
    # Each gradient of a barycentric coordinate has norm 1 / altitude.
    # Use the corresponding *face* metric, including paper-rest and anchors,
    # before the temporary weld erased the individual chart coordinates.
    opposite = model.bending_indices[:, :2]
    local = np.argmax(model.faces[pair] == opposite[:, :, None], axis=2)
    inv = model.dm_inverse
    gradients = np.concatenate((-inv.sum(axis=1, keepdims=True), inv), axis=1)
    reciprocal = np.linalg.norm(gradients[pair, local], axis=2)
    heights = 1.0 / np.maximum(reciprocal, 1.0e-8)
    model.hinge_heights = heights.astype("f")
    model.hinge_kappa_y = np.average(yield_curvature[pair], weights=heights, axis=1).astype("f")
    # The reference length on a sewn edge may differ on either side.
    length = (2.0 * model.face_area[pair] * reciprocal).mean(axis=1)
    model.hinge_length[:] = length
    # For poplin on equilateral triangles of side 6 mm this recovers the
    # original preview coefficient. Limit curvature amplification on slivers.
    reference_height = 0.006 * np.sqrt(3.0) / 2.0
    h = np.maximum(heights, np.maximum(0.001, length[:, None] / 8.0))
    compliance = np.sum(h / bending[pair], axis=1)
    model.hinge_edge_ke = (4.5e-5 * 2.0 * reference_height / compliance).astype("f")


def apply_fabric(model, scene, faces, part, cfg):
    """Assign mass, independently calibrated membrane and hinge coefficients."""
    overrides = cfg.get("fabric_pieces") or {}
    fabrics = [overrides.get(name, {}) for name in cfg["nedo_names"]]

    def field(key, default, *, zero=False):
        value = np.asarray([float(f.get(key, default)) for f in fabrics])
        if not np.isfinite(value).all() or (value < 0 if zero else value <= 0).any():
            raise ValueError(f"面料参数 {key} 无效。")
        return value

    rho = field("rho", cfg.get("density", 0.1)).clip(0.05, 0.35)
    D = field("D", (cfg.get("mi") or {}).get("D", 6.0e-6))
    kappa = field("kappa_y", (cfg.get("bend_fric2") or {}).get("kappa_per_m", 0.0), zero=True)
    warp = field("ku", cfg.get("tri_ke", 3000.0))
    weft = field("kv", cfg.get("tri_ka", 3000.0))
    shear = field("ks", cfg.get("tri_ks", 29.0))
    owner = part[faces[:, 0]]
    # Lump rho_f A_f / 3 from each incident face, including both charts of a
    # welded seam. Density is reconstructed for the native area*density ABI.
    mass = np.bincount(
        model.faces.ravel(),
        minlength=len(model.vertex_area),
        weights=np.repeat(model.face_area * rho[owner] / 3.0, 3),
    )
    density = np.full(len(mass), 0.1, "f")
    np.divide(mass, model.vertex_area, out=density, where=(mass > 0) & (model.vertex_area > 0))
    model.vertex_density = density
    _hinges(model, _gain(D, 6.0e-6)[owner], kappa[owner])

    scales = np.column_stack((_gain(warp, 3000.0), _gain(weft, 3000.0), _gain(shear, 29.0))).astype(
        "f"
    )
    model.cloth_face_mat = None
    if not np.all(scales == 1.0):
        anisotropic = np.ptp(scales, axis=1)[owner] > 0.0
        if anisotropic.any():
            _grain_basis(model, scene.get("flat"), faces, anisotropic)
        # The negative first entry selects the orthotropic branch of the v4
        # kernel. The original hybrid format has non-negative shear modulus.
        scales[:, 0] *= -1.0
        model.cloth_face_mat = scales[owner]

"""Physical material coefficient helpers for the native C99/OpenCL NeDO solver."""
from __future__ import annotations


def stretching_coefficients(tri_ke: float, tri_ka: float) -> tuple[float, float]:
    bulk = float(tri_ka + tri_ke)
    slope = (bulk * (1e-10 - 1.0) - float(tri_ke)) / 2e-10
    return bulk, slope


def lame_parameters(young_modulus: float, poisson_ratio: float, lame_shift: bool = True) -> tuple[float, float]:
    e = float(young_modulus)
    nu = max(0.0, min(float(poisson_ratio), 0.495))
    mu = e / (2.0 * (1.0 + nu))
    lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    return mu, (lam + mu if lame_shift else lam)

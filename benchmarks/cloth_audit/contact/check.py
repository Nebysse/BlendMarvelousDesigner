# SPDX-License-Identifier: GPL-3.0-or-later
"""CPU-only arithmetic witnesses for selected cd85587 kernel branches.

No runtime simulation, Blender, GPU, or scene files are involved. SI units.
This is intentionally a scalar reduction of the indicated expressions.
"""

import json
import math


def seam_commit():
    # nedo_ocl_kernels.h:178-217, equal masses, distinct single-stitch mates.
    # The third panel covers the line of travel at x=0. No nearby avatar.
    dt = 1 / 120
    x0, mate = -0.0005, 0.0145
    delta = mate - x0
    assert delta > 0.32 * dt
    dx = 0.5 * min(1, 0.32 * dt / abs(delta)) * delta
    assert x0 < 0 < x0 + dx
    return {
        "start_mm": x0 * 1000,
        "end_mm": (x0 + dx) * 1000,
        "travel_mm": dx * 1000,
        "plane_hit_fraction": -x0 / dx,
    }


def shared_motion():
    # Two non-adjacent, parallel edges with coincident projections, opposite
    # supporting planes. Both translate identically, keeping positive gap.
    # nedo_ocl_kernels.h:1660-1666,1742-1748,1921-1944,1958-1959.
    gap, eps = 1.9e-6, 1e-6
    tangent, normal = 0.0005, 1e-7
    pad_min = 24 * eps / 0.94 + 1e-5
    assert 0 < gap < 2 * eps and gap < 2 * pad_min
    s0 = gap * 0.5 - eps
    assert s0 < 0
    fractions = [float(s0 + sign * normal >= s0) for sign in (1, -1)]
    assert fractions == [1.0, 0.0]
    return {
        "gap_um": gap * 1e6,
        "translation_normal_um": normal * 1e6,
        "translation_tangent_mm": tangent * 1e3,
        "fractions": fractions,
        "per_side_tangent_mm": [tangent * 1e3 * f for f in fractions],
    }


def ordinary_gap():
    # Same geometry under pure translation at the current 0.25 mm contact
    # radius. Swept AABBs overlap because each advances 0.5 mm normally.
    # Upper edge moves away from the plane, lower moves towards it.
    gap, eps, gamma = 0.00025, 1e-6, 0.85
    normal = tangent = 0.0005
    assert gap < normal and gap >= 2 * eps
    assert math.hypot(normal, tangent) < gamma * 0.0019 * 0.5
    lo = max(0.05, eps / gap)
    ratio = min(1 - lo, max(lo, normal / (normal + 0.0)))
    s0 = ratio * gap - eps
    s1 = s0 - normal
    assert s0 > 0 > s1
    t = gamma * s0 / (s0 - s1)
    assert math.isclose(t, 0.40205)
    return {
        "gap_mm": gap * 1000,
        "common_normal_mm": normal * 1000,
        "common_tangent_mm": tangent * 1000,
        "fractions": [1, t],
        "relative_tangent_error_mm": (1 - t) * tangent * 1000,
        "gap_after_this_clip_mm": (gap + (1 - t) * normal) * 1000,
    }


def body_stabilize():
    # nedo_ocl_kernels.h:218-231,244-262,344-345. Stationary flat body,
    # no other forces, valid normal, stabilize on, j < 0, not pinned.
    v0 = proposal = 0.01
    radius, gap = 0.002, 0.0025
    assert radius < gap < 1.5 * radius
    assert max(proposal**2, v0**2) < 0.0016
    turn = 1 - proposal * v0 / math.sqrt(proposal**2 * v0**2)
    before_quiet = proposal * (1 - (0.075 + 0.26 * turn))
    assert before_quiet**2 < 0.0008
    after = before_quiet * (1 - 0.60)
    assert math.isclose(after, 0.0037)
    return {
        "gap_mm": gap * 1000,
        "contact_radius_mm": radius * 1000,
        "proposed_mm_s": proposal * 1000,
        "implied_by_position_mm_s": before_quiet * 1000,
        "stored_velocity_mm_s": after * 1000,
    }


if __name__ == "__main__":
    result = {
        "scope": "cd85587 scalar branch witnesses only, no actual GPU run",
        "post_dat_seam": seam_commit(),
        "dat_tiny_gap": shared_motion(),
        "dat_contact_radius": ordinary_gap(),
        "near_body_quiet": body_stabilize(),
    }
    out = json.dumps(result, indent=2) + "\n"

    print(out)

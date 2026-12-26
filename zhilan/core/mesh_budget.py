# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared, Blender-independent triangulated mesh budgets (millimetres)."""
import math
import numpy as np
from . import spec as S

MIN_MM, MAX_MM = 2.0, 30.0
MIN_FACES, MAX_FACES = 4, 100_000


def _area(ring):
    p = np.asarray(ring, float)
    # Translation invariance even for pieces placed far away in the drafting view.
    p = p - p[0]
    q = np.roll(p, -1, axis=0)
    return abs(float(np.sum(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]))) / 2


def metrics(piece, outline=None):
    o = outline or S.Outline(piece)
    holes = [r for _, r in S.holes(piece)]
    area = max(0.0, _area(o.B) - sum(_area(r) for r in holes))
    perimeter = o.L + sum(S.polyline_len(np.vstack([r, r[0]])) for r in holes)
    return area, perimeter


def estimate(area, perimeter, mm):
    """A cheap equilateral-grid estimate, not a hard maximum."""
    return max(2, round(4 * area / (math.sqrt(3) * mm**2)), math.ceil(perimeter / mm) - 2)


def validate_setting(setting):
    """Canonical JSON setting; reject ambiguous/unknown fields before changing anything."""
    if not isinstance(setting, dict):
        raise ValueError("Mesh setting must be an object")
    mode = setting.get("mode")
    if mode == "inherit" and set(setting) == {"mode"}:
        return mode, None
    if mode == "distance" and set(setting) == {"mode", "mm"}:
        mm = setting["mm"]
        if type(mm) in (float, int) and math.isfinite(mm) and MIN_MM <= mm <= MAX_MM:
            return mode, round(float(mm), 3)
    if mode == "faces" and set(setting) == {"mode", "faces"}:
        faces = setting["faces"]
        if type(faces) is int and MIN_FACES <= faces <= MAX_FACES:
            return mode, faces
    raise ValueError("Use inherit, distance (2–30 mm), or faces (4–100000 triangles)")


def apply_setting(piece, setting):
    mode, value = validate_setting(setting)
    piece.pop("mesh_mm", None)
    piece.pop("mesh_target_faces", None)
    if mode == "distance":
        piece["mesh_mm"] = value
    if mode == "faces":
        piece["mesh_target_faces"] = value


def setting_for(piece):
    if piece.get("mesh_target_faces") is not None:
        return {"mode": "faces", "faces": piece["mesh_target_faces"]}
    if piece.get("mesh_mm"):
        return {"mode": "distance", "mm": float(piece["mesh_mm"])}
    return {"mode": "inherit"}


def distance_for(piece, default_mm, stats=None):
    setting = setting_for(piece)
    if setting["mode"] != "faces":
        return float(setting.get("mm", default_mm))
    target = setting["faces"]
    # Invalid hand-edited specs must not create gigantic meshes.
    validate_setting(setting)
    area, perimeter = stats if stats is not None else metrics(piece)
    rough = max(math.sqrt(4 * area / (math.sqrt(3) * target)), perimeter / (target + 2))
    return round(min(MAX_MM, max(MIN_MM, rough)), 3)


def effective_distances(spec, default_mm, outlines=None):
    pieces = [p for p in spec["pieces"] if p.get("enabled", True)]
    distances = {p["name"]: distance_for(
        p, default_mm, metrics(p, outlines[p["name"]]) if outlines is not None and
        p.get("mesh_target_faces") is not None else None) for p in pieces}
    for a, b in S.twins(spec):
        if a in distances and b in distances:
            distances[a] = distances[b] = min(distances[a], distances[b])
    return distances


def summary(spec, default_mm, outlines=None):
    effective = effective_distances(spec, default_mm, outlines)
    finer_neighbors = {n: set() for n in effective}
    for seam in spec["seams"]:
        a, b = seam["a"]["piece"], seam["b"]["piece"]
        if a in effective and b in effective:
            if effective[a] < effective[b] - 1e-6:
                finer_neighbors[b].add(a)
            if effective[b] < effective[a] - 1e-6:
                finer_neighbors[a].add(b)
    out = []
    for p in spec["pieces"]:
        name = p["name"]
        area, perimeter = metrics(p, outlines[name] if outlines is not None else None)
        requested = distance_for(p, default_mm, (area, perimeter))
        h = effective.get(name)
        out.append({
            "piece": name, "label": p.get("label") or name, "state": S.piece_state(p),
            "setting": setting_for(p), "requested_mm": requested, "effective_mm": h,
            "area_mm2": round(area, 2),
            "estimated_faces": estimate(area, perimeter, h) if h is not None else 0,
            "mirror_limited": h is not None and h < requested - 1e-6,
            "finer_sewn_neighbors": sorted(finer_neighbors.get(name, ())),
        })
    return out


def plan(spec, updates):
    """Validate a whole batch first; then return a detached spec. Names are exact IDs."""
    import copy
    if not isinstance(updates, list) or not updates:
        raise ValueError("updates must be a nonempty array")
    pieces = S.piece_index(spec)
    seen = set()
    for entry in updates:
        if not isinstance(entry, dict) or set(entry) != {"piece", "mesh"}:
            raise ValueError("Each update requires exactly piece and mesh")
        name = entry["piece"]
        if not isinstance(name, str) or name not in pieces or name in seen:
            raise ValueError(f"Unknown or repeated piece: {name!r}")
        validate_setting(entry["mesh"])
        seen.add(name)
    result = copy.deepcopy(spec)
    pieces = S.piece_index(result)
    for item in updates:
        apply_setting(pieces[item["piece"]], item["mesh"])
    return result

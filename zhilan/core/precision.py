# SPDX-License-Identifier: GPL-3.0-or-later
"""Dimensioned 2D pattern pieces, arc-length splits and tangent angles. All distances are mm."""
import math
from bisect import bisect_left

import numpy as np

from . import draft as D
from . import spec as S

MAX_PARTS = 256


def add_shape(spec, kind, center, width, height, *, top_width=None, offset=0.0, name="", fabric=""):
    """Add a CCW piece and return its unique name. Dimensions are full widths and heights.

    For a trapezoid, center is halfway between the midpoints of the bases. Width is
    the lower base. Positive offset shifts the upper base to the right of the lower.
    """
    names = {"RECT": "矩形", "TRAPEZOID": "梯形", "ELLIPSE": "椭圆"}
    if kind not in names:
        raise ValueError("请选择矩形、梯形或椭圆。")
    name = name.strip() or names[kind]
    if kind == "TRAPEZOID" and top_width is None:
        raise ValueError("请输入梯形上底长度。")
    if kind != "TRAPEZOID":
        top_width, offset = width, 0.0
    x, y = center
    if not all(math.isfinite(v) for v in (x, y, width, top_width, height, offset)):
        raise ValueError("裁片位置和尺寸必须为有限数值。")
    # Blender stores UI fields as floats. Compare in the pattern's 0.0001 mm grid.
    width, top_width, height = (round(float(v), 4) for v in (width, top_width, height))
    if min(width, height, top_width) < D.MIN_EDGE:
        raise ValueError(f"裁片尺寸不能小于 {D.MIN_EDGE:g} mm。")
    if kind == "ELLIPSE":
        # A small ellipse can have valid diameters but unmeshable quarter-arcs.
        staged = dict(spec, pieces=list(spec["pieces"]))
        nm = D.add_ellipse(staged, center, width / 2, height / 2, name, fabric)
        ellipse = staged["pieces"][-1]
        if min(S.polyline_len(e["pts"]) for e in ellipse["edges"]) < D.MIN_EDGE:
            raise ValueError(f"椭圆每段圆弧至少需要 {D.MIN_EDGE:g} mm。")
        spec["pieces"].append(ellipse)
        return nm
    bottom, top = y - height / 2, y + height / 2
    bx, tx = x - offset / 2, x + offset / 2
    return D.add_polygon(spec, [(bx - width / 2, bottom), (bx + width / 2, bottom),
                                (tx + top_width / 2, top), (tx - top_width / 2, top)], name, fabric)


def _edge(spec, name, eid):
    try:
        pc = D.piece(spec, name)
        index = D.edge_index(pc, eid)
    except StopIteration:
        raise ValueError("找不到所选轮廓边，请重新选择。") from None
    edge = pc["edges"][index]
    length = S.polyline_len(edge["pts"])
    if not math.isfinite(length) or length <= 0:
        raise ValueError("所选轮廓边长度无效。")
    return pc, index, edge, length


def edit_curve(spec, name, eid, mode, *, rise=0.0, start=(0, 0), end=(0, 0)):
    """Modify one cubic on an independent edit snapshot. Offsets are relative to each endpoint."""
    pc, _, edge, _ = _edge(spec, name, eid)
    if mode == 'STRAIGHT':
        return D.make_straight(spec, name, eid)
    if mode == 'FIT':
        return D.make_curve(spec, name, eid)[0]
    a, b = np.asarray(edge["pts"], float)[[0, -1]]
    if mode == 'BEND':
        # A cubic with both handles at the same height reaches 3/4 of
        # that height at t=1/2. Positive rise always points out of the piece.
        chord = b - a
        length = np.linalg.norm(chord)
        if length < 1e-6:
            raise ValueError("两个端点重合，请先分点。")
        normal = np.array([chord[1], -chord[0]]) / length
        normal *= np.sign(D.signed_area(S.Outline(pc).B))
        offset = normal * (4 * rise / 3)
        start, end = chord / 3 + offset, -chord / 3 + offset
    elif mode != 'HANDLES':
        raise ValueError("请选择曲线编辑方式。")
    handles = np.array([a + start, b + end])
    if not np.isfinite(handles).all():
        raise ValueError("控制柄坐标必须为有限数值。")
    changed = set()
    if not edge.get('ctrl'):
        changed.update(D.make_curve(spec, name, eid)[0])
    for i, pos in enumerate(handles):
        changed.update(D.set_handle(spec, name, eid, i, pos))
    return sorted(changed)


def _fractions(length, parts, distance, reverse):
    if (parts is None) == (distance is None):
        raise ValueError("请选择等分段数或固定间距中的一种。")
    if parts is not None:
        if not 2 <= parts <= MAX_PARTS or int(parts) != parts:
            raise ValueError(f"等分段数必须是 2 到 {MAX_PARTS} 之间的整数。")
        return [i / parts for i in range(1, int(parts))]
    distance = round(float(distance), 4)
    if not math.isfinite(distance) or not D.MIN_EDGE <= distance < length:
        raise ValueError(f"间距须至少为 {D.MIN_EDGE:g} mm 且小于边长。")
    # Exact multiples can come back slightly short from a Blender float field.
    # Snap the entire grid, not just the end, so its mirror still coincides.
    nearest = round(length / distance)
    exact = math.isclose(nearest * distance, length, rel_tol=1e-7, abs_tol=1e-4)
    count = nearest if exact else math.ceil(length / distance)
    if not 2 <= count <= MAX_PARTS:
        raise ValueError(f"请调整间距，使分段数在 2 到 {MAX_PARTS} 之间。")
    if exact:
        return [i / count for i in range(1, count)]
    cuts = [i * distance / length for i in range(1, count)]
    return [1.0 - u for u in reversed(cuts)] if reverse else cuts


def split_outline(spec, name, eid, *, parts=None, distance=None, reverse=False):
    """Split one outline edge atomically, returning new edge IDs grouped by piece.

    Distance starts from the first point unless reverse is true. A shorter final
    segment is retained. Symmetric editing also adds the reflected stations.
    """
    _, k, _, length = _edge(spec, name, eid)
    cuts = _fractions(length, parts, distance, reverse)
    # Plan all stations in the original edge frames. Repeated interactive split_edge
    # would snap near-axis stations and renumber the mirrored edge during the edit.
    staged = D.edit_copy(spec, [name])
    pc = D.piece(staged, name)
    jobs = {(name, eid): list(cuts)}

    def reflect(target, corner_map, index, stations):
        if not corner_map:
            raise ValueError("无法匹配镜像裁片的角点，请先检查对称关系。")
        partner = D.piece(staged, target)
        j, backwards = D._twin_edge(pc, partner, corner_map, index)
        if j is None:
            raise ValueError("无法匹配镜像轮廓边。")
        key = (target, partner["edges"][j]["id"])
        jobs.setdefault(key, []).extend((1 - u if backwards else u) for u in stations)

    if pc.get("mirror_edit"):
        reflect(name, D.symmetric_edit(pc), k, cuts)
    twin, cmap, _ = D.twin_corner_map(staged, name)
    if twin:
        for (_, edge_id), stations in list(jobs.items()):
            reflect(twin, cmap, D.edge_index(pc, edge_id), stations)

    made = {}
    for (owner, edge_id), stations in jobs.items():
        target, index, _, size = _edge(staged, owner, edge_id)
        stations = sorted({round(u, 12) for u in stations})
        if len(stations) >= MAX_PARTS:
            raise ValueError(f"镜像后的分段数不能超过 {MAX_PARTS}。")
        bounds = [0.0, *stations, 1.0]
        if min(np.diff(bounds)) * size < D.MIN_EDGE - 1e-7:
            raise ValueError(f"分割后有边短于 {D.MIN_EDGE:g} mm，请调整分段数或间距。")
        # Same primitive as draft.split_edge. This also remaps seam spans, notches,
        # measurements, elastic edges, attachments and whole-edge zipper chains.
        refs = [(t, put) for get, put in D.point_refs(staged, owner)
                for source, t in [get()] if source == edge_id]
        new = D._split_at(staged, target, edge_id, stations)
        spans = target["edges"][index:index + len(new) + 1]
        if min(S.polyline_len(e["pts"]) for e in spans) < D.MIN_EDGE - 1e-7:
            raise ValueError(f"分割后的曲线段短于 {D.MIN_EDGE:g} mm。")
        # Each single cut stores fractions to six decimals. Recompute from the
        # original station once, avoiding cumulative drift after many cuts.
        for t, put in refs:
            j = bisect_left(stations, t)
            put(spans[j]["id"], (t - bounds[j]) / (bounds[j + 1] - bounds[j]))
        made.setdefault(owner, []).extend(new.values())
    spec.update(staged)
    return made


def _ray(edge, end):
    """Tangent pointing into the edge from endpoint 0 or -1, skipping zero handles."""
    pts = edge["pts"]
    if edge.get("ctrl"):
        pts = [pts[0], *edge["ctrl"], pts[-1]]
    origin = np.asarray(pts[end], float)
    for point in (reversed(pts) if end else pts):
        v = point - origin
        if np.dot(v, v) > 1e-18:
            return v
    raise ValueError("无法确定所选边的切线方向。")


def edge_angle(spec, name_a, eid_a, name_b, eid_b):
    """Return (degrees, adjacent). Adjacent edges use the piece's interior angle.

    Otherwise measure the unsigned angle between the two inward tangent rays
    at the closest pair of endpoints, breaking distance ties by coordinates.
    """
    pa, i, a, _ = _edge(spec, name_a, eid_a)
    pb, j, b, _ = _edge(spec, name_b, eid_b)
    if pa is pb and i == j:
        raise ValueError("请选择两条不同的轮廓边。")
    n = len(pa["edges"])
    adjacent = pa is pb and ((i + 1) % n == j or (j + 1) % n == i)
    if adjacent:
        prev, nxt = (a, b) if (i + 1) % n == j else (b, a)
        u, v = _ray(nxt, 0), _ray(prev, -1)
        if D.signed_area(S.Outline(pa).B) < 0:
            u, v = v, u
    else:
        def distance_key(pair):
            p, q = (tuple(edge["pts"][end]) for edge, end in zip((a, b), pair))
            return math.dist(p, q), min(p, q), max(p, q)

        ea, eb = min(((x, y) for x in (0, -1) for y in (0, -1)), key=distance_key)
        u, v = _ray(a, ea), _ray(b, eb)
    angle = math.degrees(math.atan2(u[0] * v[1] - u[1] * v[0], np.dot(u, v)))
    return (angle % 360 if adjacent else abs(angle)), adjacent

# SPDX-License-Identifier: GPL-3.0-or-later
"""Uniform seam allowances in pattern coordinates (mm), independent of Blender."""
import math

import numpy as np

from . import draft, extend


_EPS = 1e-7  # mm, well below the 0.0001 mm precision of stored vertices


def _outline(piece):
    try:
        edges = [np.asarray(edge['pts'], float) for edge in piece['edges']]
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("纸样轮廓缺少有效的二维坐标") from exc
    if not edges or any(e.ndim != 2 or e.shape[1] != 2 or len(e) < 2
                        or not np.isfinite(e).all() for e in edges):
        raise ValueError("纸样轮廓需要有效的二维边线")
    if any(np.linalg.norm(e[-1] - edges[(i + 1) % len(edges)][0]) > _EPS
           for i, e in enumerate(edges)):
        raise ValueError("纸样轮廓未闭合，请连接相邻边的端点")

    # Same mm samples as spec.Outline.B, including the chords of curved edges.
    p = np.vstack([e[:-1] for e in edges])
    p = p[np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1) > _EPS]
    if len(p) < 3:
        raise ValueError("纸样轮廓需要至少三个不同的点")
    d = np.roll(p, -1, axis=0) - p
    d /= np.linalg.norm(d, axis=1)[:, None]
    p = p[np.linalg.norm(d - np.roll(d, 1, axis=0), axis=1) > 1e-12]
    if len(p) < 3:
        raise ValueError("纸样轮廓需要至少三个不共线的点")
    return p


def _offset(p, width):
    area = draft.signed_area(p)
    if abs(area) < _EPS ** 2:
        raise ValueError("纸样轮廓面积过小")
    t = np.roll(p, -1, axis=0) - p
    t /= np.linalg.norm(t, axis=1)[:, None]
    n = np.sign(area) * np.column_stack((t[:, 1], -t[:, 0]))
    prev = np.roll(n, 1, axis=0)
    bisector = prev + n
    length = np.linalg.norm(bisector, axis=1)
    if np.any(length < 1e-10):
        raise ValueError("纸样轮廓存在折返的边，无法生成缝份")

    # A convex ring expanded outwards cannot fold or collide. Check total
    # turning too, since a self-crossing star can turn the same way throughout.
    turn = -(prev * t).sum(axis=1)
    convex = np.all(turn >= 0) and math.isclose(
        np.arctan2(turn, (prev * n).sum(axis=1)).sum(), math.tau)
    if not convex and not extend._simple(p):
        raise ValueError("纸样轮廓自交或重叠，请先修复纸样")

    # Adjacent parallel lines intersect on the bisector. At a sharp outer
    # tip clip both lines at radius 2w without reducing either side's width.
    incoming = p + bisector * (2 * width / length**2)[:, None]
    outgoing = incoming.copy()
    sharp = (length < 1) & (turn > 0)
    incoming[sharp] = p[sharp] + width * (prev[sharp] + math.sqrt(3) * np.roll(t, 1, axis=0)[sharp])
    outgoing[sharp] = p[sharp] + width * (n[sharp] - math.sqrt(3) * t[sharp])

    span = np.roll(incoming, -1, axis=0) - outgoing
    if np.any((span * t).sum(axis=1) <= _EPS):
        raise ValueError("缝份过宽，凹角或短边发生折返，请减小宽度")
    q = np.stack((incoming, outgoing), axis=1).reshape(-1, 2)
    q = q[np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1) > _EPS]
    if not convex:
        if not extend._simple(q) or extend._crosses_boundary(np.vstack((q, q[0])), p):
            raise ValueError("缝份线自交或穿过纸样轮廓，请减小宽度")
        # For disjoint segments the minimum distance is attained at an
        # endpoint of one of them. Check both directions, including tips.
        inside, gap = extend._where(p, q)
        if not inside.all() or min(gap.min(), extend._where(q, p)[1].min()) < width - _EPS:
            raise ValueError("缝份线未完整包围纸样或局部宽度不足，请调整轮廓或减小宽度")
    return q


def contour(piece, width_mm):
    """Return a new (N, 2) float array, same winding and no repeated endpoint.

    Offsets only the outer sewing line. Reject folds and topology changes rather
    than silently dropping parts of the allowance. Input data is never modified.
    """
    try:
        width = float(width_mm)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("缝份宽度必须是正数（毫米）") from exc
    if not math.isfinite(width) or width <= _EPS:
        raise ValueError("缝份宽度必须是有效的正数（毫米）")
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        try:
            p = _outline(piece)
            if math.ulp(max(np.abs(p).max(), width)) > _EPS:
                raise ValueError("纸样轮廓坐标或缝份宽度超出计算精度")
            origin = p[0].copy()
            p -= origin
            return _offset(p, width) + origin
        except FloatingPointError as exc:
            raise ValueError("纸样轮廓坐标或缝份宽度超出计算范围") from exc

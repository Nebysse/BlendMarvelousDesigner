# SPDX-License-Identifier: GPL-3.0-or-later
"""Inspect open stitch segments for sheets trapped between their endpoints."""

import numpy as np


def blocked_seams(xyz, faces, pairs, offs, names, tolerance=0.002):
    """Report one interior hit per stitch and third piece, in input order.

    Coordinates and the minimum open gap are metres. The indices in the
    report refer to the original, unmerged garment. A coplanar segment or
    a point resting on either endpoint does not establish a crossing.
    This is a static diagnostic, not a continuous collision test.
    """
    x = np.asarray(xyz, dtype=np.float64)
    f = np.asarray(faces, dtype=np.intp).reshape(-1, 3)
    seams = np.asarray(pairs, dtype=np.intp).reshape(-1, 2)
    starts = np.asarray(offs, dtype=np.intp)
    if not len(seams) or not len(f):
        return []
    if (
        x.ndim != 2
        or x.shape[1] != 3
        or starts.shape != (len(names),)
        or not len(starts)
        or starts[0] != 0
        or np.any(np.diff(starts) < 0)
        or starts[-1] >= len(x)
        or min(f.min(), seams.min()) < 0
        or max(f.max(), seams.max()) >= len(x)
    ):
        raise ValueError("缝线检查的网格索引或裁片范围无效。")
    if tolerance < 0 or not np.isfinite(tolerance):
        raise ValueError("缝线间距阈值必须为非负有限数。")
    delta = x[seams[:, 1]] - x[seams[:, 0]]
    gaps = np.linalg.norm(delta, axis=1)
    active = np.flatnonzero(gaps > tolerance)
    if not len(active):
        return []

    piece = np.searchsorted(starts, np.arange(len(x)), side="right") - 1
    owners = piece[f[:, 0]]
    single = (owners == piece[f[:, 1]]) & (owners == piece[f[:, 2]])
    tri = x[f]
    # Keep axis arrays contiguous for repeated box rejection. Only the few
    # triangles touching a segment box enter the exact intersection test.
    lower = np.ascontiguousarray(tri.min(axis=1).T)
    upper = np.ascontiguousarray(tri.max(axis=1).T)
    result = []
    for i in active:
        a, b = seams[i]
        pa, pb = piece[a], piece[b]
        lo, hi = np.minimum(x[a], x[b]), np.maximum(x[a], x[b])
        candidates = single & (owners != pa) & (owners != pb)
        for axis in range(3):
            candidates &= (lower[axis] <= hi[axis]) & (upper[axis] >= lo[axis])
        ids = np.flatnonzero(candidates)
        if not len(ids):
            continue

        # Double-sided Möller–Trumbore with a scale-relative parallel test.
        t0, t1, t2 = tri[ids].transpose(1, 0, 2)
        e1, e2 = t1 - t0, t2 - t0
        h = np.cross(delta[i], e2)
        det = np.einsum("ij,ij->i", e1, h)
        limit = 1.0e-12 * gaps[i] * np.linalg.norm(np.cross(e1, e2), axis=1)
        valid = np.abs(det) > limit
        inv = np.divide(1.0, det, out=np.zeros_like(det), where=valid)
        rel = x[a] - t0
        q = np.cross(rel, e1)
        u = inv * np.einsum("ij,ij->i", rel, h)
        v = inv * (q @ delta[i])
        t = inv * np.einsum("ij,ij->i", e2, q)
        valid &= (u >= -1.0e-9) & (v >= -1.0e-9) & (u + v <= 1.0 + 1.0e-9)
        valid &= (t > 1.0e-6) & (t < 1.0 - 1.0e-6)
        seen = set()
        for j in np.flatnonzero(valid):
            blocker = owners[ids[j]]
            if blocker in seen:
                continue
            seen.add(blocker)
            result.append(
                {
                    "seam": int(i),
                    "piece_a": str(names[pa]),
                    "piece_b": str(names[pb]),
                    "blocker": str(names[blocker]),
                    "gap_mm": float(gaps[i] * 1000.0),
                    "face": int(ids[j]),
                    "fraction": float(t[j]),
                }
            )
    return result

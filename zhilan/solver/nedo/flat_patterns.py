# SPDX-License-Identifier: GPL-3.0-or-later
"""Validate an unfolded sewing job, in mm. No Blender, solver or file I/O.

Each placement has three ROWS U, V, T. A paper point (u, v) starts at
u * U + v * V + T. U and V are unit, perpendicular vectors in 3D.
Offsets are the first vertex of each piece, without a terminal sentinel.
"""
import numpy as np


def _points(value, width, key):
    a = np.asarray(value)
    if a.ndim != 2 or a.shape[1] != width or not len(a) or a.dtype.kind not in 'iuf':
        raise ValueError(f'{key} 必须是非空的 N×{width} 实数坐标，单位为毫米')
    a = np.asarray(a, dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError(f'{key} 含非有限坐标')
    return a


def _paper(flat, offs):
    p = _points(flat, 2, 'flat')
    o = np.asarray(offs)
    if (o.ndim != 1 or not o.size or o.dtype.kind not in 'iu' or o[0] != 0
            or np.any(o >= len(p)) or np.any(o[1:] <= o[:-1])):
        raise ValueError('offs 必须从 0 开始，按裁片依次递增，不含末尾总点数')
    bounds = np.append(o.astype(np.int64), len(p))
    if np.any(np.diff(bounds) < 3):
        raise ValueError('offs 划分的每片纸样至少需要三个顶点')
    for i, (start, stop) in enumerate(zip(bounds, bounds[1:])):
        d = p[start:stop] - p[start]
        r = np.sum(d*d, axis=1)
        j = r.argmax()
        area = d[j, 0]*d[:, 1] - d[j, 1]*d[:, 0]
        if not np.isfinite(area).all() or np.max(np.abs(area)) <= 1e-12*r[j]:
            raise ValueError(f'第 {i+1} 片 flat 的点重合、共线或超出有效范围')
    return p, bounds


def _precision(value, coords):
    # A float32 paper atlas can sit thousands of mm from its local origin.
    eps = np.finfo(np.float32).eps if np.asarray(value).dtype.kind == 'f' and np.asarray(value).itemsize == 4 else 0.
    return (2*eps + 32*np.finfo(float).eps) * np.max(np.abs(coords))


def _fit(flat, offs, Xinit):
    p, bounds = _paper(flat, offs)
    x = _points(Xinit, 3, 'Xinit')
    if len(x) != len(p):
        raise ValueError('Xinit 和 flat 的顶点数量不一致')
    tol = 1e-5 + _precision(flat, p) + _precision(Xinit, x)
    poses = np.empty((len(bounds)-1, 3, 3), np.float64)
    max_fit = max_plane = 0.
    identical = True
    for i, (start, stop) in enumerate(zip(bounds, bounds[1:])):
        q, y = p[start:stop], x[start:stop]
        # Center relative to a local origin before averaging large atlas coordinates.
        qc = q[0] + (q - q[0]).mean(axis=0)
        yc = y[0] + (y - y[0]).mean(axis=0)
        cov = (q-qc).T @ (y-yc)
        if not np.isfinite(cov).all():
            raise ValueError(f'第 {i+1} 片坐标超出有效范围')
        u, s, vt = np.linalg.svd(cov, full_matrices=False)
        if s[1] <= 0.:
            raise ValueError(f'第 {i+1} 片 Xinit 已退化，无法确定摆放方向')
        basis = u @ vt
        t = yc - qc @ basis
        projected = q @ basis
        # Preserve exact axis crossings lost to cancellation in T. This only
        # adjusts a single translation per piece, never individual vertices.
        rounding = 16*np.finfo(float).eps * max(1., np.abs(q).max(), np.abs(t).max())
        for axis in range(3):
            zeros = np.flatnonzero(y[:, axis] == 0.)
            if zeros.size and abs(projected[zeros[0], axis] + t[axis]) <= rounding:
                t[axis] = -projected[zeros[0], axis]
        poses[i, :2], poses[i, 2] = basis, t
        fit = projected + t
        residual = np.linalg.norm(fit-y, axis=1)
        plane = np.max(np.abs((y-t) @ np.cross(*basis)))
        if not np.isfinite(residual).all() or plane > tol:
            raise ValueError(f'第 {i+1} 片 Xinit 偏离纸样平面 {plane:.6g} mm，请使用未弯曲的平面裁片')
        if residual.max() > tol:
            raise ValueError(f'第 {i+1} 片不是刚体摆放，顶点 {start+residual.argmax()} 偏差 '
                             f'{residual.max():.6g} mm，请检查缩放、拉伸和顶点顺序')
        max_fit = max(max_fit, residual.max())
        max_plane = max(max_plane, plane)
        identical &= np.array_equal(fit.astype(np.float32), y.astype(np.float32))
    return poses, p, bounds, x, tol, float(max_fit), float(max_plane), bool(identical)


def rigid_placements(flat, offs, Xinit):
    """Recover (piece_count, 3, 3) float64 [U, V, T] or reject non-rigid starts."""
    return _fit(flat, offs, Xinit)[0]


def place_flat(flat, offs, placements):
    """Apply rigid per-piece placements to the original 2D vertices, returning N×3 mm."""
    p, bounds = _paper(flat, offs)
    poses = np.asarray(placements)
    if poses.shape != (len(bounds)-1, 3, 3) or poses.dtype.kind not in 'iuf':
        raise ValueError('placements 必须为每片提供一组 3×3 矩阵，按行存放 U、V、T')
    poses = poses.astype(np.float64, copy=False)
    if not np.isfinite(poses).all():
        raise ValueError('placements 含非有限数值')
    uv = poses[:, :2]
    if not np.allclose(uv @ uv.transpose(0, 2, 1), np.eye(2), atol=5e-7, rtol=0.):
        raise ValueError('裁片摆放必须是刚体变换，U、V 必须等长为 1 且相互垂直，不能缩放或剪切')
    out = np.empty((len(p), 3), np.float64)
    for pose, start, stop in zip(poses, bounds, bounds[1:]):
        out[start:stop] = p[start:stop] @ pose[:2] + pose[2]
    if not np.isfinite(out).all():
        raise ValueError('摆放结果超出有效范围')
    return out


def _indices(value, width, n, key):
    a = np.asarray(value)
    if key == 'E_st' and a.shape == (0,):
        return np.empty((0, 2), np.int64)
    if a.ndim != 2 or a.shape[1] != width or a.dtype.kind not in 'iu':
        raise ValueError(f'{key} 必须是 M×{width} 整数索引')
    if np.any(a < 0) or np.any(a >= n):
        raise ValueError(f'{key} 含越界顶点索引')
    ordered = np.sort(a, axis=1)
    if np.any(ordered[:, 1:] == ordered[:, :-1]):
        raise ValueError(f'{key} 中存在重复端点')
    if len(np.unique(ordered, axis=0)) != len(a):
        raise ValueError(f'{key} 中存在重复的面或缝合对')
    return a.astype(np.int64, copy=False)


def validate_flat(scene, cfg):
    """Return JSON-safe job diagnostics. Invalid geometry raises ValueError."""
    try:
        flat, offs, initial = (scene[k] for k in ('flat', 'offs', 'Xinit'))
        faces, stitches, names = scene['F'], scene['E_st'], cfg['nedo_names']
    except KeyError as exc:
        raise ValueError(f'平面纸样任务缺少字段 {exc.args[0]}') from exc
    poses, p, bounds, x, tol, fit_err, plane_err, same = _fit(flat, offs, initial)
    if (not isinstance(names, (list, tuple)) or len(names) != len(poses)
            or any(not isinstance(n, str) or not n.strip() for n in names)
            or len(set(names)) != len(names)):
        raise ValueError('nedo_names 必须与 offs 逐片对应，裁片名称不能为空或重复')
    n = len(p)
    f = _indices(faces, 3, n, 'F')
    st = _indices(stitches, 2, n, 'E_st')
    if not len(f) or not np.bincount(f.ravel(), minlength=n).all():
        raise ValueError('F 必须覆盖全部纸样顶点，不能有孤立顶点')
    part = np.repeat(np.arange(len(poses)), np.diff(bounds))
    if np.any(np.ptp(part[f], axis=1)):
        raise ValueError('F 中存在跨裁片的面，请检查 offs 及顶点顺序')
    a, b, c = p[f].transpose(1, 0, 2)
    ab, ac = b-a, c-a
    area = ab[:, 0]*ac[:, 1] - ab[:, 1]*ac[:, 0]
    if np.any(np.abs(area) <= 1e-12*np.sum(ab*ab + ac*ac, axis=1)):
        raise ValueError('F 中存在面积为零或接近零的三角形')
    face_part = part[f[:, 0]]
    ids, first = np.unique(face_part, return_index=True)
    if np.any(np.signbit(area) != np.signbit(area[first[face_part]])):
        raise ValueError('同片纸样中三角形朝向不一致，请检查面绕序或重叠')
    i, j = f.ravel(), f[:, [1, 2, 0]].ravel()
    if len(np.unique(i*n+j)) != len(i):
        raise ValueError('同一有向边被多个三角形使用，请检查非流形边或重叠面')
    # Each segment in offs must describe one connected chart.
    labels = np.arange(n)
    while True:
        lo, hi = np.minimum(labels[i], labels[j]), np.maximum(labels[i], labels[j])
        if np.array_equal(lo, hi):
            break
        np.minimum.at(labels, hi, lo)
        labels = labels[labels]
    if len(np.unique(labels)) != len(ids):
        raise ValueError('同一裁片中存在断开的网格，请检查 offs 分片')
    edge_err = float(np.abs(np.linalg.norm(p[i]-p[j], axis=1) - np.linalg.norm(x[i]-x[j], axis=1)).max())
    if edge_err > 2*tol:
        raise ValueError(f'摆放前后边长误差为 {edge_err:.6g} mm，请移除非刚体变换')
    return dict(pieces=len(poses), vertices=n, faces=len(f), stitches=len(st),
                max_rigid_error_mm=fit_err, max_plane_error_mm=plane_err,
                max_edge_error_mm=edge_err, float32_equal=same)

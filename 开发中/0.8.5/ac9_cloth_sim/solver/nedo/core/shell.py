"""Angle-weighted collision shell, shared by split stepping and viewport preview.

The OpenCL equivalent works on the same packed vertex fans in world space.
"""
import numpy as np


def vertex_fans(count, triangles, even):
    """Pack oriented (neighbor, neighbor) pairs and int4 (start, size, even, 0)."""
    corners = np.concatenate((triangles, triangles[:, [1, 2, 0]], triangles[:, [2, 0, 1]]))
    order = np.argsort(corners[:, 0], kind='stable')
    spans = np.zeros((count, 4), np.int32)
    spans[:, 1] = np.bincount(corners[:, 0], minlength=count)
    np.cumsum(spans[:-1, 1], out=spans[1:, 0])
    spans[:, 2] = even
    return spans, np.ascontiguousarray(corners[order, 1:], np.int32)


def normal_offsets(points, spans, ring, distances):
    """Offset current vertices, compensating corners without amplifying folds indefinitely."""
    centers = np.repeat(np.arange(len(points), dtype=np.int32), spans[:, 1])
    origin = points[centers]
    a, b = points[ring[:, 0]] - origin, points[ring[:, 1]] - origin
    cross = np.cross(a, b)
    length = np.linalg.norm(cross, axis=1)
    angles = np.arctan2(length, np.einsum('ij,ij->i', a, b))
    valid = length > 1.e-12
    angles[~valid] = 0.
    cross *= np.divide(angles, length, out=np.zeros_like(angles), where=valid)[:, None]
    normals = np.zeros_like(points, dtype=np.float32)
    np.add.at(normals, centers, cross)
    norm = np.linalg.norm(normals, axis=1)
    inv = np.divide(1., norm, out=np.zeros_like(norm), where=norm > 1.e-6)
    if spans[:, 2].any():
        # 1 / mean projection onto incident face normals, weighted by corner angle.
        total = np.bincount(centers, weights=angles, minlength=len(points)).astype(np.float32)
        inv *= np.where(spans[:, 2], np.minimum(4., total * inv), 1.)
    return normals * (inv * distances)[:, None]

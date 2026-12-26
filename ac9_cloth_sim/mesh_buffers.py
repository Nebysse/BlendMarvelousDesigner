# SPDX-License-Identifier: GPL-3.0-or-later
"""Contiguous Blender data reads. No direct access to Blender memory.

On Windows np.int32 can export buffer format 'l' instead of 'i'. RNA needs
the exact C representation (np.intc), otherwise it converts one item at a
time. The legacy paths cover missing attributes, empty meshes and Edit Mode.
"""
import numpy as np


def _attribute(me, name, domain, kind, size):
    attr = me.attributes.get(name)
    if attr is not None and attr.domain == domain and attr.data_type == kind and len(attr.data) == size:
        return attr.data
    return None


def coordinates(me):
    n = len(me.vertices)
    out = np.empty(n * 3, np.float32)
    data = _attribute(me, 'position', 'POINT', 'FLOAT_VECTOR', n)
    if data is None:
        me.vertices.foreach_get('co', out)
    else:
        data.foreach_get('vector', out)
    return out.reshape(-1, 3)


def set_coordinates(me, positions):
    """Write validated float32 vertices. Respect Edit Mode and shape key handling."""
    data = None
    if not getattr(me, 'is_editmode', False) and getattr(me, 'shape_keys', None) is None and hasattr(me, 'attributes'):
        data = _attribute(me, 'position', 'POINT', 'FLOAT_VECTOR', len(me.vertices))
    if data is not None:
        try:
            data.foreach_set('vector', positions.ravel())
            return
        except (RuntimeError, AttributeError, TypeError):
            pass
    me.vertices.foreach_set('co', positions.ravel())


def corners(me):
    n = len(me.loops)
    out = np.empty(n, np.intc)
    data = _attribute(me, '.corner_vert', 'CORNER', 'INT', n)
    if data is None:
        me.loops.foreach_get('vertex_index', out.view(np.uintc))
    else:
        data.foreach_get('value', out)
    return out


def sizes(me):
    # A valid Blender polygon has at least 3 corners. No per-face RNA access
    # is needed for a solver mesh made up entirely of triangles.
    n = len(me.polygons)
    if len(me.loops) == n * 3:
        return np.full(n, 3, np.intc)
    out = np.empty(n, np.uintc)
    me.polygons.foreach_get('loop_total', out)
    return out.view(np.intc)


def uv_values(me, layer):
    out = np.empty(len(me.loops) * 2, np.float32)
    vectors = getattr(layer, 'uv', None)
    if vectors is not None and len(vectors) == len(me.loops):
        vectors.foreach_get('vector', out)
    else:
        layer.data.foreach_get('uv', out)
    return out


def owners(me, attr):
    out = np.empty(len(me.polygons), np.intc)
    attr.data.foreach_get('value', out)
    return out


def build_result(me, xyz, faces, flat, owners):
    """Populate a new solver mesh without millions of Python scalars.

    Same polygon and loop ordering as Mesh.from_pydata. Blender owns edge
    construction, smooth flags, attribute creation and all mesh updates.
    """
    xyz, faces = np.asarray(xyz), np.asarray(faces)
    if faces.ndim == 2 and faces.shape[1] == 3 and len(faces) and faces.dtype.kind in 'iu':
        if faces.size > np.iinfo(np.intc).max or faces.min() < 0 or faces.max() >= len(xyz):
            raise ValueError('Invalid result triangle index')
        me.vertices.add(len(xyz))
        me.loops.add(faces.size)
        me.polygons.add(len(faces))
        set_coordinates(me, np.ascontiguousarray(xyz, np.float32))
        me.polygons.foreach_set('loop_start', np.arange(0, faces.size, 3, dtype=np.intc))
        indices = np.ascontiguousarray(faces, np.intc).ravel()
        data = _attribute(me, '.corner_vert', 'CORNER', 'INT', faces.size)
        if data is None:
            me.loops.foreach_set('vertex_index', indices.view(np.uintc))
        else:
            data.foreach_set('value', indices)
        me.update(calc_edges=True)
    else:
        me.from_pydata(xyz.tolist(), [], faces.tolist())
        me.update()
    me.shade_smooth()
    uv = me.uv_layers.new(name='UVMap')
    lv = corners(me)
    values = np.ascontiguousarray(flat[lv] / 1000.0, np.float32).ravel()
    vectors = getattr(uv, 'uv', None)
    if vectors is not None and len(vectors) == len(lv):
        vectors.foreach_set('vector', values)
    else:
        uv.data.foreach_set('uv', values)
    attr = me.attributes.new('ac9_piece', 'INT', 'FACE')
    attr.data.foreach_set('value', np.ascontiguousarray(owners, np.intc).ravel())


def edges(tri):
    """Lexicographic undirected edges and multiplicities, including degenerate faces."""
    t = np.asarray(tri)
    e = np.concatenate((t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]))
    if e.size and (e.min() < 0 or e.max() > 0xffffffff):
        return np.unique(np.sort(e, axis=1), axis=0, return_counts=True)
    # Scalar sorting avoids NumPy's record comparisons for axis=0.
    lo = np.minimum(e[:, 0], e[:, 1]).astype(np.uint64)
    hi = np.maximum(e[:, 0], e[:, 1]).astype(np.uint64)
    packed = (lo << 32) | hi
    packed.sort()
    first = np.flatnonzero(np.r_[True, packed[1:] != packed[:-1]]) if len(e) else np.empty(0, np.intp)
    val = packed[first]
    out = np.empty((len(first), 2), t.dtype)
    out[:, 0], out[:, 1] = val >> 32, val & 0xffffffff
    return out, np.diff(np.r_[first, len(e)])


def triangle_slice(cache, lo, hi, n):
    """Query the triangles wholly inside [lo, hi), retaining their original face order."""
    t = cache['T']
    if lo == 0 and hi == n:
        return t
    if 'mins' not in cache:
        low = t.min(axis=1)
        order = None
        if np.any(low[1:] < low[:-1]):
            order = np.argsort(low, kind='stable')
            low = low[order]
        cache.update(mins=low, order=order)
    low, order = cache['mins'], cache['order']
    a, b = np.searchsorted(low, [lo, hi])
    sub = t[a:b] if order is None else t[np.sort(order[a:b])]
    return sub[(sub < hi).all(axis=1)] - lo


def indexed_surface(cache, pieces, wire):
    """One vertex array per unique coordinate set, reusable topology across deformations.

    Draw order, negative scale winding and per-piece wire boundaries must match
    the expanded buffers. Keep private copies of old indices to catch in-place
    edits. Only the last surface is retained, even as regions switch.
    """
    sources, offsets, parts, count = [], {}, [], 0
    for _, tri, w, turned in pieces.values():
        if not len(tri):
            continue
        if id(w) not in offsets:
            sources.append(w)
            offsets[id(w)] = count
            count += len(w)
        parts.append(((offsets[id(w)], len(w), bool(turned) and not wire), np.asarray(tri, np.int64)))
    if not sources:
        return None, None
    base = np.asarray(sources[0]) if len(sources) == 1 else np.concatenate(sources)
    old = cache.get('parts', ())
    if (cache.get('wire') == wire and len(old) == len(parts) and
            all(a == b and np.array_equal(t, u) for (a, t), (b, u) in zip(parts, old))):
        return base, cache['indices']
    if count > np.iinfo(np.intc).max:
        raise ValueError('Surface exceeds GPU index range')
    blocks = []
    for (offset, size, flip), tri in parts:
        if tri.ndim != 2 or tri.shape[1] != 3 or tri.min() < 0 or tri.max() >= size:
            raise IndexError('Invalid surface indices')
        ids = edges(tri)[0] if wire else (tri[:, [0, 2, 1]] if flip else tri)
        blocks.append(ids + offset)
    indices = np.ascontiguousarray(np.concatenate(blocks), np.intc)
    cache.update(indices=indices, wire=wire, parts=[(a, t.copy()) for a, t in parts], ibo=None)
    return base, indices


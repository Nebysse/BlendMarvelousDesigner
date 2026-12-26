# SPDX-License-Identifier: GPL-3.0-or-later
"""Optional x64 numeric kernels. No bpy calls; safe in background preparation.

All entry points return None for unsupported inputs so callers can execute the
unmodified NumPy path. The checked Python arrays own every buffer for the whole
synchronous call. No allocation or pointer ever crosses allocator boundaries.
"""
import ctypes as ct
import os
import sys
from pathlib import Path
import numpy as np

_DLL = Path(__file__).resolve().parents[1] / 'native' / 'ac9_perf_1.dll'
_I, _P, _D = ct.c_int64, ct.c_void_p, ct.c_double
_SIGNATURES = {
    'pick': (_I, _P, _I, _P, _P, _P, _P, _P),
    'inside': (_I, _P, _I, _P, _P),
    'distances': (_I, _P, _I, _P, _P, _P),
    'grid': (_I, _P, _I, _P, _P, _P, _I, _P, _P, _D, _D, _I, _D, _P),
    'lay': (_I, _P, _I, _P, _D, _D, _P),
    'pairs': (_I, _P, _D, _I, _P, _P, _P),
    'accumulate': (_I, _I, _P, _P, _P, _P),
    'directions': (_I, _P, _I, _P, _P, _D, _P, _P),
    'project': (_I, _P, _I, _I, _P, _P, _D, _D, _P, _P, _P),
    'nearest': (_I, _P, _I, _P, _P),
    'map_outline': (_I, _P, _I, _P, _D, _D, _P),
    'validated_corners': (_I, _P, _P, _I, _P, _P),
    'colors': (_I, _P, _P, _P, _P, _P, _P, _P),
    'stretches': (_I, _P, _P, _I, _P, _P, _P),
}


def _load():
    if sys.platform != 'win32' or ct.sizeof(_P) != 8:
        return None, 'unsupported platform'
    if os.environ.get('AC9_PERF_NATIVE', '1') == '0':
        return None, 'disabled by AC9_PERF_NATIVE'
    try:
        lib = ct.CDLL(str(_DLL))
        lib.ac9_kernel_abi.argtypes = ()
        lib.ac9_kernel_abi.restype = ct.c_int
        if lib.ac9_kernel_abi() != 1:
            return None, 'unexpected numeric ABI'
        for name, args in _SIGNATURES.items():
            fn = getattr(lib, 'ac9_' + name)
            fn.argtypes, fn.restype = args, ct.c_int
        return lib, str(_DLL)
    except (OSError, AttributeError) as exc:
        return None, str(exc)


_lib, _status = _load()


def available():
    return _lib is not None


def status():
    return _status


def _matrix(a, width=2, dtype=np.float64):
    if not isinstance(a, np.ndarray) or a.ndim != 2 or a.shape[1] != width or a.dtype != dtype:
        return None
    return a if a.flags.c_contiguous and a.flags.aligned else np.require(a, requirements=['C', 'A'])


def _vector(a, dtype):
    if not isinstance(a, np.ndarray) or a.ndim != 1 or a.dtype != dtype:
        return None
    return a if a.flags.c_contiguous and a.flags.aligned else np.require(a, requirements=['C', 'A'])


def inside(q, p):
    if _lib is None:
        return None
    q, p = _matrix(q), _matrix(p)
    if q is None or p is None:
        return None
    out = np.empty(len(q), bool)
    if not _lib.ac9_inside(len(q), q.ctypes.data, len(p), p.ctypes.data, out.ctypes.data):
        return out


def distances(q, a, b):
    if _lib is None:
        return None
    q, a, b = _matrix(q), _matrix(a), _matrix(b)
    if q is None or a is None or b is None or len(a) != len(b):
        return None
    out = np.empty(len(q))
    if not _lib.ac9_distances(len(q), q.ctypes.data, len(a), a.ctypes.data, b.ctypes.data, out.ctypes.data):
        return out


def grid_query(a, d, ll, keys, segs, origin, stride, radius):
    """Prepare the fixed arguments once for repeated queries inside a solve."""
    if _lib is None:
        return None
    a, d = _matrix(a), _matrix(d)
    ll = _vector(ll, np.float64)
    keys, segs = _vector(keys, np.int64), _vector(segs, np.int64)
    if any(x is None for x in (a, d, ll, keys, segs)):
        return None
    if len(a) != len(d) or len(a) != len(ll) or len(keys) != len(segs):
        return None
    # Keep the arrays themselves, never bare addresses, across calls.
    def query(q):
        q = _matrix(q)
        if q is None or _lib is None:
            return None
        out = np.empty(len(q))
        if not _lib.ac9_grid(len(q), q.ctypes.data, len(a), a.ctypes.data, d.ctypes.data, ll.ctypes.data,
                             len(keys), keys.ctypes.data, segs.ctypes.data, origin[0], origin[1],
                             stride, radius, out.ctypes.data):
            return out
    return query


def lay(cand, fixed, gap, gap_fixed):
    if _lib is None:
        return None
    cand, fixed = _matrix(cand), _matrix(fixed)
    if cand is None or fixed is None:
        return None
    keep = np.empty(len(cand), bool)
    if not _lib.ac9_lay(len(cand), cand.ctypes.data, len(fixed), fixed.ctypes.data,
                        gap, gap_fixed, keep.ctypes.data):
        return cand[keep]


def pairs(p, r):
    if _lib is None:
        return None
    p = _matrix(p)
    if p is None:
        return None
    cap = min(8 * len(p), 8_000_000)
    for _ in range(2):
        i, j = np.empty(cap, np.int64), np.empty(cap, np.int64)
        n = _I()
        if _lib.ac9_pairs(len(p), p.ctypes.data, r, cap, i.ctypes.data, j.ctypes.data, ct.byref(n)):
            return None
        if 0 <= n.value <= cap:
            return i[:n.value], j[:n.value]
        if n.value < 0 or n.value > 16_000_000:
            return None
        cap = n.value


def accumulate(n, i, j, u):
    if _lib is None:
        return None
    i, j, u = _vector(i, np.int64), _vector(j, np.int64), _matrix(u)
    if i is None or j is None or u is None or len(i) != len(j) or len(i) != len(u):
        return None
    out = np.empty((n, 2))
    if not _lib.ac9_accumulate(n, len(i), i.ctypes.data, j.ctypes.data, u.ctypes.data, out.ctypes.data):
        return out


def relax_step(p, nf, i, j, h, dt):
    if _lib is None:
        return None
    p, i, j = _matrix(p), _vector(i, np.int64), _vector(j, np.int64)
    if p is None or i is None or j is None or len(i) != len(j) or not 0 <= nf <= len(p):
        return None
    unit, r = np.empty((len(i), 2)), np.empty(len(i))
    if _lib.ac9_directions(len(p), p.ctypes.data, len(i), i.ctypes.data, j.ctypes.data, h,
                           unit.ctypes.data, r.ctypes.data):
        return None
    f = np.where(r < 1.5, 1.25 * r ** 3 - 2.375 * r ** 2 + 1.125, 0.0)
    out = np.empty_like(p)
    if not _lib.ac9_project(len(p), p.ctypes.data, nf, len(i), i.ctypes.data, j.ctypes.data, h,
                            dt, unit.ctypes.data, f.ctypes.data, out.ctypes.data):
        return out[nf:]


def nearest(q, v):
    if _lib is None:
        return None
    q, v = _matrix(q), _matrix(v)
    if q is None or v is None:
        return None
    out = np.empty(len(q), np.int64)
    if not _lib.ac9_nearest(len(q), q.ctypes.data, len(v), v.ctypes.data, out.ctypes.data):
        return out


def map_outline(q, segments, perimeter, tolerance):
    if _lib is None:
        return None
    q, segments = _matrix(q), _matrix(segments, 10)
    if q is None or segments is None:
        return None
    out = np.empty((len(q), 2))
    if not _lib.ac9_map_outline(len(q), q.ctypes.data, len(segments), segments.ctypes.data,
                               perimeter, tolerance, out.ctypes.data):
        return out


def validated_corners(f, t, w):
    if _lib is None:
        return None
    f, t, w = _matrix(f), _matrix(t, 3, np.int64), _matrix(w, 3)
    if f is None or t is None or w is None or len(f) != len(w):
        return None
    out = np.empty((len(t)*3, 3))
    if not _lib.ac9_validated_corners(len(f), f.ctypes.data, w.ctypes.data, len(t), t.ctypes.data,
                                     out.ctypes.data):
        return out


def colored_corners(pieces, style):
    if _lib is None:
        return None
    style = _vector(style, np.float64)
    if style is None or len(style) != 14:
        return None
    rows = []
    for x, a, b in pieces:
        x, a, b = _matrix(x, 3), _vector(a, np.float64), _vector(b, np.float64)
        if x is None or a is None or b is None or len(x) != 3*len(a) or len(a) != len(b):
            return None
        rows.append((x, a, b))
    n = sum(len(x) for x, _, _ in rows)
    pos, col = np.empty((n, 3)), np.empty((n, 4), np.float32)
    start = 0
    count = _I()
    for x, a, b in rows:
        if _lib.ac9_colors(len(a), x.ctypes.data, a.ctypes.data, b.ctypes.data, style.ctypes.data,
                           pos[start:].ctypes.data, col[start:].ctypes.data, ct.byref(count)):
            return None
        if not 0 <= count.value <= len(a):
            return None
        start += 3 * count.value
    if start < n // 3:  # do not retain a full mesh for a small highlighted patch
        return pos[:start].copy(), col[:start].copy()
    return pos[:start], col[:start]


def stretches(f, t, w):
    if _lib is None:
        return None
    f, t, w = _matrix(f), _matrix(t, 3, np.int64), _matrix(w, 3)
    if f is None or t is None or w is None or len(f) != len(w):
        return None
    hi, lo = np.empty(len(t)), np.empty(len(t))
    if not _lib.ac9_stretches(len(f), f.ctypes.data, w.ctypes.data, len(t), t.ctypes.data,
                              hi.ctypes.data, lo.ctypes.data):
        return hi, lo



def pick(co, tris, visible, ray):
    """Return (original triangle, ray parameter), (-1, -1) for a miss or None for fallback."""
    if _lib is None:
        return None
    co = _matrix(co, 3, np.float32)
    tris = _matrix(tris, 3, np.int32)
    ray = _vector(np.asarray(ray, dtype=np.float64), np.float64)
    if co is None or tris is None or ray is None or len(ray) != 6:
        return None
    mask = None
    if visible is not None:
        visible = _vector(visible, np.bool_)
        if visible is None or len(visible) != len(tris):
            return None
        mask = visible.ctypes.data
    scratch = np.empty((len(co), 2), dtype=np.float64)
    out = np.empty(2, dtype=np.float64)
    if not _lib.ac9_pick(len(co), co.ctypes.data, len(tris), tris.ctypes.data, mask,
                         ray.ctypes.data, scratch.ctypes.data, out.ctypes.data):
        return int(out[0]), float(out[1])

"""Typed ABI for nedo_frame.h. Arrays are borrowed only during the call."""
import ctypes as ct
import numpy as np


def _buffer(dtype):
    _void_p = ct.c_void_p

    class Buffer:
        @classmethod
        def from_param(cls, a):
            if a is None:
                return None
            if a.dtype != dtype or not a.flags.c_contiguous or not a.flags.aligned:
                raise TypeError(f"需要连续的 {dtype} 数组，收到 {a.dtype} {a.shape} {a.strides}。")
            return _void_p(a.__array_interface__["data"][0])
    return Buffer


class Frame:
    def __init__(self, lib):
        I, F = ct.c_int, ct.c_float
        X, T, B, D = map(_buffer, (np.float32, np.int32, np.bool_, np.float64))

        def bind(name, result, *args):
            fn = getattr(lib, "nf_" + name)
            fn.argtypes = args
            fn.restype = result
            setattr(self, name, fn)

        bind("peak", F, I, X, X)
        bind("edges", F, I, T, X, X)
        bind("predict", None, I, X, X, X, F, F, F, X, I, X, X, I, T, X)
        bind("spring", None, I, X, X, X)
        bind("propose", None, I, X, X, X, X, X, F, X, I, T, X)
        bind("velocity", None, I, X, X, X, B, I, F, X)
        bind("diag", None, I, I, T, X, X, X, F, F, D, X)
        bind("descent", None, I, X, X, X, X, B, X, I, F)
        bind("skin", I, I, I, I, X, X, T, X, T, X, X, X, X)
        if hasattr(lib, "nf_skin_outputs"):
            bind("skin_outputs", I, I, I, I, X, X, T, X, T, X, X, X, X, X, F, X, X, X)
        bind("project", None, I, I, I, T, X, X, B, X, T, X, X, X, X, F, F, F, X)
        bind("delta", None, I, T, X, X, F, X)
        bind("lerp", None, I, X, X, F, X)

        bind("query", I, I, X, I, X, X, I, T, F, I, I, X, X, X)
        bind("external", None, I, D, D, B, D, D, D, ct.c_double, ct.c_double, I,
             D, D, ct.c_double, D, D, D)
        bind("tear", I, I, T, X, X, F, B)
        bind("plastic", I, I, T, X, F, F, X, X)
        bind("goals", None, I, T, X, X, X, X, F, F, X)
        bind("world", None, I, X, X, X)
        bind("fit", I, I, I, I, I, F, X, X, X, X, T, X, X, T, X, X, X, X, X, X)
        bind("transport", None, I, X, X, X, X, X, X, X, X, X, B, X, X, F, F)
        bind("compose", None, I, X, T, X, X)

        bind("labels", I, I, I, T, T, T)
        bind("grid", I, I, I, I, X, X, X, B, T, X, T, D)
        bind("snap", None, I, I, X, T, D, T, I, X, B, F)
        bind("bind", I, I, X, T, I, I, I, T, I, X, T, T, X)

        bind("bias", None, I, I, I, I, T, X, X, X, X, X, T, X, X)

        bind("triangles", I, I, I, X, T, X, X, X)
        bind("tetrahedra", I, I, I, X, T, X, X, X)
        bind("lengths", None, I, X, T, F, X)
        bind("material", None, I, X, X, F, B, X)

        bind("weights", I, I, I, ct.c_double, X, T, X, X, X)
        bind("topology", I, I, T, T, T, T, T)
        bind("hinges", None, I, T, T, T, T)
        bind("axes", None, I, X, X, I)
        bind("classify", I, I, X, I, T, I, X, B)

        self.weights_type = ct.POINTER(ct.c_float) * 24
        bind("iterate", I, *([I]*8), *([F]*11), X, X, X, X, B,
             X, X, X, X, X, X, T, X, X, T, X, T, X, T, T, self.weights_type, X, X, X, X, X)
        if hasattr(lib, "nf_rigid_bone_quats"):
            bind("rigid_bone_quats", None, I, T, D, D, D, D, D, D)

    def multiply(self, a, uniform=1., values=None, mask=None):
        if values is not None and values.shape != a.shape:
            raise ValueError("单元材料参数无效。")
        if mask is not None and mask.shape != a.shape:
            raise ValueError("启用的单元范围无效。")
        out = np.empty_like(a)
        self.material(a.size, a, values, uniform, mask, out)
        return out

    def edge_lengths(self, rest, edges, lower=1e-8):
        out = np.empty(len(edges), np.float32)
        self.lengths(len(edges), rest, np.ascontiguousarray(edges, np.int32), lower, out)
        return out

    def coordinates(self, points, inverse):
        source = np.ascontiguousarray(points, np.float32)
        if source.shape[-1:] != (3,):
            raise ValueError("请输入三维坐标。")
        out = np.empty_like(source)
        self.axes(source.size//3, source, out, inverse)
        return out

    def interior(self, x, faces, points):
        out = np.empty(len(points), bool)
        if not self.classify(len(x), x, len(faces), faces, len(points), points, out):
            raise ValueError("体网格表面无效。")
        return out

    def transform(self, points, matrix):
        out = np.empty((len(points), 3), np.float32)
        if points.shape != out.shape or matrix.shape != (4, 4):
            raise ValueError("世界变换无效。")
        self.world(len(points), np.ascontiguousarray(points, np.float32),
                   np.ascontiguousarray(matrix, np.float32), out)
        return out

    def difference(self, a, b, scale=1., rows=None, out=None):
        if a.shape != b.shape or a.shape[1:] != (3,):
            raise ValueError("坐标数组不匹配。")
        if out is None:
            out = np.empty_like(a) if rows is None else np.zeros_like(a)
        if out.shape != a.shape or not out.flags.writeable:
            raise ValueError("位移缓存不匹配。")
        self.delta(len(a) if rows is None else len(rows), rows, a, b, scale, out)
        return out

    def interpolate(self, a, b, t):
        if a.shape != b.shape or a.shape[1:] != (3,):
            raise ValueError("固定点目标不匹配。")
        out = np.empty_like(a)
        self.lerp(len(a), a, b, t, out)
        return out

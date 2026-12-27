# SPDX-License-Identifier: GPL-3.0-or-later
"""Directional elasticity in the rest metric. All lengths in AC9's 2D chart are mm."""
import ctypes
from numbers import Real
import numpy as np


def _touches_band(poly, start, axis, length, width):
    """Exact capsule overlap with a convex triangle or line segment, in mm."""
    # In these coordinates the centreline runs from (0,0) to (length,0).
    rel = poly - start[:, None, :]
    x = np.einsum('ijk,ik->ij', rel, axis)
    y = np.einsum('ijk,ik->ij', rel, axis[:, ::-1] * [-1., 1.])
    dx = x - np.clip(x, 0., length[:, None])
    contact = np.any(dx*dx + y*y < width**2, axis=1)
    # A line may pass through the polygon with all vertices outside the band.
    ex = np.roll(x, -1, axis=1) - x
    yn = np.roll(y, -1, axis=1)
    ey = yn - y
    cut = y * yn <= 0.
    at = x - ex * np.divide(y, ey, out=np.zeros_like(y), where=ey != 0.)
    contact |= ((np.min(np.where(cut, at, np.inf), axis=1) <= length) &
                (np.max(np.where(cut, at, -np.inf), axis=1) >= 0.))
    # The rounded end of a finite line can touch an edge between vertices.
    e2 = np.maximum(ex*ex + ey*ey, 1.e-20)
    for offset in (x, x-length[:, None]):
        t = np.clip(-(offset*ex + y*ey)/e2, 0., 1.)
        contact |= np.any((offset+t*ex)**2 + (y+t*ey)**2 < width**2, axis=1)
    return contact


def band_faces(centers, path, width, triangles=None):
    """Find the nearest overlapping segment. Point queries are used by tacks."""
    path = np.asarray(path, float)
    width = float(width)
    if path.ndim != 2 or path.shape[1] != 2 or not np.isfinite(path).all() or not 0. < width < np.inf:
        raise ValueError('松紧线或弹力带宽度无效。')
    delta = np.diff(path, axis=0)
    length2 = np.sum(delta**2, axis=1)
    use = length2 > 1.e-12
    if not np.any(use):
        raise ValueError('请为松紧线选择两个不同的点。')
    start, delta, length2 = path[:-1][use], delta[use], length2[use]
    length = np.sqrt(length2)
    axes = delta / length[:, None]
    if triangles is not None:
        triangles = np.asarray(triangles, float)
        radius = np.linalg.norm(triangles-centers[:, None], axis=2).max(axis=1)
    # Limit temporary storage for long, finely sampled pattern lines.
    hit, dirs = [], []
    stride = max(1, 150000//len(delta))
    for i in range(0, len(centers), stride):
        dr = centers[i:i+stride, None] - start
        t = np.clip(np.einsum('ijk,jk->ij',dr,delta)/length2, 0., 1.)
        dr -= t[:,:,None]*delta
        d2 = np.einsum('ijk,ijk->ij',dr,dr)
        if triangles is None:
            d2[d2 >= width**2] = np.inf
        else:
            # Expensive overlap tests are confined to uncertain candidates:
            # centre outside the capsule, bounding circle touching it.
            d2[d2 >= (width + radius[i:i+stride, None])**2] = np.inf
            row, col = np.nonzero((d2 >= width**2) & np.isfinite(d2))
            if len(row):
                keep = _touches_band(triangles[i+row], start[col], axes[col], length[col], width)
                d2[row[~keep], col[~keep]] = np.inf
        which = d2.argmin(axis=1)
        j = np.flatnonzero(np.isfinite(d2[np.arange(len(dr)),which]))
        hit.extend(i+j)
        dirs.extend(which[j])
    return np.asarray(hit, dtype=np.int32), axes[np.asarray(dirs,dtype=np.int32)]


def along(uv, faces, tangent, inverse, ratio):
    """Map a flat material direction into each face's original 3D tangent plane.

    The target is measured from the pattern, not from the possibly stretched or
    already tightened previous result. The perpendicular rest direction is preserved.
    """
    uv = np.asarray(uv, float)
    tangent = np.asarray(tangent, float)
    norm = np.linalg.norm(tangent, axis=1, keepdims=True)
    if (not 0.01 <= ratio <= 2. or not np.isfinite(norm).all() or np.any(norm <= 1.e-12)):
        raise ValueError('松紧比例或方向无效。')
    t = tangent/norm
    chart = np.swapaxes((uv[faces[:,1:]]-uv[faces[:,0:1]])*.001,1,2)
    inv = np.asarray(inverse, float)
    # A singular rest chart cannot carry reliable strain. Leave these faces alone.
    valid = np.logical_and(np.abs(np.linalg.det(chart)) > 1.e-12,
                           np.abs(np.linalg.det(inv)) > 1.e-8)
    out = inv.copy()
    if np.any(valid):
        B = np.linalg.inv(inv[valid]) @ np.linalg.inv(chart[valid])
        v = np.einsum('nij,nj->ni', B, t[valid])
        length = np.linalg.norm(v,axis=1)
        v /= np.maximum(length[:,None],1.e-9)
        gain = length/float(ratio) - 1.
        out[valid] += (inv[valid] @ (v[:,:,None]*v[:,None,:])) * gain[:,None,None]
    return out.astype('f')


def _long_axis(uv):
    v = uv-uv.mean(axis=0)
    return np.linalg.eigh(v.T @ v)[1][:,-1]


def closed_bands(uv,pairs,part,names):
    """Identify a strap sewn across both short ends of one elongated paper pattern."""
    result = {}
    pairs = np.asarray(pairs,dtype='i').reshape((-1,2))
    if not len(pairs) or uv is None:
        return result
    p = part[pairs]
    for k in np.unique(p[p[:,0]==p[:,1],0]):
        strips = pairs[(p[:,0]==k)&(p[:,1]==k)]
        if len(strips)<2:
            continue
        P = uv[part==k]
        t = _long_axis(P)
        normal = np.array([-t[1],t[0]])
        width = np.ptp(P@normal)
        along = P@t
        span = np.ptp(along)
        if span < 2.5*width or width<1.e-4:
            continue
        endpoints = uv[strips]
        r = (endpoints@t-along.min()) / span
        across = (r.min(axis=1)<.1)&(r.max(axis=1)>.9)
        if across.sum()>=2 and np.ptp(endpoints[across]@normal)>.55*width:
            name = names[k]
            result[name] = dict(piece=name,dir=t.tolist(),ratio=1.,ke_scale=.3)
    return result


def support_scales(names, local, base):
    """Local support can preserve a puff without holding the entire dress."""
    if not isinstance(local, dict) or not local.keys() <= set(names):
        raise ValueError('局部保形必须按当前裁片名称设置。')
    for name, value in local.items():
        if isinstance(value, bool) or not isinstance(value, Real) or not 0. <= value <= 1.:
            raise ValueError(f'裁片 {name} 的局部保形必须在 0–1 之间。')
    if all(value <= base for value in local.values()):
        return None
    return np.array([max(base, local.get(n, 0.)) for n in names], dtype='f')


def tension_scales(names, tension):
    """Validate the independent in-plane gain for each paper piece."""
    if not isinstance(tension, dict) or not tension.keys() <= set(names):
        raise ValueError('抗拉倍率必须按当前裁片名称设置。')
    for name, value in tension.items():
        if isinstance(value, bool) or not isinstance(value, Real) or not 1. <= value <= 6.:
            raise ValueError(f'裁片 {name} 的抗拉倍率必须在 1–6 之间。')
    if all(value == 1. for value in tension.values()):
        return None
    return np.array([tension.get(n, 1.) for n in names], dtype='f')


class Elasticity:
    """Compile only the affected faces, keeping chart IDs from before the seam merge."""
    def __init__(self, cfg, scene, faces, part, model):
        self.names = cfg['nedo_names']
        self.model = model
        self.faces = faces
        self.part = part
        self.uv = np.asarray(scene['flat'],float) if 'flat' in scene else None
        self.base = model.dm_inverse.copy()
        self.area = model.face_area.copy()
        self.tension = cfg.get('nedo_tension', {})
        scales = tension_scales(self.names, self.tension)
        # Use the paper face's owner, independent of temporary seam topology.
        self.weights = None if scales is None else scales[part[faces[:, 0]]]
        # The native membrane kernel integrates its in-plane energy with
        # face_area. Vertex areas (mass), bend weights, rest lengths, contact
        # friction and any explicit elastic ratios stay independent.
        if self.weights is not None:
            model.face_area[:] = self.area * self.weights
        self.auto = (closed_bands(self.uv,scene['E_st'],part,self.names)
                     if cfg.get('nedo_pattern_bands',False) else {})
        self.edge = []
        self.whole = {}
        self.selected = np.empty(0, 'i')
        self.progress = self.duration = 0
        self.counts = {}
        self.grip = float(cfg.get('nedo_grip', 1.8))
        self.kinetic = float(cfg.get('nedo_kinetic',1.6))
        if not (0. <= self.grip <= 4. and 0. <= self.kinetic <= 4.):
            raise ValueError('弹力边防滑强度无效。')
        self._upload_grip = False
        self._limits_pending = True
        self._growth = None
        self._uploaded = False
        self.active = np.empty(0, 'i')
        self._ramps = []
        for e in cfg.get('elastic') or ():
            if e.get('line'):
                self.edge.append(dict(e))
            else:
                self.whole[e['piece']] = dict(e)
        # Live controls send ratios only. Returning to 100% disables the band
        # without discarding its authored axis, strength or timing.
        self.whole_defaults = {name: dict(e) for name, e in self.whole.items()}
        if self.edge or self.whole or self.auto:
            entering = None
            if cfg.get('nedo_sequential') and cfg.get('layers'):
                # Carried pieces may be pre-shrunk (frames=0), while another
                # layer still has a 30-step contraction in flight.
                rank = {name: int(cfg['layers'].get(name, 0)) for name in self.names}
                newest = max(rank.values())
                entering = {name for name, layer in rank.items() if layer == newest}
            self.compile(initial=True, entering=entering)

    def compile(self, initial=False, entering=None):
        uv, f = self.uv, self.faces
        if uv is None or uv.shape != (len(self.part),2) or not np.isfinite(uv).all():
            raise ValueError('弹力模拟需要二维版型坐标。')
        pieces = self.part[f[:,0]]
        target = self.base.copy()
        areas = self.area.copy()
        mask = np.zeros(len(f),bool)
        self.counts = {}
        self._growth = None
        frames = 0
        explicitly_edged = {e['piece'] for e in self.edge}
        implicit = [e for name,e in self.auto.items() if name not in self.whole and name not in explicitly_edged]
        for entry in [*implicit, *self.whole.values(), *self.edge]:
            name = entry['piece']
            if name not in self.names:
                continue
            fi = np.flatnonzero(pieces == self.names.index(name))
            if not len(fi):
                continue
            if entry.get('line'):
                triangles = uv[f[fi]]
                keep, t = band_faces(triangles.mean(axis=1), entry['line'], entry.get('w',10.),
                                     triangles=triangles)
                fi = fi[keep]
            else:
                t = np.broadcast_to(_long_axis(uv[np.unique(f[fi])]), (len(fi),2))
            if not len(fi):
                raise ValueError(f'裁片 {name} 的松紧线没有覆盖网格，请检查路径和带宽。')
            if 'dir' in entry:
                t = np.broadcast_to(np.asarray(entry['dir'],float),(len(fi),2))
            ratio = float(entry['ratio'])
            scale = float(entry.get('ke_scale', .3))
            if not np.isfinite(scale) or scale <= 0.:
                raise ValueError('弹力强度无效。')
            previous = target[fi]
            target[fi] = along(uv, f[fi], t, previous, ratio)
            # For large contractions extend the transition instead of replacing
            # the requested paper length with a permanently clamped rest length.
            if initial:
                old = np.abs(np.linalg.det(previous))
                new = np.abs(np.linalg.det(target[fi]))
                if np.any((new > old*4.) | (old > new*4.)):
                    frames = max(frames, 30)
            if ratio > 1.:
                if self._growth is None:
                    self._growth = np.ones(len(self.model.rest),'f')
                verts = self.model.faces[fi].ravel()
                self._growth[verts] = np.maximum(self._growth[verts],ratio)
            # Normalized against AC9's default elastic strength, separate from vertex mass.
            areas[fi] = self.area[fi] * np.clip(scale/.3,.1,6.)
            mask[fi] = True
            if entering is None or name in entering:
                frames = max(frames,int(entry.get('frames',0)))
            self.counts[name] = self.counts.get(name,0)+len(fi)
        active = np.flatnonzero(mask)
        if self.weights is not None:
            # Always compose from the unweighted chart, including on a live
            # elastic edit/removal. Keep the existing sixfold solver ceiling.
            areas = np.minimum(areas * self.weights, self.area * 6.)
        mask[self.selected] = True
        self._limits_pending = True
        self._upload_grip = True
        self.active = active
        self.selected = ii = np.flatnonzero(mask)
        start = self.model.dm_inverse[ii].copy(), self.model.face_area[ii].copy()
        goal = target[ii],areas[ii]
        self.progress = 0
        self.duration = min(30,max(1,frames)) if initial else 18
        self._ramps = [(ii, start, goal, 0, self.duration)] if len(ii) else []

    def inherit(self, old, rows):
        """Carry the current metric and each unfinished ramp into the enlarged mesh."""
        self.base[rows] = old.base
        self.area[rows] = old.area
        self.model.dm_inverse[rows] = old.model.dm_inverse
        self.model.face_area[rows] = old.model.face_area
        if not len(old.selected):
            return
        # Each stage compiles all visible faces. Only the added faces get a
        # new clock. Preserve exact smoothstep endpoints for earlier layers.
        fresh = np.ones(len(self.faces), bool)
        fresh[rows] = False
        ramps = []
        for ii, start, goal, age, duration in self._ramps:
            take = fresh[ii]
            if take.any():
                ramps.append((ii[take], tuple(a[take] for a in start),
                              tuple(a[take] for a in goal), age, duration))
        for ii, start, goal, age, duration in old._ramps:
            age += old.progress
            if age < duration:
                ramps.append((rows[ii], start, goal, age, duration))
        self._ramps = ramps
        # Include removed live elastics until their return to rest finishes.
        self.selected = np.union1d(self.selected, rows[old.selected])
        self.progress = 0
        # A settled band still needs its grip uploaded to the new GPU mesh.
        self.duration = max((duration-age for _, _, _, age, duration in ramps), default=1)

    def params(self, ratios):
        if ratios is None:
            return
        value = {name: float(r) for name,r in ratios.items() if name in self.names and float(r) != 1.}
        if value == {name:float(e['ratio']) for name,e in self.whole.items()}:
            return
        self.whole = {name:dict(self.whole_defaults.get(name,{}),piece=name,ratio=r) for name,r in value.items()}
        self.compile()

    def _set_limits(self, op):
        ptr = ctypes.c_void_p
        limits = op._native.lib.ac9_nedo_limits
        limits.argtypes = (ctypes.c_uint64,ctypes.c_int,ctypes.c_int,ptr,ptr,ptr,ptr)
        limits.restype = ctypes.c_int
        xyz = np.ascontiguousarray(self.model.rest, dtype='f')
        src = np.ascontiguousarray(op.graph.neighbors,dtype='i')
        dst = np.ascontiguousarray(op.graph.dst_indices,dtype='i')
        grow = self._growth
        if (src.size != dst.size or xyz.shape != (op.graph.num_vertices,3)
                or limits(op._mesh_uid,len(xyz),src.size,xyz.ctypes.data,
                          None if grow is None else grow.ctypes.data,src.ctypes.data,dst.ctypes.data)):
            raise RuntimeError('无法将布边长度上传到显卡。')
        self._limits_pending = False

    def update(self, op):
        if self._limits_pending:
            self._set_limits(op)
        if self.progress >= self.duration or not len(self.selected):
            return
        self.progress += 1
        for ii, start, goal, age, duration in self._ramps:
            step = age + self.progress
            if step > duration:
                continue
            u = step/duration
            u = u*u*(3.-2.*u)
            for src,end,dst in zip(start,goal,(self.model.dm_inverse,self.model.face_area)):
                dst[ii] = src+(end-src)*u if step<duration else end
        if self._upload_grip:
            self._upload_grip = False
            mu = np.full(len(self.model.rest),-1.,'f')
            mu[self.model.faces[self.active]] = self.grip
            grip = op._native.lib.ac9_nedo_grip
            grip.argtypes = (ctypes.c_uint64,ctypes.c_int,ctypes.c_void_p,ctypes.c_float)
            grip.restype = ctypes.c_int
            if grip(op._mesh_uid, len(mu), mu.ctypes.data if len(self.active) else None,self.kinetic):
                raise RuntimeError('无法将弹力接触参数上传到显卡。')
        if self._uploaded:
            fn = op._native.lib.ac9_nedo_rest
            fn.argtypes = (ctypes.c_uint64,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p)
            fn.restype = ctypes.c_int
            start,stop = int(self.selected[0]),int(self.selected[-1])+1
            rc = fn(op._mesh_uid,len(self.faces),start,stop-start,
                    self.model.dm_inverse.ctypes.data, self.model.face_area.ctypes.data)
            if rc == 0:
                return
        self._uploaded = True
        op._geom_version += 1


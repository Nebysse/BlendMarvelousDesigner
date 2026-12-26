# SPDX-License-Identifier: GPL-3.0-or-later
"""Live cloth grab. The cursor and wheel use the same front face as a press."""
import math
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from bpy_extras.view3d_utils import region_2d_to_origin_3d, region_2d_to_vector_3d

from ..garment import mesh_buffers as MB
from ..views import view_visibility as VV
from ..core import perf_native

_RADII = (*range(5, 11), *range(12, 31, 2), *range(35, 81, 5), *range(90, 151, 10))
_RING = tuple((math.cos(i*math.tau/96), math.sin(i*math.tau/96)) for i in range(97))
_WHEEL = {'WHEELUPMOUSE': 1, 'WHEELDOWNMOUSE': -1}


def _edge_hit(co, tris, seen, o, d, mw, radius):
    """A near miss on a sleeve or hem can still catch the closest visible vertex."""
    vec = np.asarray(d, dtype=float)
    length = np.linalg.norm(vec)
    if length < 1.e-10:
        return None
    vec /= length
    rel = co - np.asarray(o, dtype=float)
    depth = np.einsum('ij,j->i', rel, vec)
    perp = rel - depth[:, None] * vec
    perp = np.einsum('ij,nj->ni', np.asarray(mw.to_3x3()), perp)
    dist = np.einsum('ij,ij->i', perp, perp)
    dist[depth <= 0.] = np.inf
    if seen is not None:
        ok = np.zeros(len(co), bool)
        ok[tris[seen].ravel()] = True
        dist[~ok] = np.inf
    k = int(dist.argmin())
    if dist[k] > min(radius, .018)**2:
        return None
    around = (tris == k).any(axis=1)
    if seen is not None:
        around &= seen
    rows = np.flatnonzero(around)
    return (int(rows[0]), co[k].astype(float)) if len(rows) else None


def _behind_body(context, origin, point):
    """Do not catch the back of a garment through the avatar in a solid view."""
    body = context.scene.ac9_cloth_sim.body
    shading = context.space_data.shading
    if (not body or body.type != 'MESH' or body.display_type in {'WIRE', 'BOUNDS'}
            or shading.type == 'WIREFRAME' or shading.show_xray or not VV.object_allowed(context, body)):
        return False
    # Use the existing evaluated mesh's acceleration structure. No scene ray cast
    # or dependency graph update on mouse move.
    body = body.evaluated_get(context.view_layer.depsgraph)
    inv = body.matrix_world.inverted_safe()
    a = inv @ origin
    direction = inv @ point - a
    try:
        hit, loc, _, _ = body.ray_cast(a, direction)
    except RuntimeError:  # an empty evaluated collider has no acceleration tree
        return False
    return hit and (body.matrix_world @ loc - origin).length + .004 < (point - origin).length


def sample(op, context, region, rv3d, xy, *, edge=False):
    me = op.ob.data
    if not len(me.polygons) or len(me.loops) != len(me.polygons)*3:
        return None
    mw = op.ob.matrix_world
    mi = mw.inverted_safe()
    origin = region_2d_to_origin_3d(region, rv3d, xy, clamp=100.0)
    o = mi @ origin
    d = mi.to_3x3() @ region_2d_to_vector_3d(region, rv3d, xy)
    co = MB.coordinates(me)
    tris = MB.corners(me).reshape(-1, 3)
    seen = op._seen_faces(context, me)
    hit = perf_native.pick(co, tris, seen, (*o, *d))
    if hit is None:
        faces = tris if seen is None else tris[seen]
        if not len(faces):
            return None
        tree = BVHTree.FromPolygons(co.tolist(), faces.tolist(), all_triangles=True)
        point, _, face, _ = tree.ray_cast(o, d)
        if face is not None:
            if seen is not None:
                face = int(np.flatnonzero(seen)[face])
            p = np.array(point)
    else:
        face, t = hit
        if face >= 0:
            p = np.array(o, float) + np.array(d, float)*t
    if face is None or face < 0:
        if not edge:
            return None
        snap = _edge_hit(co, tris, seen, o, d, mw, op._brush.radius_mm*.001)
        if snap is None:
            return None
        face, p = snap
    if not op.ob.show_in_front and _behind_body(context, origin, mw @ Vector(p)):
        return None
    return co, tris, seen, face, p


def distances(co, p, mw, allowed):
    delta = np.einsum('ij,nj->ni', np.asarray(mw.to_3x3()), co - p)
    d2 = np.einsum('ij,ij->i', delta, delta)
    d2[~allowed] = np.inf
    return d2


class Brush:
    def __init__(self, default):
        self.index = _RADII.index(round(default*1000))
        self.pointer = None
        self.grip = None
        self.anchor = None
        self.depth = None
        self.strength = 1.

    @property
    def radius_mm(self):
        return _RADII[self.index]

    def vertices(self):
        # Always resize around the initial hit, even after lifting the cloth.
        # At very small radii on coarse cloth retain a grip on the hit triangle.
        d2, face = self.grip
        ids = np.flatnonzero(d2 <= (self.radius_mm*.001)**2).tolist()
        if not ids:
            nearest = int(face[np.argmin(d2[face])])
            if np.isfinite(d2[nearest]):
                ids.append(nearest)
        return ids

    def event(self, op, context, event):
        wheel = _WHEEL.get(event.type)
        if not wheel and event.type not in {'MOUSEMOVE', 'LEFTMOUSE', 'RIGHTMOUSE'}:
            return False
        view = op._view_at(context, event)
        old = self.pointer
        self.pointer = (view[0].as_pointer(), view[2]) if view else None
        if old and (not view or old[0] != self.pointer[0]):
            for area in context.screen.areas:
                if area.type == 'VIEW_3D':
                    area.tag_redraw()
        if not view:
            return False
        region, rv3d, xy, area = view
        if not wheel:
            region.tag_redraw()
            return False
        if (event.value != 'PRESS' or event.ctrl or event.alt or event.oskey
                or op._stroke is not None):
            return False
        with context.temp_override(area=area, region=region):
            if not VV.object_allowed(context, op.ob):
                return False
            if op._grab is not None and (self.grip is None or region != op._grab[2]):
                return False
        before = self.index, self.strength
        if event.shift:
            self.strength = round(min(5., max(.1, self.strength + .2*wheel)), 1)
        else:
            self.index = min(len(_RADII)-1, max(0, self.index + wheel))
        if (self.index, self.strength) != before:
            if op._grab is not None:
                if self.index != before[0]:
                    op._grab[0][:] = self.vertices()
                op._grab_move(context, event)
            for a in context.screen.areas:
                if a.type in {'VIEW_3D', 'PROPERTIES'}:
                    a.tag_redraw()
        return True

    def draw(self, op, context):
        if (not self.pointer or context.region.as_pointer() != self.pointer[0]
                or context.window != type(op)._active_window or op.proc is None
                or op._stroke is not None or getattr(op, '_pending_stop', None)
                or not VV.object_allowed(context, op.ob)):
            return
        reg, rv, xy = context.region, context.region_data, self.pointer[1]
        anchor = None
        hovering = False
        if op._grab is None:
            result = sample(op, context, reg, rv, xy)
            if result is not None:
                self.depth = result[-1]
                hovering = True
            p = self.depth if self.depth is not None else (0., 0., 0.)
        else:
            if op._grab[2] != reg:
                return
            p = op._grab[1]
            if self.anchor is not None and self.anchor < len(op.ob.data.vertices):
                from bpy_extras.view3d_utils import location_3d_to_region_2d
                world = op.ob.matrix_world @ op.ob.data.vertices[self.anchor].co
                anchor = location_3d_to_region_2d(reg, rv, world)
        point = op.ob.matrix_world @ Vector(p)
        clip = rv.perspective_matrix @ point.to_4d()
        if clip.w <= 0:
            return
        pixels = self.radius_mm*.001 * reg.width*.5 * abs(rv.window_matrix[0][0]) / clip.w
        _circle(reg, xy, pixels, self.radius_mm, self.strength, op._grab is not None, hovering, anchor)


def _circle(region, xy, pixels, mm, strength, gripping, hovering, anchor):
    import blf
    import gpu
    from gpu_extras.batch import batch_for_shader
    from ..views import text_band
    x, y = xy
    color = (1., .48, .05, 1.) if gripping else (.05, .94, .88, 1.)
    if not gripping and not hovering:
        color = (.76, .82, .9, .6)
    blend, depth = gpu.state.blend_get(), gpu.state.depth_test_get()
    try:
        gpu.state.blend_set('ALPHA')
        gpu.state.depth_test_set('NONE')
        sh = gpu.shader.from_builtin('POLYLINE_UNIFORM_COLOR')
        sh.bind()
        sh.uniform_float('viewportSize', (region.width, region.height))
        ring = [(x + u*pixels, y + v*pixels, 0.) for u, v in _RING]
        batch = batch_for_shader(sh, 'LINE_STRIP', {'pos': ring})
        for width, col in ((4., (.015, .03, .05, .84)), (2., color)):
            sh.uniform_float('lineWidth', width)
            sh.uniform_float('color', col)
            batch.draw(sh)
        if anchor is not None:
            ax, ay = anchor
            # Use the displayed cloth vertex, not the cursor target, for feedback.
            if (ax-x)**2 + (ay-y)**2 > 4:
                line = batch_for_shader(sh, 'LINES', {'pos': [(ax, ay, 0.), (x, y, 0.)]})
                for width, col in ((3., (.03,.02,.01,.85)), (1.5, color)):
                    sh.uniform_float('lineWidth', width)
                    sh.uniform_float('color', col)
                    line.draw(sh)
            dot = [(ax + 3*u, ay + 3*v, 0.) for u, v in _RING[::6]]
            sh.uniform_float('lineWidth', 3.)
            sh.uniform_float('color', color)
            batch_for_shader(sh, 'LINE_STRIP', {'pos': dot}).draw(sh)
        text = f'{mm} mm  ·  {strength:.1f}×'
        blf.size(0, 14)
        w, h = blf.dimensions(0, text)
        tx = x + pixels + 10
        if tx+w+6 > region.width:
            tx = x - pixels - 10 - w
        tx = min(region.width - w - 6, max(6, tx))
        ty = min(region.height - h - 8, max(8, y - h*.5))
        text_band.draw(0, [(round(tx), round(ty), text, (1., 1., 1., 1.))])
    finally:
        gpu.state.depth_test_set(depth)
        gpu.state.blend_set(blend)

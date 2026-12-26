# SPDX-License-Identifier: GPL-3.0-or-later
"""Short-lived read cache for the AC9 handlers in ONE view or pixel pass.

Blender invokes a region's handlers in registration order. Open and close both
POST_VIEW and POST_PIXEL independently. This deliberately doesn't rely on frame
numbers, UI timers, depsgraph updates or the visibility of the overlays. Other
regions, operators, polls and worker threads always see fresh values.
"""
from functools import wraps
from threading import local

_local = local()
_handles = []


def _begin():
    import bpy
    ctx = bpy.context
    _local.scope = None
    if ctx.region and ctx.scene and ctx.view_layer:
        _local.scope = _Draw(ctx)


def _end():
    _local.scope = None


class _Draw:
    def __init__(self, ctx):
        self.ctx = ctx
        self.region = ctx.region
        self.scene = ctx.scene
        self.layer = ctx.view_layer
        self.memo = {}
        self.objects = None

    def index(self):
        # Only built for documents with enough pattern geometry to warrant it.
        # Linked libraries can have identical short names. Ask Blender for the
        # winner in those rare cases, just as scene.objects.get would.
        if self.objects is None:
            obs = self.scene.objects
            index = {}
            for ob in obs:
                name = ob.name
                index[name] = ob if name not in index else obs.get(name)
            self.objects = index
        return self.objects


def current():
    d = getattr(_local, 'scope', None)
    if d is not None:
        c = d.ctx
        if c.region == d.region and c.scene == d.scene and c.view_layer == d.layer:
            return d
    return None


def objects_for(scene):
    d = current()
    return d.objects if d is not None and scene == d.scene and d.objects is not None else scene.objects


def _key(x):
    return id(x) if isinstance(x, dict) else x


def once(fn):
    """Share only read-only results. Retain inputs until pass end to prevent id reuse."""
    @wraps(fn)
    def lookup(*args, **kw):
        d = current()
        if d is None:
            return fn(*args, **kw)
        key = (fn, tuple(map(_key, args)), tuple((k, _key(v)) for k, v in kw.items()))
        try:
            pair = d.memo.get(key)
        except TypeError:  # proxies with no stable hash must be read directly
            return fn(*args, **kw)
        if pair is None:
            value = fn(*args, **kw)
            pair = (value, args, kw)
            d.memo[key] = pair
        return pair[0]
    return lookup


def _markers(fn):
    import bpy
    if not bpy.app.background:
        for stage in ('POST_VIEW', 'POST_PIXEL'):
            _handles.append(bpy.types.SpaceView3D.draw_handler_add(fn, (), 'WINDOW', stage))


def start():
    unregister()
    _markers(_begin)


def finish():
    _markers(_end)


def unregister():
    import bpy
    _end()
    while _handles:
        try:
            bpy.types.SpaceView3D.draw_handler_remove(_handles.pop(), 'WINDOW')
        except (ValueError, ReferenceError, RuntimeError):
            pass


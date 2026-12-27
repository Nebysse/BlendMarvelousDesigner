# SPDX-License-Identifier: GPL-3.0-or-later
"""Transfer the other fit state before a drafting edit retires the solver mesh."""
import json

import bpy
import numpy as np

from .. import dress
from ..core import transfer
from ..operators import fit_state as fit
from . import mesh_buffers


def _fitted(context, g):
    # During placement the PC2 is disabled. Sample the frame which switching back
    # would reveal before garment_object retires the old cache modifier.
    result = fit._read(g, fit._RESULT)
    saved = json.loads(g.data[fit._HOLD])
    if not isinstance(saved, list) or not all(
            isinstance(row, list) and len(row) == 3 and isinstance(row[0], str)
            and isinstance(row[1], bool) and isinstance(row[2], bool) for row in saved):
        raise ValueError('动画缓存记录无法读取，保留现有网格')
    for name, viewport, _ in saved:
        if not viewport:
            continue
        mod = g.modifiers.get(name)
        if mod and mod.type == 'MESH_CACHE' and mod.cache_format == 'PC2':
            co = dress._pc2_frame(bpy.path.abspath(mod.filepath),
                                  context.scene.frame_current - mod.frame_start,
                                  generation=str(g.get('ac9_job_generation', '')) or None)
            if co is not None:
                return dress._valid_positions(co, len(g.data.vertices))
        raise ValueError('无法读取切回成衣所需的缓存帧，保留现有网格')
    return result


def project(context, g, base, spec, pat, idx, target, tris, rigid, reset, sources):
    """Return the inactive shape in mm, keyed by piece as for the displayed transfer."""
    ready = fit.is_ready(g)
    if ready:
        other = _fitted(context, g)
    elif fit._STAMP in g.data or fit._READY in g.data.attributes:
        other = fit._read(g, fit._READY)
    else:
        other = fit._legacy(g)
        if other is None:
            return None
    names = list(map(str, pat['names']))
    owner = g.data.attributes.get('ac9_piece')
    points = [pat[f'V{i}'] for i in range(len(names))]
    if (len(set(names)) != len(names) or not fit._same_layout(g, idx['flat'], idx['F'], names)
            or owner is None or owner.domain != 'FACE' or owner.data_type != 'INT'
            or not np.array_equal(mesh_buffers.owners(g.data, owner), idx['fp'])
            or not np.array_equal(idx['offs'], np.cumsum([0] + [len(v) for v in points[:-1]]))
            or not np.allclose(np.vstack(points), idx['flat'], atol=.002, rtol=0)):
        raise ValueError('纸样索引与服装快照不匹配，保留现有网格')
    # The pre-sewing pieces sit independently. Only the fitted state obeys sewn
    # followers when one piece grows or moves.
    mapped, _ = transfer.carry(base, spec, pat, idx, other.astype(float) * 1000.,
                               target, tris, rigid, reset=reset if ready else target['names'],
                               sources=sources)
    return ready, mapped


def pack(projected, names, pat, shown):
    """Check both sets of points before publishing a replacement mesh or result folder."""
    if projected is None:
        return None
    ready, mapped = projected
    for i, name in enumerate(names):
        if np.shape(mapped.get(name)) != (len(pat[f'V{i}']), 3):
            raise ValueError(f'{name} 缺少对应的服装快照，保留现有网格')
    other = dress._valid_positions(np.vstack([mapped[n] for n in names]) * .001, len(shown))
    current = dress._valid_positions(shown * .001, len(shown))
    return (current, other) if ready else (other, None)


def publish(g, states):
    if states is None:
        return
    initial, fitted = states
    fit.attach(g, initial)
    if fitted is not None:
        fit._write(g, fit._RESULT, fitted)
        g.data[fit._HOLD] = '[]'  # The remeshed garment has no compatible playback cache.

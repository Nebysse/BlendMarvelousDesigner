# SPDX-License-Identifier: GPL-3.0-or-later
"""Zhilan: sew garment patterns and dress avatars in Blender.

The garment spec (pieces, seams as edge + interval, placement) is JSON in a Text datablock
(store.py); the panels, the flat pattern objects and the overlay are all views of it.
"""
import importlib


def zhilan_companion_state(context):
    """Read-only integration; this never enables a tool or changes selection."""
    from .companion_state import snapshot
    return snapshot(context)


# Older integrations use this read-only entry point.
ac9_companion_state = zhilan_companion_state

try:
    import bpy  # noqa: F401
except ImportError:          # core/ is plain Python: tests import it without Blender
    bpy = None

if bpy is not None:
    if "companion_state" in locals():
        importlib.reload(companion_state)
    # F3 re-runs this file only; reloading _addon re-runs it too, and it reloads the rest in order
    if "_addon" in locals():
        importlib.reload(_addon)  # noqa: F821
    from . import _addon  # noqa: E402

    def register():
        # Legacy .blend files keep their original RNA properties. Only one
        # extension can own those properties and the associated panels.
        if hasattr(bpy.types.Scene, "ac9_cloth_sim"):
            raise RuntimeError("请先停用旧版 AC9 / 织岚（ac9_cloth_sim），再启用织岚。")
        _addon.register()

    def unregister():
        _addon.unregister()
AC9_GUIDANCE_BUILD = "35476177a9be5f5b96ae6fad206d152b7d74d6b2d336d780150418c7c42182bd"

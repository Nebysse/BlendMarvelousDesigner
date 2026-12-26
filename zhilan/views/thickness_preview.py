# SPDX-License-Identifier: GPL-3.0-or-later
"""Uniform display thickness for the active garment, independent of its fabric."""

# The regular fast-preview switch can hide a result's Solidify in the viewport.
# Remember that choice on its owner so a saved preview is reversible on reopen.
FAST_PREVIEW = '_zhilan_restore_fast_preview'
EXPORTED_SHELL = '_zhilan_exported_shell'


def draw(layout, context):
    props = context.scene.zhilan
    controls = layout.column(align=True)
    # In mesh Edit Mode the solver mesh is exposed and its groups are not writable.
    controls.enabled = context.mode != 'EDIT_MESH'
    controls.prop(props, 'thickness_preview', text="厚度预览", icon='MOD_SOLIDIFY', toggle=True)
    if props.thickness_preview:
        row = controls.row(align=True)
        row.prop(props, 'thickness_preview_mm', text="厚度 mm")
        row.prop(props, 'thickness_side', text="")


def exported_pieces(scene):
    """Separate rendered panels, including ones hidden by the sewing timeline."""
    return [ob for ob in scene.objects if ob.type == 'MESH'
            and isinstance(ob.get('paper_id'), str) and ob['paper_id']
            and type(ob.get('first_index')) is int and ob['first_index'] >= 0]


def can_manage(ob, name):
    """Do not add another shell to a manually thickened mesh."""
    shell = ob.modifiers.get(name)
    if shell is not None:
        return shell.type == 'SOLIDIFY'
    return not any(m.type == 'SOLIDIFY' for m in ob.modifiers)


def visibility(ob, modifier, preview):
    if preview:
        if not modifier.show_viewport:
            ob[FAST_PREVIEW] = True
            modifier.show_viewport = True
    elif ob.pop(FAST_PREVIEW, False):
        modifier.show_viewport = False


def refresh_exported(scene):
    """No active document. Use only the panel meshes identified by the exporter."""
    from ..dress import THICK_OFFSET
    from .placed_view import THICK_MOD, update_shell
    props = scene.zhilan
    for ob in exported_pieces(scene):
        if not ob.is_editable:
            continue
        shell = ob.modifiers.get(THICK_MOD)
        if not props.thickness_preview:
            if ob.pop(EXPORTED_SHELL, False) and shell and shell.type == 'SOLIDIFY':
                ob.modifiers.remove(shell)
            continue
        if not ob.get(EXPORTED_SHELL):
            # Never adopt a manually thickened export or touch its modifiers.
            if shell or any(m.type == 'SOLIDIFY' for m in ob.modifiers):
                continue
            ob[EXPORTED_SHELL] = True
        update_shell(ob, props.thickness_preview_mm, THICK_OFFSET[props.thickness_side])

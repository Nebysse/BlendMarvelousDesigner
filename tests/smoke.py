# SPDX-License-Identifier: GPL-3.0-or-later
"""Run in an isolated Blender user profile after extension install-file --enable."""
from importlib import import_module
from pathlib import Path
import tempfile
import sys
from xml.etree import ElementTree

import addon_utils
import bpy
import numpy as np

PACKAGE = "bl_ext.user_default.zhilan"


def check_registration():
    assert addon_utils.check(PACKAGE) == (True, True)
    addon = bpy.context.preferences.addons[PACKAGE]
    assert addon.module == PACKAGE and hasattr(addon.preferences, "simulation_work_dir")
    assert type(addon.preferences).__module__ == PACKAGE + ".dress"
    assert hasattr(bpy.types.Scene, "zhilan_measure")
    assert hasattr(bpy.types, "ZHILAN_PT_precision")
    for name in ("dress", "toggle_manual_drag", "fit_switch", "design_view", "sync_wardrobe", "work_screen", "add_shape",
                 "part_view", "part_edit", "part_menu",
                 "split_outline", "curve_edge", "allowance", "cut_svg", "mesh_budget", "mesh_budget_preview", "agent_command"):
        operator = getattr(bpy.ops.zhilan, name)
        assert operator.get_rna_type().identifier == "ZHILAN_OT_" + name


def check_pattern():
    sp, outlines = import_module(PACKAGE + ".store").get(bpy.context)
    assert bpy.context.scene.zhilan.spec_text.name.startswith("Zhilan_Spec")
    assert len(sp["pieces"]) == 3 and len(sp["pieces"][0]["edges"]) == 7
    np.testing.assert_allclose(outlines["前片"].L, 320, atol=0.001)
    assert sp["pieces"][0]["seam_allowance_mm"] == 10
    assert all("seam_allowance_mm" not in pc for pc in sp["pieces"][1:])


def exercise_collections():
    context = bpy.context
    parts = import_module(PACKAGE + ".operators.parts")
    ui = import_module(PACKAGE + ".ui.parts")
    view, edit = bpy.ops.zhilan.part_view, bpy.ops.zhilan.part_edit

    def current():
        return parts.document(context)

    def group(title):
        return next(k for k, g in current().groups.items() if g["name"] == title)

    original = current().owner.as_string()
    assert view(action="COLLAPSE") == {'FINISHED'}
    assert view(action="SELECT", group=group("衣身")) == {'FINISHED'}
    assert current().selected == {"前片", "后片"}
    assert view(action="REVEAL") == {'FINISHED'}
    assert group("衣身") in current().opened
    assert edit(action="ADD", title="上衣") == {'FINISHED'}
    assert edit(action="ADD", group=group("上衣"), title="子集合") == {'FINISHED'}
    assert edit(action="MOVE", group=group("子集合")) == {'FINISHED'}
    assert edit(action="RENAME", group=group("子集合"), title="内衬") == {'FINISHED'}
    assert edit(action="PARENT", group=group("内衬"), target=group("衣身")) == {'FINISHED'}
    assert edit(action="REMOVE", group=group("上衣")) == {'FINISHED'}
    assert view(action="EYE", group=group("内衬"), piece="后片") == {'FINISHED'}
    assert current().hidden == {"后片"}
    assert view(action="SOLO", group=group("衣身")) == {'FINISHED'}
    assert current().hidden == {"领片"}
    assert view(action="SOLO", group=group("衣身")) == {'FINISHED'}
    assert current().hidden == {"后片"}
    assert view(action="SHOW") == {'FINISHED'}
    assert not current().hidden
    assert view(action="COLLAPSE") == {'FINISHED'}
    assert [row[3] for row in ui._lines(current(), "前片")] == ["衣身", "内衬", "前片"]
    assert current().owner.as_string() == original


def exercise_ops(folder):
    ops = bpy.ops.zhilan
    context = bpy.context
    store = import_module(PACKAGE + ".store")
    tools = import_module(PACKAGE + ".tools.draft_tool")
    geometry = import_module(PACKAGE + ".core.precision")
    overlay = import_module(PACKAGE + ".views.overlay")
    undo = import_module(PACKAGE + ".runtime.undo_guard")
    dress = import_module(PACKAGE + ".dress")
    assert ops.add_shape(kind="RECT", width=100, height=60, piece_name="前片") == {'FINISHED'}
    tools.select_edge(context, "前片", "E1")
    tools.select_edge(context, "前片", "E2", extend=True)
    sp, _ = store.get(context)
    a, b = tools.selected_edges(sp)
    assert geometry.edge_angle(sp, *a[:2], *b[:2]) == (90.0, True)
    tools.select_edge(context, "前片", "E1")
    assert ops.split_outline(mode="EVEN", parts=4) == {'FINISHED'}
    before = undo.fingerprint()
    mesh_key = dress._build_key(store.get(context)[0], 10)
    assert ops.allowance(width=10, all_pieces=True) == {'FINISHED'}
    assert undo.fingerprint() != before
    assert dress._build_key(store.get(context)[0], 10) == mesh_key
    sp, outlines = store.get(context)
    np.testing.assert_allclose([e[1] for e in list(outlines["前片"].edges.values())[:4]], [25] * 4)
    np.testing.assert_allclose(np.ptp(overlay._build(context, sp, outlines)["cut_lines"], axis=0),
                               [0.12, 0.08, 0], atol=1e-6)
    svg = folder / "纸样.svg"
    assert ops.cut_svg(filepath=str(svg)) == {'FINISHED'}
    doc = ElementTree.parse(svg).getroot()
    assert (doc.get("width"), doc.get("height")) == ("122mm", "82mm")
    target = dict(piece="前片", edge="E3")
    assert ops.curve_edge(**target, mode="FIT") == {'FINISHED'}
    assert ("前片", "E3", 0) in tools.shown_handles(store.get(context)[0])
    assert ops.curve_edge(**target, mode="BEND", rise=12) == {'FINISHED'}
    sp, outlines = store.get(context)
    assert outlines["前片"].L > 320
    cut = overlay._build(context, sp, outlines)["cut_lines"]
    assert abs(np.ptp(cut, axis=0)[1] - 0.092) < 0.0001
    assert ops.cut_svg(filepath=str(svg)) == {'FINISHED'}
    assert abs(float(ElementTree.parse(svg).getroot().get("height")[:-2]) - 94) < 0.1
    assert ops.curve_edge(**target, mode="HANDLES", start=(-20, 8), end=(15, 6)) == {'FINISHED'}
    assert ops.curve_edge(**target, mode="STRAIGHT") == {'FINISHED'}
    assert ops.add_shape(kind="TRAPEZOID", width=100, top_width=70, height=120,
                         offset=20, piece_name="后片") == {'FINISHED'}
    assert ops.split_outline(piece="后片", edge="E1", mode="STEP", distance=30) == {'FINISHED'}
    sp, outlines = store.get(context)
    np.testing.assert_allclose([e[1] for e in list(outlines["后片"].edges.values())[:4]], [30, 30, 30, 10])
    assert ops.add_shape(kind="ELLIPSE", width=60, height=30, piece_name="领片") == {'FINISHED'}
    assert ops.allowance(width=5) == {'FINISHED'}
    assert store.get(context)[0]["pieces"][-1]["seam_allowance_mm"] == 5
    assert ops.allowance(width=0) == {'FINISHED'}
    check_pattern()
    api = import_module(PACKAGE + ".api")
    ins = api.execute({"version":1, "action":"inspect"})
    assert ins["ok"], ins
    rev = ins["result"]["revision"]
    updates = [{"piece":"前片", "mesh":{"mode":"faces", "faces":400}},
               {"piece":"后片", "mesh":{"mode":"distance", "mm":20}}]
    plan = api.execute({"version":1,"action":"plan_mesh","revision":rev,"updates":updates})
    assert plan["ok"], plan
    assert "mesh_target_faces" not in store.get(context)[0]["pieces"][0]
    bad = api.execute({"version":1,"action":"apply_mesh","revision":rev,
                      "updates": updates + [{"piece":"不存在","mesh":{"mode":"inherit"}}]})
    assert not bad["ok"] and api.execute({"version":1,"action":"inspect"})["result"]["revision"] == rev
    apply = api.execute({"version":1,"action":"apply_mesh","revision":rev,"updates":updates})
    assert apply["ok"], apply
    assert not api.execute({"version":1,"action":"apply_mesh","revision":rev,"updates":updates})["ok"]
    assert ops.mesh_budget(piece="领片", mode="distance", mm=4) == {'FINISHED'}
    pr = api.execute({"version":1,"action":"preview_mesh"})
    assert pr["ok"], pr
    rows = {x["piece"]: x for x in pr["result"]["pieces"]}
    assert rows["前片"]["valid"] and rows["后片"]["valid"] and rows["领片"]["valid"], pr
    assert rows["后片"]["effective_mm"] == 20 and rows["领片"]["effective_mm"] == 4
    assert abs(rows["前片"]["actual_faces"]-400) < 160, rows
    assert api.preview_cache(context)
    import json
    assert ops.agent_command(request_json=json.dumps({"version":1,"action":"inspect"})) == {'FINISHED'}
    assert json.loads(context.window_manager["zhilan_agent_result"])["ok"]
    print("AGENT_MESH", json.dumps(rows, ensure_ascii=False))
    ins = api.execute({"version":1,"action":"inspect"})["result"]
    setting = api.execute({"version":1,"action":"configure_simulation","revision":ins["revision"],
                           "settings":{"backend":"CPU","quality":"QUICK","gravity":False}})
    assert setting["ok"] and setting["result"]["simulation"]["backend"] == "CPU", setting
    assert not api.execute({"version":1,"action":"start_simulation","revision":ins["revision"]})["ok"]
    for invalid in ([], ["missing"], "Front", [None]):
        result = api.execute({"version":1, "action":"start_simulation", "revision":ins["revision"],
                              "pieces":invalid, "max_steps":1})
        assert not result["ok"], result
    seam_req = {"version":1,"action":"add_boundary_seam","revision":ins["revision"],
                "a":{"piece":"前片","from":["E3",0],"to":["E3",1],"dir":1},
                "b":{"piece":"后片","from":["E3",1],"to":["E3",0],"dir":-1}}
    seam = api.execute(seam_req)
    assert seam["ok"] and seam["result"]["seam_id"], seam
    assert api.preview_cache(context) is None
    seam_req["revision"] = seam["result"]["revision"]
    assert not api.execute(seam_req)["ok"]
    pre = api.execute({"version":1,"action":"preview_mesh"})
    assert pre["ok"] and not pre["result"]["invalid_pieces"] and pre["result"]["stitches"] > 10, pre
    print("SEAM_BUDGET", pre["result"]["stitches"])
    state = api.execute({"version":1,"action":"set_piece_state","revision":seam["result"]["revision"],
                         "piece":"领片","state":"freeze","solo":True})
    assert state["ok"] and state["result"]["pieces"][-1]["state"] == "freeze",state
    state = api.execute({"version":1,"action":"set_piece_state","revision":state["result"]["revision"],
                         "piece":"领片","state":"active","solo":True})
    assert state["ok"], state
    exercise_collections()
    path = str(folder / "织岚制版测试.blend")
    assert bpy.ops.wm.save_as_mainfile(filepath=path, copy=True, relative_remap=False) == {'FINISHED'}
    assert bpy.ops.wm.open_mainfile(filepath=path, load_ui=False) == {'FINISHED'}
    check_pattern()
    parts = import_module(PACKAGE + ".operators.parts")
    doc = parts.document(context)
    group = next(g for g in doc.groups.values() if g["name"] == "内衬")
    assert set(group["pieces"]) == {"前片", "后片"}
    assert doc.groups[group["parent"]]["name"] == "衣身"
    assert ops.part_edit(action="RESET") == {'FINISHED'}
    assert parts.GROUPS not in doc.owner


def main():
    check_registration()
    native = import_module(PACKAGE + ".core.perf_native")
    if sys.platform == "win32":
        assert native.available(), native.status()
    else:
        print("Optional Windows numeric kernel:",native.status())
    assert bpy.context.scene.zhilan.nedo_backend in ("GPU", "CPU")
    screen = import_module(PACKAGE + ".ui.work_screen")
    with bpy.data.libraries.load(screen.FILE) as (src, _):
        assert screen.TEMPLATE_NAME in src.workspaces
    with bpy.data.libraries.load(screen.AVATAR_FILE) as (src, _):
        assert screen.AVATAR_COLLECTION in src.collections
    with tempfile.TemporaryDirectory() as tmp:
        exercise_ops(Path(tmp))
        errors = []
        addon_utils.disable(PACKAGE, handle_error=errors.append)
        assert not errors and not addon_utils.check(PACKAGE)[1], errors
        assert not hasattr(bpy.types.Scene, "zhilan")
        addon_utils.enable(PACKAGE, handle_error=errors.append)
        assert not errors, errors
        check_registration()
        check_pattern()
    print("Zhilan Blender smoke test passed")


if __name__ == "__main__":
    main()

# SPDX-License-Identifier: GPL-3.0-or-later
"""Version 1 Agent interface. Call on Blender's main thread; no GUI selection for mesh edits.
Only explicit actions; no external service, arbitrary evaluation, or implicit file save.
"""
import hashlib
import json
import math
import bpy
from . import store
from .core import mesh_budget as MB, spec as S

VERSION = 1
_PREVIEW = {}


def _doc(context):
    t = store.text(context)
    if t is None:
        raise ValueError("No active pattern")
    body = t.as_string()
    spec = S.loads(body)
    p = context.scene.zhilan
    revision = hashlib.sha256((t.name + "\0" + str(float(p.mesh_size)) + "\0" + body).encode()).hexdigest()
    return spec, revision


def _idle(context):
    from . import dress
    if dress.ZHILAN_OT_SimDress.running() or dress.retired_running():
        raise ValueError("Stop simulation before changing mesh topology")
    if context.scene.zhilan.nedo_flat_object:
        raise ValueError("Exit flat-object mode before editing pattern budgets")


def _cache_key(context):
    return (store.GEN[0], store._cache.get("key"), context.scene.zhilan.spec_text,
            float(context.scene.zhilan.mesh_size))


def preview_cache(context):
    # Drawing must never hash the entire Text or triangulate.
    key = _cache_key(context)
    return _PREVIEW.get("rows") if _PREVIEW.get("key") == key else None


def _actual(context, spec, revision, limit):
    from . import dress
    _idle(context)
    rows = MB.summary(spec, context.scene.zhilan.mesh_size)
    total = sum(r["estimated_faces"] for r in rows)
    if total > limit:
        raise ValueError(f"Estimated {total} triangles exceeds preview limit {limit}; coarsen first")
    # Real production mesher and Blender CDT, retaining seam constraints.
    if not any(r["effective_mm"] is not None for r in rows):
        raise ValueError("No enabled pieces to mesh")
    pat, report = dress._build_cached(spec, context.scene.zhilan.mesh_size)
    tris, bad = dress.triangulate(pat)
    actual = {str(n): {"actual_faces": len(tris[i]), "vertices": len(pat[f"V{i}"]),
                       "valid": str(n) not in bad}
              for i, n in enumerate(pat["names"])}
    for row in rows:
        row.update(actual.get(row["piece"], {"actual_faces": 0, "vertices": 0, "valid": None}))
    # Exact count is measured, not silently substituted for the estimate.
    _PREVIEW.clear()
    store.get(context)  # sync the text cache before publishing exact counts
    _PREVIEW.update(key=_cache_key(context), rows=actual)
    return {"revision": revision, "pieces": rows, "total_faces": sum(r["actual_faces"] for r in rows),
            "stitches": len(pat["stitch"]), "invalid_pieces": bad, "report": report}


def _read(context, spec, revision):
    p = context.scene.zhilan
    from . import dress
    return {"revision": revision, "document": store.text(context).name, "garment": spec["name"],
            "default_mm": float(p.mesh_size), "pieces": MB.summary(spec, p.mesh_size),
            "seams": [{"id": s["id"], "a": s["a"], "b": s["b"], "enabled": s.get("enabled", True), "gather_side": s.get("gather_side", "none")}
                      for s in spec["seams"]],
            "edges": {x["name"]: [e["id"] for e in x["edges"]] for x in spec["pieces"]},
            "simulation": {"backend": p.nedo_backend, "quality": p.nedo_mode,
                           "gravity": bool(p.live_gravity), "floor": bool(p.floor),
                           "body_recovery_mm": float(p.nedo_body_recovery_mm),
                           "auto_sync": bool(p.wardrobe_auto_sync),
                           "wardrobe_status": context.scene.get("zhilan_wardrobe_status", ""),
                           "active_pieces": getattr(dress.ZHILAN_OT_SimDress._active_instance, 'local', None),
                           "running": dress.ZHILAN_OT_SimDress.running(),
                           "status": p.dress_status}}


def _check_keys(request, required=(), optional=()):
    extra = set(request) - {"version", "action", *required, *optional}
    missing = set(required) - set(request)
    if extra or missing:
        raise ValueError(f"Unexpected fields {sorted(extra)}; missing fields {sorted(missing)}")


def _revision(request, current):
    if request["revision"] != current:
        raise ValueError("Stale document revision; inspect again before editing")


def _boundary_side(spec, side):
    if not isinstance(side, dict) or set(side) != {"piece", "from", "to", "dir"}:
        raise ValueError("Boundary side requires piece, from, to, dir")
    name = side["piece"]
    pieces = S.piece_index(spec)
    if not isinstance(name, str) or name not in pieces:
        raise ValueError(f"Unknown seam piece: {name!r}")
    if not pieces[name].get("enabled", True):
        raise ValueError("Enable both pieces before adding a seam")
    if type(side["dir"]) is not int or side["dir"] not in (-1, 1):
        raise ValueError("dir must be 1 or -1")
    outline = S.Outline(pieces[name])
    for key in ("from", "to"):
        pair = side[key]
        if (not isinstance(pair, list) or len(pair) != 2 or not isinstance(pair[0], str) or
                pair[0] not in outline.edges or type(pair[1]) not in (int, float) or
                not math.isfinite(pair[1]) or not 0 <= pair[1] <= 1):
            raise ValueError("Boundary endpoints are [edge_id, t in 0..1]")
    if abs(outline.span(side)) < 0.001:
        raise ValueError("Seam side must have nonzero length")
    return dict(side)


def execute(request, context=None):
    """Return JSON-compatible result envelope. Invalid requests do not mutate the document."""
    context = context or bpy.context
    try:
        if not isinstance(request, dict) or type(request.get("version")) is not int or request["version"] != VERSION:
            raise ValueError("Set version=1")
        action = request.get("action")
        spec, revision = _doc(context)
        if action in ("inspect", "pattern"):
            _check_keys(request)
            result = _read(context, spec, revision) if action == "inspect" else {"revision": revision, "spec": spec}
        elif action in ("plan_mesh", "apply_mesh"):
            _check_keys(request, ("revision", "updates"))
            _revision(request, revision)
            _idle(context)
            proposal = MB.plan(spec, request["updates"])
            if action == "apply_mesh":
                owner = store.edit_owner(context)
                # The stored Text remains the single source of truth; save once, not one mutation per piece.
                _, note = store.commit(context, proposal, seams=False, owner=owner)
                spec, revision = _doc(context)
                result = _read(context, spec, revision)
                if note:
                    result["warning"] = note
            else:
                result = {"revision": revision, "pieces": MB.summary(proposal, context.scene.zhilan.mesh_size)}
        elif action == "preview_mesh":
            _check_keys(request, optional=("limit",))
            limit = request.get("limit", 200_000)
            if type(limit) is not int or not 1 <= limit <= 500_000:
                raise ValueError("limit must be an integer between 1 and 500000")
            result = _actual(context, spec, revision, limit)
        elif action == "add_boundary_seam":
            _check_keys(request, ("revision", "a", "b"))
            _revision(request, revision)
            _idle(context)
            from .core import seam_twin, seam_edit
            a, b = _boundary_side(spec, request["a"]), _boundary_side(spec, request["b"])
            if a == b:
                raise ValueError("A seam cannot connect a side to itself")
            existing = {s["id"] for s in spec["seams"]}
            i = 1
            while f"U{i}" in existing:
                i += 1
            seam = {"id": f"U{i}", "a": a, "b": b, "source": "user", "check": "", "enabled": True}
            if seam_edit.duplicates(spec, seam):
                raise ValueError("That seam already exists")
            spec["seams"].append(seam)
            mirrored = seam_twin.mirror_added(spec, [seam["id"]])[0]
            _, note = store.commit(context, spec, owner=store.edit_owner(context))
            spec, revision = _doc(context)
            result = _read(context, spec, revision)
            result.update(seam_id=seam["id"], mirrored_seams=mirrored)
            if note:
                result["warning"] = note
        elif action == "set_seam_gather":
            _check_keys(request, ("revision", "seam", "side"))
            _revision(request, revision)
            _idle(context)
            from .core import gather
            gather.set_side(spec, request["seam"], request["side"])
            _, note = store.commit(context, spec, owner=store.edit_owner(context))
            spec, revision = _doc(context)
            result = _read(context, spec, revision)
            if note:
                result["warning"] = note
        elif action == "set_global_distance":
            _check_keys(request, ("revision", "mm"))
            _revision(request, revision)
            _idle(context)
            _, mm = MB.validate_setting({"mode": "distance", "mm": request["mm"]})
            context.scene.zhilan.mesh_size = mm
            spec, revision = _doc(context)
            result = _read(context, spec, revision)
        elif action == "set_piece_state":
            _check_keys(request, ("revision", "piece", "state"), ("solo",))
            _revision(request, revision)
            _idle(context)
            name, state = request["piece"], request["state"]
            if not isinstance(name, str) or name not in S.piece_index(spec) or state not in S.PIECE_STATES:
                raise ValueError("Unknown piece or state; use active, freeze, off_all")
            solo = request.get("solo", False)
            if type(solo) is not bool:
                raise ValueError("solo must be a boolean")
            status = bpy.ops.zhilan.piece_state('EXEC_DEFAULT', scope="PIECE", piece=name, state=state, solo=solo)
            if 'FINISHED' not in status:
                raise ValueError("Piece state operator cancelled")
            spec, revision = _doc(context)
            result = _read(context, spec, revision)
        elif action == "configure_simulation":
            _check_keys(request, ("revision", "settings"))
            _revision(request, revision)
            _idle(context)
            p = context.scene.zhilan
            options = {"backend": ("nedo_backend", ("CPU", "GPU")),
                       "quality": ("nedo_mode", ("QUICK", "BALANCED")),
                       "gravity": ("live_gravity", (True, False)),
                       "floor": ("floor", (True, False)),
                       "auto_sync": ("wardrobe_auto_sync", (True, False))}
            settings = request["settings"]
            if not isinstance(settings, dict) or not settings or set(settings) - (set(options)|{"body_recovery_mm"}):
                raise ValueError("Unknown simulation setting")
            for k, value in settings.items():
                if k=="body_recovery_mm":
                    if type(value) not in (float,int) or not math.isfinite(value) or not 0<=value<=30:
                        raise ValueError("body_recovery_mm must be 0–30")
                    continue
                _, choices = options[k]
                if type(value) is not type(choices[0]) or value not in choices:
                    raise ValueError(f"Invalid {k}: {value!r}")
            for k, value in settings.items():
                setattr(p, "nedo_body_recovery_mm" if k == "body_recovery_mm" else options[k][0], value)
            result = _read(context, spec, revision)
        elif action in ("start_simulation", "stop_simulation"):
            from . import dress
            start = action == "start_simulation"
            _check_keys(request, ("revision",) if start else (), ("pieces", "max_steps") if start else ())
            run = dress.ZHILAN_OT_SimDress
            if action == "stop_simulation":
                if run.running():
                    run.request_stop(context)
                result = {"stop_requested": bool(run.running()), "running": run.running()}
            else:
                _revision(request, revision)
                _idle(context)
                steps = request.get("max_steps", 0)
                if type(steps) is not int or not 0 <= steps <= 2147483647:
                    raise ValueError("max_steps must be a nonnegative integer")
                local = "pieces" in request
                names = json.dumps(request["pieces"], ensure_ascii=False) if local else ""
                if local:
                    dress.selected_sim_pieces(context, names)
                mode = "LOCAL" if local else "LIVE"
                kwargs = dict(mode=mode, button=mode, pieces_json=names, max_steps=steps)
                if bpy.app.background and not steps:
                    raise ValueError("Background simulation requires positive max_steps")
                window = context.window
                area = next((a for a in window.screen.areas if a.type == 'VIEW_3D'), None) if window else None
                if not area and not bpy.app.background:
                    raise ValueError("Open a 3D View before starting")
                override = {} if bpy.app.background else dict(window=window, area=area,
                    region=next(r for r in area.regions if r.type == 'WINDOW'))
                with context.temp_override(**override):
                    if not bpy.ops.zhilan.dress.poll():
                        raise ValueError("A placed pattern and any required body guides must exist")
                    status = bpy.ops.zhilan.dress('EXEC_DEFAULT', **kwargs)
                result = {"operator_status": sorted(status), "running": run.running()}
                if 'CANCELLED' in status:
                    raise ValueError("Simulation was not started: " + str(context.scene.zhilan.dress_status))
        else:
            raise ValueError(f"Unknown action: {action!r}")
        return {"version": VERSION, "ok": True, "action": action, "result": result}
    except Exception as exc:
        return {"version": VERSION, "ok": False, "action": request.get("action") if isinstance(request, dict) else None,
                "error": str(exc), "error_type": type(exc).__name__}


def execute_json(request_json, context=None):
    try:
        request = json.loads(request_json)
    except (TypeError, ValueError) as exc:
        return json.dumps({"version": VERSION, "ok": False, "error": str(exc)}, ensure_ascii=False)
    return json.dumps(execute(request, context), ensure_ascii=False, allow_nan=False)

# SPDX-License-Identifier: GPL-3.0-or-later
"""Explicit gathered seam edge rest lengths for the CPU solver.
Physical paper geometry and seam correspondence remain unchanged. Only unresolved
micro-gathers at the longer, explicitly identified sewing edge are homogenized.
"""
import numpy as np
from . import spec as S


def set_side(spec, seam_id, side):
    seam = next((s for s in spec["seams"] if s["id"] == seam_id), None)
    if seam is None:
        raise ValueError("Unknown seam")
    if side == "none":
        seam.pop("gather_side", None)
        return
    if side not in ("a", "b") or seam["a"]["piece"] == seam["b"]["piece"]:
        raise ValueError("Gather requires a seam between different pieces; choose a or b")
    other = "b" if side == "a" else "a"
    long = S.side_length(spec, seam[side])
    short = S.side_length(spec, seam[other])
    if short <= .001 or not 1.02 <= long / short <= 5.0:
        raise ValueError("The gathered side must be 1.02–5 times the other side's length")
    seam["gather_side"] = side


def edges(spec, pat, arrays):
    """Return global [long_vertex_a, long_vertex_b, short_rest_mm] for active authored gather seams."""
    marked = {s["id"]: s for s in spec["seams"] if s.get("gather_side") in ("a", "b") and s.get("enabled", True)}
    if not marked:
        return []
    names = arrays.names
    part = np.repeat(np.arange(len(names)), np.diff(np.r_[arrays.offsets,len(arrays.flat)]))
    by = {}
    for (a,b), sid in zip(arrays.stitches, pat["stitch_seam"]):
        sid = str(sid)
        s = marked.get(sid)
        if s is None:
            continue
        long_name = s[s["gather_side"]]["piece"]
        if names[part[a]] != long_name:
            a,b=b,a
        if names[part[a]] != long_name or part[a]==part[b]:
            raise ValueError(f"Gather seam {sid}: invalid vertex correspondence")
        by.setdefault(sid,{})[int(a)] = int(b)
    F = arrays.triangles
    all_edges = np.unique(np.sort(np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1),axis=0)
    rests={}
    for sid, mapping in by.items():
        for a,b in all_edges:
            a,b=int(a),int(b)
            if a not in mapping or b not in mapping:
                continue
            short=float(np.linalg.norm(arrays.flat[mapping[a]]-arrays.flat[mapping[b]]))
            long=float(np.linalg.norm(arrays.flat[a]-arrays.flat[b]))
            # A corner merged with another seam may have coincident matched samples.
            # Never collapse a zero-length physical edge or extrapolate beyond tested ratio.
            if long<=1.e-8 or short<.2*long or short>=.98*long:
                continue
            key=(a,b)
            if key in rests and abs(rests[key]-short)>1.e-4:
                raise ValueError(f"Gather seam {sid}: conflicting gathered edge")
            rests[key]=short
    return [[a,b,r] for (a,b),r in sorted(rests.items())]

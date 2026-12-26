# SPDX-License-Identifier: GPL-3.0-or-later
"""Generate a real mixed-resolution pattern sample and verify CDT and seam correspondence."""
from pathlib import Path
import json
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from zhilan.core import spec as S, precision, mesh_budget as MB, pattern_build
from zhilan import dress

sp = S.new_spec("混合网格验证")
a = precision.add_shape(sp, "TRAPEZOID", (0, 0), 200, 160, top_width=140, name="前片")
b = precision.add_shape(sp, "RECT", (275, 0), 200, 160, name="后片")
c = precision.add_shape(sp, "RECT", (485, 0), 100, 35, name="领片")
sp["seams"] = [{"id":"U1","source":"user","a":{"piece":a,"from":["E2",0],"to":["E2",1],"dir":1},
                   "b":{"piece":b,"from":["E4",1],"to":["E4",0],"dir":-1}}]
sp = MB.plan(sp, [{"piece":a,"mesh":{"mode":"faces","faces":450}},
                  {"piece":b,"mesh":{"mode":"distance","mm":20}},
                  {"piece":c,"mesh":{"mode":"distance","mm":4}}])
pat,_ = pattern_build.build(sp,8.5)
tris,bad = dress.triangulate(pat)
assert not bad,bad
assert len(pat["stitch"]) > 10 and len(set(pat["stitch"][:,1])) == len(pat["stitch"])
rows=MB.summary(sp,8.5)
for i,r in enumerate(rows):
    r.update(actual_faces=len(tris[i]),vertices=len(pat[f"V{i}"]))
assert rows[1]["finer_sewn_neighbors"] == [a],rows
assert abs(rows[0]["actual_faces"]-450) < 150,rows
print("MIXED_BUDGET_REAL",json.dumps(rows,ensure_ascii=False),len(pat["stitch"]))
out = Path(__file__).resolve().parents[1]/"build"/"mesh_budget_example.npz"
out.parent.mkdir(exist_ok=True)
np.savez(out, names=pat["names"], stitches=pat["stitch"], rows=json.dumps(rows,ensure_ascii=False),
         **{f"V{i}":pat[f"V{i}"] for i in range(3)}, **{f"T{i}":tris[i] for i in range(3)})

# SPDX-License-Identifier: GPL-3.0-or-later
"""Tailor's checks: actual seam attachment, hem coverage, radial layer nesting and avatar contact."""
from pathlib import Path
import json,sys
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
root=Path(__file__).resolve().parents[1]/"build/ruffle_bench"
for d in sorted(root.glob("full_8_rows*")):
    if not (d/"result.json").exists():continue
    r=json.loads((d/"result.json").read_text());info=json.loads((d/"piece_info.json").read_text())
    m=np.load(d/"scene.idx.npz");av=np.load(d/"avatar.npz");frames=np.load(d/"s1/frames.npy")
    off=np.r_[m["offs"],len(m["Xinit"])]
    F=m["F"];names=r["pieces"];v=frames[-1].astype(float)
    by={n:i for i,n in enumerate(names)}
    parts=np.repeat(np.arange(len(names)),np.diff(off))
    bt=BVHTree.FromPolygons(av["body_co"].tolist(),av["body_tri"].tolist(),all_triangles=True)
    inside=[]
    for k,p in enumerate(v):
        q=Vector(p);near,normal,_,_=bt.find_nearest(q)
        signed=(q-near).dot(normal)*1000
        if signed<-.5:inside.append({"vertex":k,"piece":names[parts[k]],"depth_mm":round(-signed,4)})
    pairs=[]
    for i in range(1,8):
        a,b=i,i+1
        upper=[by[n] for n in names if info[n].get("row")==a]
        lower=[by[n] for n in names if info[n].get("row")==b]
        lowerf=F[np.isin(parts[F[:,0]],lower)]
        tree=BVHTree.FromPolygons(v.tolist(),lowerf.tolist(),all_triangles=True)
        over=0;tested=0;max_depth=0
        for q in v[np.isin(parts,upper)]:
            direction=Vector((q[0],q[1]+.047,0));rad=direction.length
            if rad<1.e-8:continue
            direction.normalize();center=Vector((0,-.047,q[2]))
            near,_,_,_=tree.ray_cast(center+direction*2,-direction,2)
            if near is None:continue
            tested+=1
            dep=(near-center).dot(direction)-rad
            if dep>.0005:over+=1;max_depth=max(max_depth,dep)
        coverage=[]
        for side in ("front","back"):
            na=f"R{a:02d}_{side}";nb=f"R{b:02d}_{side}"
            ia,ib=by[na],by[nb];pa,pb=info[na],info[nb]
            va,vb=m["flat"][off[ia]:off[ia+1]],m["flat"][off[ib]:off[ib+1]]
            hem=np.abs(va[:,1]-pa["offset"][1])<.01
            top=np.abs(vb[:,1]-pb["offset"][1]-pb["height"])<.01
            ua=(va[hem,0]-pa["offset"][0])/pa["half_width"]+.5
            ub=(vb[top,0]-pb["offset"][0])/pb["half_width"]+.5
            za=v[off[ia]:off[ia+1]][hem,2];zb=v[off[ib]:off[ib+1]][top,2]
            order=np.argsort(ub)
            cover=(np.interp(ua,ub[order],zb[order])-za)*1000
            coverage.extend(cover.tolist())
        coverage=np.asarray(coverage)
        pairs.append(dict(pair=f"R{a:02d}/R{b:02d}",radially_inside=over,radially_tested=tested,
                          max_radial_depth_mm=1000*max_depth,hem_cover_median_mm=float(np.median(coverage)),
                          hem_cover_min_mm=float(coverage.min()),hem_cover_ratio=float(np.mean(coverage>0))))
    output=dict(case=d.name,body_violation_detail=inside,adjacent_layers=pairs)
    (d/"tailor_fit.json").write_text(json.dumps(output,indent=2),encoding="utf8")
    print(d.name,"body",inside,"radial",sum(x["radially_inside"] for x in pairs),"tested",sum(x["radially_tested"] for x in pairs),
          "hem cover",[(x["pair"],round(x["hem_cover_ratio"],2)) for x in pairs],flush=True)

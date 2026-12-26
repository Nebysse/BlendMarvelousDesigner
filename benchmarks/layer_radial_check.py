# SPDX-License-Identifier: GPL-3.0-or-later
"""Complement BVH overlap with static radial nesting checks on the skirt fixtures."""
from pathlib import Path
import os,json,sys
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
root=Path(__file__).resolve().parents[1]
folder=Path(os.environ.get("ZHILAN_BENCH_OUT",root/"build/cpu_garment_benchmarks"))
for d in folder.iterdir():
    if not (d/"result.json").exists():continue
    r=json.loads((d/"result.json").read_text())
    c=json.loads((d/"s1/config.json").read_text())
    levels=sorted(set(c["layers"].values()))
    if len(levels)<2:continue
    m=np.load(d/"scene.idx.npz");F=m["F"];offs=np.r_[m["offs"],len(m["Xinit"])]
    frames=np.load(d/"s1/frames.npy")
    part=np.repeat(np.arange(len(offs)-1),np.diff(offs));group=np.array([c["layers"][n] for n in r["pieces"]])[part]
    for h in r["history"]:
        x=frames[h["frame"]].astype(float)
        total=0;tested=0;depth=0.
        for i,l in enumerate(levels[:-1]):
            f=F[group[F[:,0]]==l]
            tree=BVHTree.FromPolygons(x.tolist(),f.tolist(),all_triangles=True)
            for q in x[group==levels[i+1]]:
                u=Vector((q[0],q[1]+.047,0));rad=u.length
                if rad<1e-8:continue
                u.normalize();center=Vector((0,-.047,q[2]))
                hit,_,_,_=tree.ray_cast(center+u*2,-u,2)
                if hit is None:continue
                tested+=1;delta=(hit-center).dot(u)-rad
                if delta>.0005:
                    total+=1;depth=max(depth,delta)
        h.update(radial_outer_inside_05mm=total,radial_tested=tested,radial_deepest_mm=depth*1000)
    r["initial"]=r["history"][0];r["final"]=r["history"][-1]
    (d/"result.json").write_text(json.dumps(r,ensure_ascii=False,indent=2))
    print("RADIAL",r["case"],r["initial"]["radial_outer_inside_05mm"],r["final"]["radial_outer_inside_05mm"],r["final"]["radial_tested"])

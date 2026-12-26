# SPDX-License-Identifier: GPL-3.0-or-later
"""Reproducible, actual mesher + CPU worker garment benchmark suite.
Run: blender -b --factory-startup --offline-mode --python-exit-code 1 --python benchmarks/cpu_garments.py -- [case ...]
The analytic mannequin is a controlled collision fixture, not a full human model.
The avatar case uses the add-on's CC0 mannequin, decimated solely for collision.
"""
from pathlib import Path
import os, sys, json, math, time, subprocess, platform, traceback
import numpy as np
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from zhilan import dress
from zhilan.core import spec as S, draft, pattern_build, prepare_plan
from zhilan.solver.cpu_preview import topology

OUT=Path(os.environ.get("ZHILAN_BENCH_OUT",ROOT/"build/cpu_garment_benchmarks"))
OUT.mkdir(parents=True,exist_ok=True)
# Piece dimensions are mm. Collision coordinates are metres.
PROFILE=np.array([
 [.42,.155,.075],[.60,.173,.088],[.72,.180,.100],[.82,.180,.105],
 [.90,.163,.100],[.98,.137,.090],[1.04,.116,.081],[1.10,.126,.085],
 [1.18,.151,.097],[1.25,.156,.097],[1.30,.168,.081],[1.34,.140,.067],
 [1.35,.100,.050]])
CENTER_Y=-.047
CASES={
 "skirt_layered_seq": dict(kind="layered",h=25.,frames=75,sequence=True),
 "skirt_layered_all": dict(kind="layered",h=25.,frames=75,sequence=False),
 "top": dict(kind="top",h=25.,frames=60),
 "dress": dict(kind="dress",h=25.,frames=75),
 "skirt_avatar": dict(kind="skirt",h=25.,frames=60,avatar=True),
 "top_fine": dict(kind="top",h=15.,frames=60),
 "skirt_three": dict(kind="three_layer",h=28.,frames=100,sequence=True),
}
def mannequin():
    n=32
    v=np.array([[rx*math.cos(i*2*math.pi/n),CENTER_Y+ry*math.sin(i*2*math.pi/n),z]
                for z,rx,ry in PROFILE for i in range(n)])
    v=np.vstack((v,[[0,CENTER_Y,PROFILE[0,0]],[0,CENTER_Y,PROFILE[-1,0]]]))
    f=[]; k=len(PROFILE)
    for r in range(k-1):
        for i in range(n):
            a=r*n+i;b=r*n+(i+1)%n;c=b+n;d=a+n
            f += [(a,b,c),(a,c,d)]
    for i in range(n):
        j=(i+1)%n;f += [(k*n,j,i),(k*n+1,(k-1)*n+i,(k-1)*n+j)]
    return v,np.asarray(f,np.int32)

def avatar():
    with bpy.data.libraries.load(str(ROOT/"zhilan/assets/avatar.blend"),link=False) as (_,dst):
        dst.collections=["AC9 Avatar"]
    c=dst.collections[0]
    bpy.context.scene.collection.children.link(c)
    bpy.context.view_layer.update()
    ob=next(o for o in c.objects if o.name=="AC9 Avatar" and o.type=="MESH")
    m=ob.modifiers.new("benchmark static collision simplification","DECIMATE")
    m.ratio=.075
    dg=bpy.context.evaluated_depsgraph_get()
    evaluated=ob.evaluated_get(dg)
    mesh=evaluated.to_mesh()
    mesh.calc_loop_triangles()
    v=np.array([ob.matrix_world@x.co for x in mesh.vertices],float)
    f=np.array([x.vertices[:] for x in mesh.loop_triangles],np.int32)
    evaluated.to_mesh_clear()
    bpy.data.collections.remove(c)
    return v,f

def connect(sp,a,edge_a,b,edge_b,rev=True):
    sp["seams"].append({"id":f"U{len(sp['seams'])+1}","source":"user","enabled":True,
       "a":{"piece":a,"from":[edge_a,0],"to":[edge_a,1],"dir":1},
       "b":{"piece":b,"from":[edge_b,int(rev)],"to":[edge_b,int(not rev)],"dir":-1 if rev else 1}})

def ellipse_radius_for(width,aspect=1.43):
    # Ramanujan circumference approximation, rescale unit ellipse to half-girth.
    a,b=aspect,1.
    half=math.pi*(3*(a+b)-math.sqrt((3*a+b)*(a+3*b)))*.5
    return width/1000*a/half,width/1000*b/half

def wrapped(u,z,width,which,gap=.013):
    rx,ry=ellipse_radius_for(width)
    # Match local parameter to ellipse arc length rather than raw angle.
    t=np.linspace(0,math.pi,512)
    arc=np.r_[0,np.cumsum(np.hypot(np.diff(1.43*np.cos(t)),np.diff(np.sin(t))))]
    theta=np.interp(u,arc/arc[-1],t)
    theta=gap+(1-2*gap/math.pi)*theta+(math.pi if which==0 else 0)
    return np.column_stack((rx*np.cos(theta), CENTER_Y+ry*np.sin(theta), z))*1000

def add_skirt(sp,mappers,groups,pin_list,prefix,top_z,length,top_w,bottom_w,level,pin=True,rad_shift=0,separation=0):
    names=[]
    for i in range(2):
        offset=len(sp["pieces"])*800.
        # bottom to waist, CCW outline
        coords=[[-bottom_w/2,0],[bottom_w/2,0],[top_w/2,length],[-top_w/2,length]]
        name=draft.add_polygon(sp,np.asarray(coords)+[offset,0],prefix+("_front" if i==0 else "_back"))
        def mapper(V,offset=offset,i=i,top_w=top_w,bottom_w=bottom_w,top_z=top_z,length=length,rad_shift=rad_shift,separation=separation):
            v=(V[:,1]/length).clip(0,1)
            w=bottom_w+(top_w-bottom_w)*v
            xyz=wrapped((V[:,0]-offset)/w+.5,top_z-length/1000+(length/1000)*v,w+rad_shift,i)
            xyz[:,1] += separation*(-1 if i==0 else 1)
            return xyz
        mappers[name]=mapper;groups[name]=level
        if pin:
            # Waist anchored; leave the sewn side endpoints free.
            pin_list[name]=lambda V,offset=offset,length=length,top_w=top_w: np.flatnonzero(
                (abs(V[:,1]-length)<.01)&(abs(V[:,0]-offset)<top_w/2-23))
        names.append(name)
    connect(sp,names[0],"E2",names[1],"E4")
    connect(sp,names[0],"E4",names[1],"E2")
    return names

def add_top(sp,mappers,groups,pin_list,bottom_z=1.035,level=0):
    names=[]
    # Half girth at bottom 380 mm, at underarm 510 mm; narrower at shoulders.
    # E1 waist, E2 side, E3 armhole, E4 right shoulder, E5-7 neckline,
    # E8 left shoulder, E9 armhole, E10 side.
    coords=np.array([[-190,0],[190,0],[255,220],[175,345],[85,345],
                     [55,292],[-55,292],[-85,345],[-175,345],[-255,220]])
    for i in range(2):
        offset=len(sp["pieces"])*800.
        name=draft.add_polygon(sp,coords+[offset,0],"bodice_"+("front" if i==0 else "back"))
        def mapper(V,offset=offset,i=i,bottom_z=bottom_z):
            z=V[:,1];x=V[:,0]-offset
            w=np.interp(z,[0,220,345],[380,510,350])
            u=np.clip(x/w+.5,0,1)
            # Shoulder segments approach a plane above the controlled torso cap.
            # Below the armhole they follow an elliptical cross-section.
            shape=wrapped(u,bottom_z+z/1000.,w,i)
            blend=np.clip((z-220)/125,0,1)
            shoulder_x=(u-.5)*350*(1 if i==0 else -1)
            shape[:,0]=shape[:,0]*(1-blend)+shoulder_x*blend
            shape[:,1]=shape[:,1]*(1-blend)+(CENTER_Y*1000+(-4 if i==0 else 4))*blend
            return shape
        mappers[name]=mapper;groups[name]=level
        # Anchor only the front shoulder strips, excluding extreme ends.
        if i==0:
            pin_list[name]=lambda V,offset=offset: np.flatnonzero(
                (abs(V[:,1]-345)<.01)&(abs(V[:,0]-offset)>90)&(abs(V[:,0]-offset)<170))
        names.append(name)
    connect(sp,names[0],"E2",names[1],"E10")
    connect(sp,names[0],"E10",names[1],"E2")
    connect(sp,names[0],"E4",names[1],"E8")
    connect(sp,names[0],"E8",names[1],"E4")
    return names

def create_fixture(opt):
    sp=S.new_spec(opt["kind"]); maps={}; groups={}; pins={}
    kind=opt["kind"]
    if kind=="layered":
        # A fitted shorter inner skirt; outer layer is fuller and shorter.
        add_skirt(sp,maps,groups,pins,"inner",1.055,370,380,590,0)
        add_skirt(sp,maps,groups,pins,"outer",1.063,305,414,740,1)
    elif kind=="three_layer":
        add_skirt(sp,maps,groups,pins,"inner",1.055,370,380,590,0,separation=8)
        add_skirt(sp,maps,groups,pins,"middle",1.063,335,414,720,1,separation=8)
        add_skirt(sp,maps,groups,pins,"outer",1.071,290,448,845,2,separation=8)
    elif kind=="top":
        add_top(sp,maps,groups,pins)
    elif kind=="dress":
        top=add_top(sp,maps,groups,pins)
        skirt=add_skirt(sp,maps,groups,pins,"skirt",1.03,370,380,720,0,pin=False)
        for t,s in zip(top,skirt):connect(sp,t,"E1",s,"E3")
    else:
        add_skirt(sp,maps,groups,pins,"skirt",1.055,370,405,655,0)
    t=time.perf_counter()
    pat, notes=pattern_build.build(sp,opt["h"])
    tris,bad=dress.triangulate(pat)
    if bad:raise RuntimeError(f"invalid topology: {bad}")
    V=[pat[f"V{i}"] for i in range(len(pat["names"]))]
    initial=[maps[str(n)](v) for n,v in zip(pat["names"],V)]
    mesh=prepare_plan.assemble(pat,tris,initial)
    pinned=np.concatenate([np.asarray(pins[n](V[i]),int)+mesh.offsets[i]
                           for i,n in enumerate(mesh.names) if n in pins]) if pins else np.empty(0,int)
    assert len(pinned)>0
    elapsed=time.perf_counter()-t
    body,bodyf=avatar() if opt.get("avatar") else mannequin()
    flat3=np.column_stack((mesh.flat,np.zeros(len(mesh.flat))))
    initial_ratio=area(mesh.initial,mesh.triangles).sum()/area(flat3,mesh.triangles).sum()
    # Reject an accidentally multi-wrapped or grossly stretched placement before timing it.
    if not .70<=initial_ratio<=1.4:raise RuntimeError(f"Invalid initial placement area ratio {initial_ratio:.4f}")
    print("PLACEMENT",opt["kind"],"initial area ratio",round(initial_ratio,3),flush=True)
    return sp,mesh,pinned,groups,body,bodyf,elapsed,notes

def area(x,F):
    return np.linalg.norm(np.cross(x[F[:,1]]-x[F[:,0]],x[F[:,2]]-x[F[:,0]]),axis=1)/2

def signed_body(mesh, body, bodyf):
    tree=BVHTree.FromPolygons([Vector(v) for v in body],bodyf.tolist(),all_triangles=True)
    out=[]
    for q in mesh:
        near,n,idx,dist=tree.find_nearest(Vector(q))
        out.append((Vector(q)-near).dot(n) if near is not None else float("nan"))
    return np.asarray(out)

def overlap_groups(x,F,face_piece,names,groups):
    if len(set(groups.values()))<=1:return None
    levels=sorted(set(groups.values()))
    trees=[]
    for l in levels:
        faces=F[np.isin(face_piece,[i for i,n in enumerate(names) if groups[n]==l])]
        trees.append(BVHTree.FromPolygons([Vector(v) for v in x],faces.tolist(),all_triangles=True))
    return sum(len(trees[i].overlap(trees[j])) for i in range(len(trees)) for j in range(i+1,len(trees)))

def evaluate(mesh,frames,body,bodyf,pins,groups,log,opt):
    F=mesh.triangles; edges,_=topology(F); seams=mesh.stitches
    flat=np.column_stack((mesh.flat,np.zeros(len(mesh.flat))))*.001
    ar=area(flat,F);length=np.linalg.norm(flat[edges[:,0]]-flat[edges[:,1]],axis=1)
    history=[]
    for i in sorted(set([0,*range(15,len(frames),15),len(frames)-1])):
        x=frames[i].astype(float)
        gaps=np.linalg.norm(x[seams[:,0]]-x[seams[:,1]],axis=1)*1000
        signed=signed_body(x,body,bodyf)*1000
        ratios=area(x,F)/np.maximum(ar,1.e-12)
        stretch=np.linalg.norm(x[edges[:,0]]-x[edges[:,1]],axis=1)/np.maximum(length,1.e-12)
        history.append(dict(frame=i,seam_mean_mm=float(gaps.mean()),seam_p95_mm=float(np.quantile(gaps,.95)),
            seam_max_mm=float(gaps.max()),body_inside_05mm=int((signed<-.5).sum()),
            body_inside_deepest_mm=float(max(0,-signed.min())),near_body_2mm=int((abs(signed)<2).sum()),
            area_ratio=float(area(x,F).sum()/ar.sum()),edge_error_p95_percent=float(100*np.quantile(abs(stretch-1),.95)),
            near_degenerate_faces=int((ratios<.05).sum()),interlayer_overlap_pairs=overlap_groups(x,F,mesh.face_pieces,mesh.names,groups)))
    end=history[-1]
    pinned_drift=float(np.max(np.linalg.norm(frames[-1,pins]-frames[0,pins],axis=1))*1000)
    durations=np.asarray(log["frame_s"])
    return dict(initial=history[0],final=end,history=history,pinned_drift_mm=pinned_drift,
        mean_ms=1000*float(durations.mean()),median_ms=1000*float(np.median(durations)),p95_ms=1000*float(np.quantile(durations,.95)),
        sim_seconds=(len(frames)-1)/60, layer_transitions=log.get("nedo",{}).get("layers",[]))

def run_case(case,opt):
    d=OUT/case;d.mkdir(exist_ok=True)
    stage=d/"s1";stage.mkdir(exist_ok=True)
    print("PREP",case,flush=True)
    sp,m,pins,groups,body,bodyf,meshing,notes=create_fixture(opt)
    (d/"pattern.json").write_text(S.dumps(sp),encoding="utf8")
    np.savez(d/"scene.idx.npz",Xinit=m.initial,F=m.triangles,offs=m.offsets,E_st=m.stitches,flat=m.flat)
    np.savez(d/"avatar.npz",body_co=body,body_tri=bodyf)
    cfg=dict(live=True,nedo_backend="CPU",nedo_mode="QUICK",fps=60,nedo_names=m.names,gravity_z=-9.81,
             nedo_paper_rest=True,body_gap=.002,live_keep={"all":True},pins=[{"verts":pins.tolist(),"w":1.}],
             layers=groups,nedo_sequential=opt.get("sequence",False),nedo_freeze_done=opt.get("sequence",False),
             nedo_layer_delay=25,nedo_wait_fit=False,nedo_live_seconds=0)
    config=stage/"config.json";config.write_text(json.dumps(cfg,indent=2),encoding="utf8")
    code="import sys; from nedo_live import run; run(sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4],max_steps=int(sys.argv[5]))"
    env=dict(os.environ,PYTHONPATH=str(ROOT/"zhilan/solver"),PYTHONNOUSERSITE="1",PYTHONDONTWRITEBYTECODE="1",
             OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    env.pop("ZHILAN_FRAME_BUFFER",None)
    t=time.perf_counter()
    with (stage/"worker.log").open("w") as f:
        subprocess.run([sys.executable,"-c",code,str(d/"scene.idx.npz"),str(d/"avatar.npz"),str(config),str(stage),str(opt["frames"])],
                       check=True,timeout=480,stdout=f,stderr=subprocess.STDOUT,env=env)
    wall=time.perf_counter()-t
    frames=np.load(stage/"frames.npy",allow_pickle=False)
    assert len(frames)==opt["frames"]+1 and np.isfinite(frames).all(),frames.shape
    log=json.loads((stage/"run_log.json").read_text())
    met=evaluate(m,frames,body,bodyf,pins,groups,log,opt)
    result=dict(case=case,settings=opt,pieces=m.names,vertices=len(m.initial),triangles=len(m.triangles),stitches=len(m.stitches),
                collider_triangles=len(bodyf),pinned_vertices=len(pins),mesh_seconds=meshing,worker_wall_seconds=wall,
                frames=len(frames)-1,**met)
    (d/"result.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf8")
    print("RESULT",json.dumps(result,ensure_ascii=False),flush=True)
    return result

def main():
    args=sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else list(CASES)
    failed=[]
    for case in args:
        if case not in CASES:raise ValueError(case)
        try:run_case(case,CASES[case])
        except Exception as exc:
            failed.append(case)
            print("BENCH_ERROR",case,str(exc),flush=True);traceback.print_exc()
            (OUT/case/"error.txt").write_text(traceback.format_exc())
    (OUT/"system.json").write_text(json.dumps(dict(blender=bpy.app.version_string,
        python=sys.version,cpu=platform.processor(),logical_cpu=os.cpu_count(),platform=platform.platform(),
        engine="CPU XPBD NumPy QUICK, 120 Hz physics, 60 Hz output, gravity, paper rest, gap 2 mm",
        cpu_description=(Path("/proc/cpuinfo").read_text().split("model name")[1].splitlines()[0].strip(": \t") if Path("/proc/cpuinfo").is_file() else ""),
        timing="All cases executed serially by one benchmark process except separately noted runs."),indent=2))
    if failed:raise RuntimeError("Incomplete benchmark cases: "+", ".join(failed))
if __name__=="__main__":main()

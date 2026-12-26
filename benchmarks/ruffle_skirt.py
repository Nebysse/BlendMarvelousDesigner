# SPDX-License-Identifier: GPL-3.0-or-later
"""Eight-row gathered chiffon skirt. Actual 2D pattern, internal attachment seams, and CPU physics.
Millimetres are used for all 2D and indexed initial geometry.
"""
from pathlib import Path
import sys, os, json, math, time, subprocess
import numpy as np
import bpy
from mathutils import Vector
from mathutils.bvhtree import BVHTree
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"benchmarks"))
from zhilan import dress
from zhilan.core import spec as S, draft, pattern_build, prepare_plan, mesh_budget
from zhilan.solver.cpu_preview import topology
from cpu_garments import avatar, ellipse_radius_for, CENTER_Y
OUT=Path(os.environ.get("ZHILAN_RUFFLE_OUT",ROOT/"build/ruffle_bench"))
OUT.mkdir(parents=True,exist_ok=True)
TOP=1.065
DEPTH=720.
WIDTHS=np.array([[0,375.],[200,510.],[720,660.]])
ROWS=[(10,130,1.62),(105,132,1.67),(200,134,1.65),(295,132,1.68),
      (390,135,1.65),(485,135,1.70),(580,143,1.68),(675,150,1.70)]
BAND_H=40.
DRAPE_V3=os.getenv("ZHILAN_RUFFLE_V3")=="1"
DRAPE_V2=os.getenv("ZHILAN_RUFFLE_V2")=="1" or DRAPE_V3
if DRAPE_V3:ROWS[0]=(0,160,1.62)
# A-line foundation width measured across one complete front/back panel.
def width(d):
    return np.interp(d,WIDTHS[:,0],WIDTHS[:,1])
def seam(sp,a,sa,b,sb,label):
    sid=f"S{len(sp['seams'])+1:03d}"
    sp["seams"].append({"id":sid,"source":"user","enabled":True,"a":{"piece":a,**sa},"b":{"piece":b,**sb},"check":""})
    labels[sid]=label
    return sid
def edge(id,forward=True):
    return {"from":[id,0 if forward else 1],"to":[id,1 if forward else 0],"dir":1 if forward else -1}
def line(id,forward=True):
    return {"line":id,"from":0 if forward else 1,"to":1 if forward else 0}
def side_join(sp,names,right="E2",left="E4",prefix="side"):
    seam(sp,names[0],edge(right),names[1],edge(left,False),prefix+"_R")
    seam(sp,names[0],edge(left),names[1],edge(right,False),prefix+"_L")

# Arc-length parameter along an ellipse. 0->1 is the same side-to-side direction
# on the paper and 3D; front lies on -Y, back on +Y.
T=np.linspace(0,np.pi,1000)
ARC=np.r_[0,np.cumsum(np.hypot(np.diff(1.43*np.cos(T)),np.diff(np.sin(T))))]
ARC/=ARC[-1]
def theta(u,side,gap=.004):
    t=np.interp(np.clip(u,0,1),ARC,T)
    return gap+(1-2*gap/math.pi)*t+(math.pi if side==0 else 0)
def warp(u,d,side,rad=0,gap=.004):
    w=width(d);rx,ry=ellipse_radius_for(w)
    th=theta(u,side,gap)
    return np.column_stack(((rx*1000+rad)*np.cos(th),CENTER_Y*1000+(ry*1000+rad)*np.sin(th),
                            np.broadcast_to(TOP*1000-d,np.shape(th))))
def add_piece(sp,name,coords,offset,params):
    P=np.asarray(coords,float)+np.asarray(offset,float)
    n=draft.add_polygon(sp,P,name)
    pc=sp["pieces"][-1]
    pc["mesh_mm"]=float(params.get("mesh_mm",26.))
    pc["label"]=name
    pc["thickness"]=False
    data[n]=dict(params,offset=list(offset))
    return n

def make_spec(selected):
    global data,labels
    data={};labels={}
    sp=S.new_spec("Eight-tier gathered chiffon skirt")
    names=[]
    for i,n in enumerate(("base_front","base_back")):
        ox=1000*i;oy=0
        coords=[(-width(DEPTH)/2,0),(width(DEPTH)/2,0),(width(200)/2,DEPTH-200),
                (width(0)/2,DEPTH),(-width(0)/2,DEPTH),(-width(200)/2,DEPTH-200)]
        n=add_piece(sp,n,coords,(ox,oy),dict(kind="base",side=i,mesh_mm=30.,stage=0))
        names.append(n)
        data[n]["lines"]={}
        for row,(d,h,ratio) in enumerate(ROWS,1):
            # Continuous base: each ruffle has a separate authored seam line across the panel.
            L=width(d);P=[(ox-L/2,DEPTH-d),(ox+L/2,DEPTH-d)]
            lid=None if d==0 else draft.add_internal(sp,n,P,kind="line",mirror=False,authored=True)
            data[n]["lines"][row]=lid
    # Two-part contoured foundation side seams, waist to hip and hip to hem.
    for a,b in (("E2","E6"),("E3","E5")):side_join(sp,names,a,b,prefix="foundation")
    bnames=[]
    for side,n in enumerate(("waist_front","waist_back")):
        half=width(0);coords=[(-half/2,0),(half/2,0),(half/2,BAND_H),(-half/2,BAND_H)]
        n=add_piece(sp,n,coords,(side*1000,810),dict(kind="waist",side=side,mesh_mm=20.,stage=0))
        bnames.append(n)
        seam(sp,names[side],edge("E4",False),n,edge("E1"),"waist_attach")
    side_join(sp,bnames,prefix="waist_close")
    order=sorted(selected,reverse=True)
    for i,(d,h,g) in enumerate(ROWS,1):
        half=width(d)*g; rn=[]
        for side in (0,1):
            name=f"R{i:02d}_{'front' if side==0 else 'back'}"
            coords=[(-half/2,0),(half/2,0),(half/2,h),(-half/2,h)]
            stage=1+order.index(i) if i in selected else 0
            n=add_piece(sp,name,coords,(2000+side*1600,200*i),
                        dict(kind="ruffle",side=side,mesh_mm=25.,stage=stage,row=i,depth=d,height=h,
                             ratio=g,half_width=half))
            pc=sp["pieces"][-1];pc["enabled"]=i in selected
            rn.append(n)
            lid=data[names[side]]["lines"][i]
            base_side=line(lid) if lid else edge("E4",False)
            sid=seam(sp,names[side],base_side,n,edge("E3",False),"gather_R%02d"%i)
            data[n]["gather_seam"]=sid
            sp["seams"][-1]["gather_side"]="b"
        side_join(sp,rn,prefix=f"R{i:02d}_close")
    return sp

def projected_ruffle(V,info):
    ox,oy=info["offset"];h=info["height"];d=info["depth"];g=info["ratio"];half=info["half_width"]
    u=np.clip((V[:,0]-ox)/half+.5,0,1); t=np.clip((oy+h-V[:,1])/h,0,1)
    # The finishing fabric has fullness, but its gathered edge is registered on the foundation.
    # Use smoothly growing seeded folds; the physical simulation will respond to gravity, seam and contact.
    # Width at the hem comes from the authored flat strip; choose sinusoidal seed amplitude by arc length.
    waves=max(5,round(width(d)/(75 if DRAPE_V2 else 85)))
    deep=d+t*h
    def map_row(a):
        return warp(np.linspace(0,1,1200),np.full(1200,d+h),info["side"],
                    rad=(27 if DRAPE_V2 else 11)+a*(1-np.cos(2*np.pi*waves*np.linspace(0,1,1200))))
    lo,hi=0.,55.
    for _ in range(15):
        mid=(lo+hi)/2;P=map_row(mid);arc=np.linalg.norm(np.diff(P,axis=0),axis=1).sum()
        if arc<half:lo=mid
        else:hi=mid
    amp=(lo+hi)/2
    # Near the stitched edge, microscopic gathers aren't resolved by a 25 mm mesh.
    # A narrow compressed seam plus a graded larger drape below it are distinct.
    wave=1-np.cos(2*np.pi*waves*u+0.18*t*np.sin(2*np.pi*u))
    rad=3+(24 if DRAPE_V2 else 8)*t+amp*(np.sin(np.pi*t/2)**(1.35 if DRAPE_V2 else .65))*wave
    return warp(u,deep,info["side"],rad=rad)

def mapped(V,n):
    info=data[n];ox,oy=info["offset"]
    if info["kind"]=="base":
        d=DEPTH-(V[:,1]-oy);u=(V[:,0]-ox)/width(d)+.5
        return warp(u,d,info["side"])
    if info["kind"]=="waist":
        u=(V[:,0]-ox)/width(0)+.5
        return warp(u,-(V[:,1]-oy),info["side"],rad=1)
    return projected_ruffle(V,info)

def init_fixture(selected,fit_start=False):
    sp=make_spec(selected);t=time.perf_counter()
    pat,report=pattern_build.build(sp,30.)
    tris,bad=dress.triangulate(pat)
    if bad:raise RuntimeError(f"invalid constrained triangulation: {bad}")
    pn=[str(x) for x in pat["names"]]
    vv=[pat[f"V{i}"] for i in range(len(pn))]
    X=[mapped(v,n) for n,v in zip(pn,vv)]
    mesh=prepare_plan.assemble(pat,tris,X)
    # Top waistband pinning: omit the side ends, so its two side seams are free to close.
    pin=[]
    for i,n in enumerate(pn):
        info=data[n]
        if info["kind"]=="waist":
            V=vv[i];ox,oy=info["offset"]
            local=np.flatnonzero((abs(V[:,1]-(oy+BAND_H))<.01)&(abs(V[:,0]-ox)<width(0)/2-18))
            pin.extend((local+mesh.offsets[i]).tolist())
    # Compute true short/long seam sampling correspondence from the actual production pattern builder.
    # Map each flounce's gathered vertices to the sewn base vertex.
    gs={}
    stitch_ids=np.array(pat["stitch_seam"]).astype(str)
    offsets=np.r_[mesh.offsets,len(mesh.initial)]
    index_piece=np.repeat(np.arange(len(pn)),np.diff(offsets))
    for (a,b),sid in zip(mesh.stitches,stitch_ids):
        if not labels[sid].startswith("gather_"):continue
        if data[pn[index_piece[a]]]["kind"]=="base":a,b=b,a
        assert data[pn[index_piece[a]]]["kind"]=="ruffle" and data[pn[index_piece[b]]]["kind"]=="base"
        # Endpoint at side seam may have duplicate compatible pairs; keep its own row counterpart.
        gs[int(a)]=int(b)
    E,_=topology(mesh.triangles)
    compressed=[]
    for a,b in E:
        if int(a) in gs and int(b) in gs and index_piece[a]==index_piece[b]:
            short=np.linalg.norm(mesh.flat[gs[int(a)]]-mesh.flat[gs[int(b)]])
            long=np.linalg.norm(mesh.flat[a]-mesh.flat[b])
            if short>1e-6 and short<long*.98:
                compressed.append([int(a),int(b),float(short)])
    body,bt=avatar()
    if fit_start:
        # Correct actual intersections BEFORE a waistband point is hard-pinned.
        # Only project near-collider problems; do not artificially add volume to the skirt.
        tree=BVHTree.FromPolygons(body.tolist(),bt.tolist(),all_triangles=True)
        corrections=0
        for i,p in enumerate(mesh.initial):
            q=Vector(p*.001);near,normal,_,dist=tree.find_nearest(q)
            if near is None or dist>.015:continue
            signed=(q-near).dot(normal)
            if signed<.0022:
                mesh.initial[i]=np.asarray(near+normal*.0022)*1000
                corrections+=1
        print("START FIT corrected vertices",corrections,flush=True)
    return sp,pat,mesh,pin,compressed,body,bt,report,time.perf_counter()-t

def measure(mesh,X,body,bt,stitch_ids,groups):
    tree=BVHTree.FromPolygons(body.tolist(),bt.tolist(),all_triangles=True)
    signed=[]
    for q in X:
        near,normal,idx,dist=tree.find_nearest(Vector(q))
        signed.append((Vector(q)-near).dot(normal)*1000 if near is not None else float("nan"))
    signed=np.asarray(signed)
    seamgap=np.linalg.norm(X[mesh.stitches[:,0]]-X[mesh.stitches[:,1]],axis=1)*1000
    by={}
    for label in sorted(set(labels.values())):
        values=seamgap[np.array([labels[x]==label for x in stitch_ids])]
        if len(values):by[label]=dict(count=len(values),max_mm=float(values.max()),p95_mm=float(np.quantile(values,.95)))
    # BVH overlap for adjacent flounce rows only (expected stitch contact with base is not counted).
    row_overlap={}
    rows=sorted(set(info["row"] for info in groups.values() if info["kind"]=="ruffle"))
    for a,b in zip(rows[:-1],rows[1:]):
        if b!=a+1:continue
        trees=[]
        for row in (a,b):
            inds=[i for i,n in enumerate(mesh.names) if groups[n].get("row")==row]
            F=mesh.triangles[np.isin(mesh.face_pieces,inds)]
            trees.append(BVHTree.FromPolygons(X.tolist(),F.tolist(),all_triangles=True))
        row_overlap[f"R{a:02d}/R{b:02d}"]=len(trees[0].overlap(trees[1]))
    return dict(seam_max_mm=float(seamgap.max()),seam_p95_mm=float(np.quantile(seamgap,.95)),
                body_inside_05mm=int((signed<-.5).sum()),deepest_inside_mm=float(max(0,-signed.min())),
                seams=by,adjacent_ruffle_bvh_overlap_pairs=row_overlap)

def run(case,selected,steps,ease=False):
    folder=OUT/case;folder.mkdir(exist_ok=True);stage=folder/"s1";stage.mkdir(exist_ok=True)
    print("BUILDING",case,selected,flush=True)
    sp,pat,mesh,pins,compressed,body,bt,report,mesh_s=init_fixture(selected,fit_start=len(selected)>1)
    m=mesh
    (folder/"pattern.json").write_text(S.dumps(sp),encoding="utf8")
    from zhilan.core import cut_svg
    cut_svg.write(sp,folder/"pattern_net.svg")
    (folder/"mesher_report.txt").write_text("\n".join(report),encoding="utf8")
    (folder/"piece_info.json").write_text(json.dumps(data,indent=2),encoding="utf8")
    np.savez(folder/"scene.idx.npz",Xinit=m.initial,F=m.triangles,offs=m.offsets,E_st=m.stitches,flat=m.flat)
    np.savez(folder/"avatar.npz",body_co=body,body_tri=bt)
    stids=np.array(pat["stitch_seam"]).astype(str)
    np.savez(folder/"seams.npz",ids=stids)
    groups={n:data[n]["stage"] for n in m.names}
    cfg=dict(live=True,nedo_backend="CPU",nedo_mode="QUICK",fps=60,nedo_names=m.names,gravity_z=-9.81,
             nedo_paper_rest=True,body_gap=.002,live_keep={"all":True},pins=[{"verts":pins,"w":1.}],
             layers=groups,nedo_sequential=True,nedo_freeze_done=True,
             nedo_layer_delay=22,nedo_wait_fit=False,nedo_live_seconds=0)
    if ease:
        cfg["gather_rest_edges"]=compressed
    if DRAPE_V2:
        cfg["body_recovery_mm"]=20.
    if DRAPE_V3:
        cfg["ordered_radial_center_mm"]=[0,-47.]
    (stage/"config.json").write_text(json.dumps(cfg,indent=1),encoding="utf8")
    initial=measure(m,m.initial*.001,body,bt,stids,{n:data[n] for n in m.names})
    print("MESH",case,len(m.names),len(m.initial),len(m.triangles),len(m.stitches),
          "gather_rest_edges",len(compressed),"initial",initial["seam_max_mm"],initial["body_inside_05mm"],flush=True)
    (folder/"initial_metrics.json").write_text(json.dumps(initial,indent=2),encoding="utf8")
    code="import sys; from nedo_live import run; run(sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4],max_steps=int(sys.argv[5]))"
    env=dict(os.environ,PYTHONPATH=str(ROOT/"zhilan/solver"),PYTHONNOUSERSITE="1",PYTHONDONTWRITEBYTECODE="1",
             OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    env.pop("ZHILAN_FRAME_BUFFER",None)
    t=time.perf_counter()
    with (stage/"worker.log").open("w") as f:
        subprocess.run([sys.executable,"-c",code,str(folder/"scene.idx.npz"),str(folder/"avatar.npz"),
                        str(stage/"config.json"),str(stage),str(steps)],env=env,check=True,timeout=600,stdout=f,stderr=subprocess.STDOUT)
    wall=time.perf_counter()-t;frames=np.load(stage/"frames.npy")
    assert len(frames)==steps+1 and np.isfinite(frames).all(),frames.shape
    log=json.loads((stage/"run_log.json").read_text())
    final=measure(m,frames[-1],body,bt,stids,{n:data[n] for n in m.names})
    res=dict(case=case,pieces=m.names,vertices=len(m.initial),triangles=len(m.triangles),stitches=len(m.stitches),
             collider_triangles=len(bt),mesh_seconds=mesh_s,worker_wall_seconds=wall,frames=len(frames)-1,
             ease_enabled=ease,placement_variant=("v3_top_hem_and_order" if DRAPE_V3 else "v2_delayed_flare" if DRAPE_V2 else "v1"),gather_rest_edges=len(compressed) if ease else 0,
             mean_ms=1000*float(np.mean(log["frame_s"])),initial=initial,final=final,
             layer_transitions=log["nedo"]["layers"])
    (folder/"result.json").write_text(json.dumps(res,indent=2),encoding="utf8")
    print("RESULT",json.dumps(res),flush=True)

if __name__=="__main__":
    args=sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else ["single"]
    if args[0]=="single":run("single_raw",[4],65,False)
    elif args[0]=="single_eased":run("single_eased",[4],65,True)
    elif args[0]=="full":run("full_8_rows_v3" if DRAPE_V3 else "full_8_rows_v2" if DRAPE_V2 else "full_8_rows",list(range(1,9)),220,True)
    else:raise ValueError(args)

# SPDX-License-Identifier: GPL-3.0-or-later
"""Export Blender inspection files containing actual CPU output snapshots and paper meshes."""
from pathlib import Path
import json,sys,os
import numpy as np
import bpy
from mathutils import Vector
root=Path(__file__).resolve().parents[1]
folder=Path(os.environ.get("ZHILAN_BENCH_OUT",root/"build/cpu_garment_benchmarks"))
out=folder/"blender";out.mkdir(exist_ok=True)
def material(n,col,rough=.8):
    mat=bpy.data.materials.new(n);mat.diffuse_color=(*col,1)
    mat.use_nodes=True;node=mat.node_tree.nodes.get("Principled BSDF");node.inputs["Base Color"].default_value=(*col,1);node.inputs["Roughness"].default_value=rough
    return mat
def make(n,V,F,coll,mat):
    mesh=bpy.data.meshes.new(n);mesh.from_pydata(V.tolist(),[],F.tolist());mesh.update()
    obj=bpy.data.objects.new(n,mesh);coll.objects.link(obj)
    obj.data.materials.append(mat)
    for p in mesh.polygons:p.use_smooth=True
    return obj
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
def coll(n):
    c=bpy.data.collections.new(n);bpy.context.scene.collection.children.link(c);return c
def export(d):
    reset()
    r=json.loads((d/"result.json").read_text());spec=(d/"pattern.json").read_text()
    cfg=json.loads((d/"s1/config.json").read_text())
    m=np.load(d/"scene.idx.npz");av=np.load(d/"avatar.npz");frames=np.load(d/"s1/frames.npy")
    F=m["F"];off=np.r_[m["offs"],len(m["Xinit"])]
    outc=coll("01 · CPU solver playback");paper=coll("02 · Flat pattern / original CDT");paper.hide_viewport=True;paper.hide_render=True
    bodyc=coll("03 · Static collider")
    body=make("Collision mannequin",av["body_co"],av["body_tri"],bodyc,material("Collider · neutral",(.50,.52,.57)))
    body.display_type='SOLID'
    mats=[material("Inner / lining",(.23,.30,.54)),material("Outer skirt",(.66,.53,.80)),
          material("Bodice",(.46,.70,.76)),material("Skirt",(.67,.56,.80))]
    playback=[]
    times=list(range(0,len(frames),15));times=sorted(set(times+[len(frames)-1]))
    for i,n in enumerate(r["pieces"]):
        a,b=off[i:i+2];faces=F[(F[:,0]>=a)&(F[:,0]<b)]-a
        mat=mats[0 if n.startswith("inner") else 1 if n.startswith("outer") else 2 if n.startswith("bodice") else 3]
        ob=make(n,frames[0,a:b],faces,outc,mat)
        playback.append((ob,a,b))
        ob.shape_key_add(name="Initial")
        for fi in times[1:]:
            k=ob.shape_key_add(name=f"Recorded frame {fi}")
            k.data.foreach_set("co",frames[fi,a:b].astype(np.float32).ravel())
        # Exactly match recorded snapshots and linear interpolation between them.
        for key in list(ob.data.shape_keys.key_blocks)[1:]:
            fi=int(key.name.rsplit(" ",1)[1]);idx=times.index(fi)
            for t in times:
                key.value=float(t==fi);key.keyframe_insert(data_path="value",frame=t+1)
            action=ob.data.shape_keys.animation_data.action
            if action and hasattr(action,"fcurves"):
                for curve in action.fcurves:
                    for kp in curve.keyframe_points:kp.interpolation='LINEAR'
        p=m["flat"][a:b]*.001
        make("Pattern · "+n,np.column_stack((p,np.zeros(len(p)))),faces,paper,mat)
    scene=bpy.context.scene;scene.render.fps=60;scene.frame_start=1;scene.frame_end=len(frames)
    scene.frame_set(len(frames))
    bpy.context.view_layer.update()
    dg=bpy.context.evaluated_depsgraph_get()
    for ob,a,b in playback:
        verts=np.array([v.co[:] for v in ob.evaluated_get(dg).data.vertices])
        np.testing.assert_allclose(verts,frames[-1,a:b],atol=1e-6)

    info=bpy.data.texts.new("Benchmark · result.json");info.write(json.dumps(r,ensure_ascii=False,indent=2))
    info=bpy.data.texts.new("Benchmark · original pattern.json");info.write(spec)
    info=bpy.data.texts.new("Benchmark · README");info.write("This is a playback and mesh inspection project, not a live solver setup. Frame 1 is initial; final frame is exact final worker output. Intermediate sampled shape keys are interpolation. Raw NPZ + config in benchmark bundle are used to rerun the worker.")
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type=="VIEW_3D":
                space=area.spaces.active;space.shading.color_type='MATERIAL'
                space.overlay.show_floor=False;space.overlay.show_axis_x=False;space.overlay.show_axis_y=False
                reg=space.region_3d
                reg.view_location=(0,-.047,1.0);reg.view_distance=1.9 if r["settings"].get("avatar") else 1.25
                reg.view_rotation=Vector((-.9,2.8,-.35)).to_track_quat('-Z','Y')
                reg.view_perspective='ORTHO'
    bpy.ops.wm.save_as_mainfile(filepath=str(out/(d.name+".blend")),compress=True)
for d in sorted(folder.iterdir()):
    if d.is_dir() and (d/"result.json").exists():
        export(d)

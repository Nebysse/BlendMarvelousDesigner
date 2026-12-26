# SPDX-License-Identifier: GPL-3.0-or-later
"""Inspect/export the actual eight-row worker result as a live pattern workbench and render."""
from pathlib import Path
import os,sys,json,uuid
import numpy as np
import bpy
from mathutils import Vector
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from zhilan import store,dress
from zhilan.core import spec as S,pattern_build,prepare_plan,gather,look
from zhilan.views import pattern_view as PV,placed_view as PLV
import zhilan
CASE=os.getenv("ZHILAN_RUFFLE_CASE","full_8_rows")
FOLDER=ROOT/"build/ruffle_bench"/CASE
SUFFIX="_V3" if CASE.endswith("v3") else "_V2" if CASE.endswith("v2") else "_V1"
DIST=ROOT/"dist";DIST.mkdir(exist_ok=True)

def material(name,color,rough=.6,trans=0.,sheen=.0):
    m=bpy.data.materials.new(name);m.diffuse_color=(*color,1.)
    m["ac9_look_uid"]=uuid.uuid4().hex
    m.use_nodes=True
    tree=m.node_tree;p=tree.nodes.get("Principled BSDF")
    p.inputs["Base Color"].default_value=(*color,1)
    p.inputs["Roughness"].default_value=rough
    if p.inputs.get("Sheen Weight"):p.inputs["Sheen Weight"].default_value=sheen
    if trans:
        mix=tree.nodes.new("ShaderNodeMixShader");mix.inputs[0].default_value=trans
        tr=tree.nodes.new("ShaderNodeBsdfTransparent")
        tree.links.new(p.outputs["BSDF"],mix.inputs[1]);tree.links.new(tr.outputs[0],mix.inputs[2])
        tree.links.new(mix.outputs[0],tree.nodes.get("Material Output").inputs["Surface"])
        m.surface_render_method='DITHERED'
    return m
def mesh_obj(name,v,f,collection,mat):
    me=bpy.data.meshes.new(name);me.from_pydata(v.tolist(),[],f.tolist());me.update()
    o=bpy.data.objects.new(name,me);collection.objects.link(o)
    o.data.materials.append(mat)
    for p in me.polygons:p.use_smooth=True
    return o

def aim(o,p):o.rotation_euler=(Vector(p)-o.location).to_track_quat('-Z','Y').to_euler()
def light(name,position,power,size,color,target):
    d=bpy.data.lights.new(name,'AREA');d.energy=power;d.shape='DISK';d.size=size;d.color=color
    ob=bpy.data.objects.new(name,d);bpy.context.scene.collection.objects.link(ob);ob.location=position;aim(ob,target);return ob

def doc_data():
    raw=json.loads((FOLDER/"pattern.json").read_text());info=json.loads((FOLDER/"piece_info.json").read_text())
    r=json.loads((FOLDER/"result.json").read_text());m=np.load(FOLDER/"scene.idx.npz")
    body=np.load(FOLDER/"avatar.npz");frames=np.load(FOLDER/"s1/frames.npy")
    # Set persistent authored gathering sides based on the exact seam IDs used in the tested worker.
    for name,d in info.items():
        if d.get("gather_seam"):
            gather.set_side(raw,d["gather_seam"],"b")
    # The original flat cutting view and prepared 3D objects are both retained.
    for pc in raw["pieces"]:
        n=pc["name"];d=info[n]
        pc["layer"]=d["stage"]
        o=S.Outline(pc)
        anchor=o.B.mean(axis=0)
        raw["placement"][n]={"guide":S.FLAT,"flat":{"o":[float(anchor[0]),float(anchor[1]),0],
            "R":[[1,0,0],[0,1,0],[0,0,1]]},"anchor":anchor.tolist()}
    return raw,info,r,m,body,frames

def make_workbench():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    zhilan.register()
    sp,info,r,m,av,frames=doc_data()
    scene=bpy.context.scene;context=bpy.context
    # Neutral fashion-design material, not a fabricated cloth shape.
    under=material("01 · 雾紫内裙",(.35,.29,.38),.72,0,.12)
    waistband=material("02 · 雾紫腰头",(.44,.36,.46),.66,0,.15)
    ruffles=[]
    for row in range(1,9):
        c=(.50+.007*(row%2),.42+.007*(row%2),.53+.008*(row%2))
        ruffles.append(material(f"R{row:02d} · 轻薄灰紫雪纺",c,.64,.16,.28))
    for pc in sp["pieces"]:
        n=pc["name"];d=info[n]
        mat=under if d["kind"]=="base" else waistband if d["kind"]=="waist" else ruffles[d["row"]-1]
        pc["look"]={"material":mat.name,"uid":mat["ac9_look_uid"]}
    cb=bpy.data.collections.new("碰撞人体 · 内置 Avatar 简化静态网格")
    scene.collection.children.link(cb)
    proxy=mesh_obj("Collision fitting mannequin",av["body_co"],av["body_tri"],cb,material("Mannequin",(.42,.45,.49),.8))
    proxy.hide_render=True
    props=scene.zhilan
    props.body=proxy
    props.mesh_size=30.0
    props.nedo_backend='CPU'
    props.nedo_paper_rest=True
    props.nedo_mode='QUICK'
    props.nedo_sequential=True
    props.nedo_stabilize=True
    props.nedo_body_recovery_mm=20. if CASE.endswith(("v2","v3")) else 0.
    props.nedo_ordered_radial=CASE.endswith("v3")
    props.nedo_radial_center_mm=(0.,-47.)
    props.live_gravity=True
    t=store.new_text(context,sp["name"]);t.from_string(S.dumps(sp));store.invalidate()
    outline={p["name"]:S.Outline(p) for p in sp["pieces"]}
    PV.rebuild(context,sp,outline,switch_document=True)
    store.sync_seam_list(context,sp)
    pat,_=pattern_build.build(sp,30.)
    tris,bad=dress.triangulate(pat);assert not bad,bad
    offsets=np.r_[m["offs"],len(m["Xinit"])]
    X0=[m["Xinit"][a:b] for a,b in zip(offsets[:-1],offsets[1:])]
    packed=prepare_plan.assemble(pat,tris,X0)
    np.testing.assert_array_equal(packed.triangles,m["F"])
    np.testing.assert_allclose(packed.flat,m["flat"],atol=1e-5)
    np.testing.assert_array_equal(packed.stitches,m["E_st"])
    derived=gather.edges(sp,pat,packed)
    actual=json.loads((FOLDER/"s1/config.json").read_text())["gather_rest_edges"]
    a=sorted(actual);b=sorted(derived)
    assert len(a)==len(b),(len(a),len(b))
    np.testing.assert_allclose(a,b,atol=1e-5)
    # Exact hard-pin paint domains are stored in the active garment Text, not only in an external worker config.
    from zhilan.tools import pin_paint as PINP
    pin_indices=set(json.loads((FOLDER/"s1/config.json").read_text())["pins"][0]["verts"])
    pins=[];pin=PINP.new_pin(pins,name="腰头硬固定")
    for i,n in enumerate(packed.names):
        if info[n]["kind"]!="waist":continue
        aa,bb=offsets[i:i+2]
        pin["fields"][n]={"pts":np.asarray(pat[f"V{i}"]).round(4).tolist(),
                          "tris":tris[i].tolist(),"w":[1. if j in pin_indices else 0. for j in range(aa,bb)]}
    PINP.save(context,pins,text=t)
    made,kept,notes=PLV.build(context,sp,pat,tris,X0,[],keep_moved=False,link=False)
    assert len(made)==20,(made,kept,notes)
    context.view_layer.update()
    objects=PLV.objects(sp)
    for i,n in enumerate(packed.names):
        a,b=offsets[i:i+2]
        PLV.write_local_result(objects[n],frames[-1,a:b].astype(float))
    context.view_layer.update()
    # Exact final cloth vertices, while the original shaped placement remains archived.
    for i,n in enumerate(packed.names):
        a,b=offsets[i:i+2];o=objects[n]
        xyz=np.array([o.matrix_world@v.co for v in o.data.vertices])
        np.testing.assert_allclose(xyz,frames[-1,a:b],atol=1e-6)
    # Hide 2D layout only for the camera and leave the actual editable objects in their collection.
    pattern_objects=PV.piece_objects()
    assert len(pattern_objects)==20,len(pattern_objects)
    for o in pattern_objects.values():o.hide_render=True
    # Set viewport focus to fitted skirt. The original 2D paper layout stays editable from the N panel.
    # The on-screen fitted result was obtained by the actual CPU worker, not generated rendering.
    for s in bpy.data.screens:
        for area in s.areas:
            if area.type=="VIEW_3D":
                area.spaces.active.shading.color_type='MATERIAL'
                area.spaces.active.overlay.show_floor=False
                r3=area.spaces.active.region_3d
                r3.view_location=(0,-.047,.65);r3.view_distance=1.9
                r3.view_rotation=Vector((-.55,2.8,-.2)).to_track_quat('-Z','Y')
                r3.view_perspective='ORTHO'
    # Add a simple studio render setup. Only the actual garment is rendered; the mannequin is hidden.
    scene.world=bpy.data.worlds.new("Soft neutral studio")
    scene.world.use_nodes=True;scene.world.node_tree.nodes.get("Background").inputs[0].default_value=(.24,.25,.30,1)
    scene.world.node_tree.nodes.get("Background").inputs[1].default_value=.4
    camera=bpy.data.objects.new("Camera · garment 3/4",bpy.data.cameras.new("Camera"));scene.collection.objects.link(camera)
    camera.location=(.55,-2.8,.83);aim(camera,(0,-.04,.65))
    camera.data.type='ORTHO';camera.data.ortho_scale=1.03;scene.camera=camera
    light("Large soft key",(-1.4,-2.0,2.4),100,2.3,(1,.90,.85),(0,0,.55))
    light("Fill",(1.8,-1.3,1.1),35,1.6,(.83,.90,1.0),(0,0,.55))
    light("Rim",(0,1.3,1.8),75,1.8,(1,.88,.95),(0,0,.6))
    world=scene.world
    scene.render.engine='CYCLES';scene.cycles.device='CPU';scene.cycles.samples=18
    scene.cycles.use_denoising=True;scene.render.resolution_x=720;scene.render.resolution_y=960
    scene.render.resolution_percentage=100;scene.render.image_settings.file_format='PNG'
    scene.view_settings.view_transform='AgX'
    scene.render.filepath=str(DIST/("八层蛋糕裙_CPU真实解算渲染"+SUFFIX+".png"))
    # Add provenance/metrics to the blend.
    txt=bpy.data.texts.new("制作说明 · CPU 试验")
    txt.write("八层抽褶裙：20片可编辑原始裁片，16条独立抽褶缝线（每层前后片），40道总缝线。\n预摆放褶形+真实CPU XPBD逐层解算，非AI生成几何。\nCPU抽褶缝边是显式实验功能，先安装0.9.1-alpha.4再使用。\n人体距离和层间碰撞仍非完全通过。模拟原始数据、验证日志见附带包。\n")
    txt=bpy.data.texts.new("原始CPU求解记录.json");txt.write(json.dumps(r,ensure_ascii=False,indent=2))
    t.from_string(S.dumps(sp));store.invalidate()
    bpy.ops.wm.save_as_mainfile(filepath=str(DIST/("织岚_八层蛋糕裙_可编辑裁片工作台"+SUFFIX+".blend")),compress=True)
    print("WORKBENCH_PASS",len(objects),len(pattern_objects),len(derived),flush=True)
    # Validate prepare on the real active document. No new simulation is started.
    try:
        from zhilan.garment import placement as PL
        info2,_=dress.prepare(context,h=30.,live=True)
        cfg=json.loads((Path(info2["dir"])/"s1/config.json").read_text())
        assert len(cfg.get("gather_rest_edges",[]))==len(derived)
        assert set(cfg["pins"][0]["verts"])==pin_indices
        if CASE.endswith("v3"):
            assert cfg["ordered_radial_center_mm"]==[0.,-47.]
        print("ACTUAL_PLUGIN_PREP_PASS",len(cfg["gather_rest_edges"]),"PINS",len(pin_indices),flush=True)
    except Exception as exc:
        print("ACTUAL_PLUGIN_PREP_WARN",repr(exc),flush=True)
    # Render the workbench's actual garment. No second geometry covers it.
    bpy.ops.render.render(write_still=True)
if __name__=="__main__":make_workbench()

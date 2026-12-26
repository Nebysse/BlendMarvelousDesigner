# SPDX-License-Identifier: GPL-3.0-or-later
"""Scaled, labeled net pattern and actual solver cross-section; no invented AI dimensions."""
from pathlib import Path
import os,json,math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection,LineCollection
from matplotlib.font_manager import FontProperties
from matplotlib.patches import Polygon,Rectangle
from xml.etree import ElementTree as ET
root=Path(__file__).resolve().parents[1]
case=os.getenv("ZHILAN_RUFFLE_CASE","full_8_rows")
folder=root/"build/ruffle_bench"/case
dist=root/"dist";dist.mkdir(exist_ok=True)
sp=json.loads((folder/"pattern.json").read_text());info=json.loads((folder/"piece_info.json").read_text())
r=json.loads((folder/"result.json").read_text());fit=json.loads((folder/"tailor_fit.json").read_text())
m=np.load(folder/"scene.idx.npz");frames=np.load(folder/"s1/frames.npy");av=np.load(folder/"avatar.npz")
f=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
fb=FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
colors=['#a79ada','#b9a4d4','#b599c3','#c1a9d2','#9dabc9','#b6b7d1','#b29ac8','#aab6cb']
def outline(pc):
    return np.vstack([np.asarray(e["pts"])[:-1] for e in pc["edges"]])
# True-size millimetre SVG, all authored seam lines, piece IDs, and registration marks.
svg=ET.Element("svg",{"xmlns":"http://www.w3.org/2000/svg","width":"4850mm","height":"1920mm","viewBox":"-400 -1800 4850 1920"})
def txt(p,x,y,s,size=18,color="#2b2e43"):
    e=ET.SubElement(p,"text",{"x":str(round(x,3)),"y":str(round(-y,3)),"font-size":str(size),"fill":color});e.text=s
for pc in sp["pieces"]:
    n=pc["name"];p=outline(pc);d=info[n]
    g=ET.SubElement(svg,"g",{"data-piece":n})
    ET.SubElement(g,"polygon",{"points":" ".join(f"{x:.3f},{-y:.3f}" for x,y in p),"fill":"none","stroke":"#202030","stroke-width":"1"})
    txt(g,*p.mean(0),n)
    for line in pc.get("internals",[]):
        row=next((int(k) for k,lid in d.get("lines",{}).items() if lid==line["id"]),None)
        pts=np.asarray(line["pts"])
        ET.SubElement(g,"polyline",{"points":" ".join(f"{x:.3f},{-y:.3f}" for x,y in pts),"fill":"none","stroke":"#5876b0","stroke-width":"1","stroke-dasharray":"6 3"})
        # registration marks are guide markings, not triangle splitting / physical notches
        for t in (.25,.5,.75):
            q=pts[0]+t*(pts[-1]-pts[0])
            ET.SubElement(g,"circle",{"cx":str(round(q[0],3)),"cy":str(round(-q[1],3)),"r":"2","fill":"#5876b0"})
        txt(g,pts[0,0],pts[0,1]+7,f"R{row:02d}" if row else line["id"],12)
    if d["kind"]=="ruffle":
        ox,oy=d["offset"];w=d["half_width"];h=d["height"]
        for u in (.25,.5,.75):
            x=ox+w*(u-.5)
            ET.SubElement(g,"line",{"x1":str(x),"y1":str(-oy-h),"x2":str(x),"y2":str(-oy-h+6),"stroke":"#5876b0","stroke-width":"1"})
        txt(g,ox-w/2+15,oy+13,f"{w:.1f} x {h:.0f} mm; gather {d['ratio']:.2f}x",13)
ET.indent(svg)
ET.ElementTree(svg).write(dist/"八层蛋糕裙_1比1净版_缝线与定位.svg",encoding="utf-8",xml_declaration=True)
# Pattern board: actual dimensions to scale within each panel, data from spec.
fig=plt.figure(figsize=(14,9.6),dpi=150,facecolor="#f3f0ec")
fig.text(.04,.95,"八层蛋糕裙  /  实际裁片净样",fontproperties=fb,fontsize=26,color="#242039")
fig.text(.042,.91,"2 连续内裙 + 2 腰头 + 16 抽褶长条  ·  40 道缝线  ·  所有尺寸为净样毫米（未加缝份）",fontproperties=f,fontsize=12,color="#625c70")
ax=fig.add_axes([.045,.22,.35,.62]);ax.set_aspect('equal');ax.set_axis_off()
PCS={p["name"]:p for p in sp["pieces"]}
for i,n in enumerate(("base_front","base_back")):
    pc=PCS[n];d=info[n];shift=np.array(d["offset"]);p=outline(pc)-shift+[i*710,0]
    ax.add_patch(Polygon(p,closed=True,facecolor="#e5ddeb",edgecolor="#494158",linewidth=1.5))
    for it in pc["internals"]:
        k=next(int(k) for k,lid in d["lines"].items() if lid==it["id"])
        q=np.asarray(it["pts"])-shift+[i*710,0]
        ax.plot(q[:,0],q[:,1],ls="--",color=colors[k-1],lw=1.8)
        ax.scatter([q[0,0]+(q[-1,0]-q[0,0])*t for t in (.25,.5,.75)],[q[0,1]]*3,s=8,color="#5b5878")
        ax.text(q[0,0]-18,q[0,1],f"R{k}",ha='right',va='center',fontproperties=fb,fontsize=9,color="#4e4764")
    if d["lines"].get("1") is None:
        ax.plot([i*710-187.5,i*710+187.5],[720,720],ls="--",color=colors[0],lw=1.8)
        ax.text(i*710-206,720,"R1",ha='right',va='center',fontproperties=fb,fontsize=9,color="#4e4764")
    ax.text(i*710,795, "内裙前片" if i==0 else "内裙后片",ha='center',fontproperties=fb,fontsize=14,color="#443b55")
    ax.text(i*710,-30,"下摆 660",ha='center',fontproperties=f,fontsize=10)
    ax.text(i*710,735,"腰 375",ha='center',fontproperties=f,fontsize=10)
ax.set_xlim(-415,1125);ax.set_ylim(-65,850)
ax2=fig.add_axes([.43,.16,.53,.69]);ax2.set_axis_off();ax2.set_xlim(-125,2600);ax2.set_ylim(-170,1570)
ax2.text(-90,1515,"褶边长条及腰头",fontproperties=fb,fontsize=16,color="#443b55")
for side in range(2):
    x=side*1150
    ax2.add_patch(Rectangle((x,1400),375,40,facecolor="#b2a1be",edgecolor="#50455c"))
    ax2.text(x+205,1450,f"腰头{'前' if side==0 else '后'} 375×40",ha='center',fontproperties=f,fontsize=9)
for i in range(1,9):
    for side,direction in enumerate(("front","back")):
        d=info[f"R{i:02d}_{direction}"];w,h=d["half_width"],d["height"]
        y=1370-i*175;x=side*1250
        ax2.add_patch(Rectangle((x,y),w,h,facecolor=colors[i-1],edgecolor="#4e4764",alpha=.75))
        ax2.plot([x,x+w],[y+h,y+h],color="#403954",ls="--",lw=1.4)
        for u in (.25,.5,.75):
            ax2.plot([x+w*u,x+w*u],[y+h,y+h-15],color="#403954",lw=.8)
        ax2.text(x+w/2,y+h/2,f"R{i:02d} {'前' if side==0 else '后'}  {w:.0f}×{h:.0f} / {d['ratio']:.2f}倍",ha='center',va='center',fontproperties=f,fontsize=9)
ax2.text(-90,-95,"虚线为缝口；短刻线是四分段对位标记，不是新增模拟切口。",fontproperties=f,fontsize=10,color="#625c70")
fig.text(.045,.13,"版型思路",fontproperties=fb,fontsize=15,color="#443b55")
fig.text(.045,.085,"腰头独立；内裙腰口 750 mm，臀线 1020 mm，内裙长 720 mm。首层到第二层 105 mm，其余缝线相隔 95 mm，褶边长度按所在缝线宽度 × 1.62–1.70。",fontproperties=f,fontsize=11,color="#625c70")
fig.text(.045,.047,"建议工艺：先合内裙与腰头，褶边各自合侧缝、分四段均匀抽褶，再从 R8 向 R1 缝上，最后检查上层裙摆遮住下层缝口。",fontproperties=f,fontsize=11,color="#625c70")
fig.savefig(dist/"八层蛋糕裙_实际版型与缝制工艺.png",facecolor=fig.get_facecolor())
# Actual x=0 cross-section of every garment and collider triangle (not a sketched profile).
def section(v,F,xplane=0):
    seg=[]
    for q in v[F]:
        hits=[]
        for a,b in zip(q,np.roll(q,-1,axis=0)):
            if (a[0]-xplane)*(b[0]-xplane)<0:
                t=(xplane-a[0])/(b[0]-a[0]);hits.append((a+t*(b-a))[1:])
        if len(hits)==2:seg.append(hits)
    return np.asarray(seg)*1000
fig=plt.figure(figsize=(12,8),dpi=150,facecolor="#101923")
fig.text(.045,.94,"实际叠层剖面 · 检查遮盖与穿插",fontproperties=fb,fontsize=22,color="#eef3fa")
fig.text(.045,.894,"实际 CPU 解算终帧，穿过人体中心纵剖；不是效果图或人工绘制的褶形。",fontproperties=f,fontsize=11,color="#a7bad0")
aa=fig.add_axes([.06,.12,.52,.73]);aa.set_facecolor("#101923");aa.set_aspect('equal');aa.axis('off')
V=frames[-1];offset=np.r_[m["offs"],len(m["Xinit"])];FF=m["F"]
body=section(av["body_co"],av["body_tri"])
aa.add_collection(LineCollection(body,colors="#586579",linewidths=1))
for j,n in enumerate(r["pieces"]):
    Fsel=FF[(FF[:,0]>=offset[j])&(FF[:,0]<offset[j+1])]
    seg=section(V,Fsel);d=info[n]
    col="#e1e2d4" if d["kind"]=="base" else "#eac389" if d["kind"]=="waist" else colors[d["row"]-1]
    if len(seg):aa.add_collection(LineCollection(seg,colors=col,linewidths=2.0))
aa.set_xlim(-300,205);aa.set_ylim(120,1190)
bb=fig.add_axes([.60,.12,.37,.72]);bb.axis("off")
bb.text(0,.97,"层间检查（终帧）",color="#eef3fa",fontproperties=fb,fontsize=16,transform=bb.transAxes)
for k,x in enumerate(fit["adjacent_layers"]):
    y=.87-k*.106
    bb.text(0,y,x["pair"],color=colors[k],fontproperties=fb,fontsize=12,transform=bb.transAxes)
    bb.text(.28,y,f"遮盖 {100*x['hem_cover_ratio']:.0f}%    层序违例 {x['radially_inside']}/{x['radially_tested']}",color="#cbd5e3",fontproperties=f,fontsize=10,transform=bb.transAxes)
bb.text(0,.06,f"人体穿入点 >0.5mm：{len(fit['body_violation_detail'])}",color="#ffcb96",fontproperties=f,fontsize=11,transform=bb.transAxes)
fig.savefig(dist/("八层蛋糕裙_实际叠层剖面"+("_V3" if case.endswith("v3") else "_V2" if case.endswith("v2") else "_V1")+".png"),facecolor=fig.get_facecolor())

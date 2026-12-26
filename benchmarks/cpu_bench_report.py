# SPDX-License-Identifier: GPL-3.0-or-later
"""Make CSV/Markdown and real geometry visualization from completed CPU benchmark outputs."""
import os,json,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
root=Path(__file__).resolve().parents[1]
folder=Path(os.environ.get("ZHILAN_BENCH_OUT",root/"build/cpu_garment_benchmarks"))
dist=folder/"report";dist.mkdir(exist_ok=True)
titles={"skirt_layered_seq":"双层裙 · 顺序解算","skirt_layered_all":"双层裙 · 同时解算",
"top":"无袖上衣 · 25mm","dress":"连衣裙 · 腰缝","skirt_avatar":"内置人体 · 半裙","top_fine":"无袖上衣 · 15mm","skirt_three":"三层裙 · 顺序解算"}
results=[]
for name in titles:
    f=folder/name/"result.json"
    if f.exists():results.append(json.loads(f.read_text()))
fields=["case","grid_mm","pieces","vertices","triangles","stitches","collider_triangles","frames","mesh_seconds",
        "worker_wall_seconds","mean_ms","median_ms","p95_ms","initial_seam_p95_mm","final_seam_p95_mm",
        "initial_seam_max_mm","final_seam_max_mm","initial_inside_05mm","final_inside_05mm","final_deepest_mm","initial_radial_inside","final_radial_inside","radial_tested",
        "initial_interlayer_overlap_pairs","final_interlayer_overlap_pairs","final_area_ratio","final_edge_error_p95_percent","near_degenerate_faces","pinned_drift_mm"]
out=[]
for r in results:
    i,f=r["initial"],r["final"]
    out.append(dict(case=r["case"],grid_mm=r["settings"]["h"],pieces=len(r["pieces"]),vertices=r["vertices"],
                    triangles=r["triangles"],stitches=r["stitches"],collider_triangles=r["collider_triangles"],frames=r["frames"],
                    mesh_seconds=r["mesh_seconds"],worker_wall_seconds=r["worker_wall_seconds"],
                    mean_ms=r["mean_ms"],median_ms=r["median_ms"],p95_ms=r["p95_ms"],initial_seam_p95_mm=i["seam_p95_mm"],
                    final_seam_p95_mm=f["seam_p95_mm"],initial_seam_max_mm=i["seam_max_mm"],final_seam_max_mm=f["seam_max_mm"],
                    initial_inside_05mm=i["body_inside_05mm"],final_inside_05mm=f["body_inside_05mm"],
                    final_deepest_mm=f["body_inside_deepest_mm"],initial_radial_inside=i.get("radial_outer_inside_05mm"),
                    final_radial_inside=f.get("radial_outer_inside_05mm"),radial_tested=f.get("radial_tested"),initial_interlayer_overlap_pairs=i["interlayer_overlap_pairs"],
                    final_interlayer_overlap_pairs=f["interlayer_overlap_pairs"],final_area_ratio=f["area_ratio"],
                    final_edge_error_p95_percent=f["edge_error_p95_percent"],near_degenerate_faces=f["near_degenerate_faces"],
                    pinned_drift_mm=r["pinned_drift_mm"]))
with (dist/"CPU服装Benchmark.csv").open("w",encoding="utf-8-sig",newline="") as fp:
    w=csv.DictWriter(fp,fields);w.writeheader();w.writerows(out)
lines=["# 织岚 0.9.1-alpha.3 · CPU 服装 Benchmark","",
       "Blender 5.3 实际制版器约束三角剖分 → 原始索引与缝线 → CPU XPBD 原生 worker。使用有限帧数的实测快照，不是渲染模拟或 AI 图像。",
       "", "统一条件：QUICK、每秒 60 输出帧、120 Hz 子步、7 次约束迭代 / 子步、重力 9.81 m/s²、2mm 人体碰撞间距、纸样原长、顶端硬固定点。顺序裙每 25 步释放下一层，固定之前层（定时释放，不代表自动收敛）。其余同时解算。真实人体由插件内 CC0 Avatar 静态简化而来，其余为可控椭圆截面躯干。",
       "", "| 项目 | 裁片 | 三角面 | 缝点 | 帧 | 平均 ms/帧 | 最大缝隙(初→末) mm | 最终 P95 mm | 人体穿入顶点 >0.5mm(初→末) | 层间 BVH 重叠对(初→末) | 径向层序违例(末) |",
       "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
for r in out:
    overlap="—" if r["final_interlayer_overlap_pairs"] is None else f'{r["initial_interlayer_overlap_pairs"]}→{r["final_interlayer_overlap_pairs"]}'
    radial="—" if r["final_radial_inside"] is None else f'{r["final_radial_inside"]}/{r["radial_tested"]}'
    lines.append(f'| {titles[r["case"]]} | {r["pieces"]} | {r["triangles"]} | {r["stitches"]} | {r["frames"]} | {r["mean_ms"]:.1f} | {r["initial_seam_max_mm"]:.2f}→{r["final_seam_max_mm"]:.2f} | {r["final_seam_p95_mm"]:.2f} | {r["initial_inside_05mm"]}→{r["final_inside_05mm"]} | {overlap} | {radial} |')
lines += ["","## 指标解释","",
    "- 制版耗时受缓存冷热影响，速度只计 CPU worker 的实际每帧 step 时间；原始 JSON 另含 meshing / 含启动和输出的 worker wall time。每个案例串行运行，不是 Windows GPU 测速或 MD 性能对比。",
    "- 缝口最大值、P95：对应缝点欧式距离；接近 0 表示缝合较紧，但不单独证明整衣质量。",
    "- 人体穿入顶点：以静态碰撞代理最近三角面法线的带符号距离计算；不是连续碰撞检测，也不保证边或面无穿插。",
    "- 径向层序检查：对每个有内层命中的外层顶点沿同高径向投射，外层在内层最外侧命中点以内超过 0.5mm 就记作违例。它只适用于环绕裙的静态形态，不代表通用碰撞结论。",
    "- 层间 BVH 重叠对：内外层三角形 BVH overlap 的候选相交统计，不能将零解释为动态全过程无碰撞。表中为初/末快照。",
    "- 形变：相对于二维纸样的总面积比和边长误差 P95，详见 CSV。近退化面是面积小于纸样三角面 5% 的面。边长误差并不等价于完整面料标定。",
    "- 硬固定点：最终相对初始位移；所有案例有限帧数、未经收敛保证，不进行主观伪造的 PASS 判定。较大的误差/穿插是改进方向而非隐藏或删除的数据。",
    "- Blender 检查文件使用真实 worker 输出作为形态键，时间轴关键采样点是实际输出，其间是插值；不是可重复启动的实时模拟工作台。原始输入、配置、输出完整保存在数据包。",
    ""]
system=folder/"system.json"
if system.exists():
    hw=json.loads(system.read_text())
    lines += ["## 运行环境","",f"Blender {hw['blender']}；{hw.get('cpu_description') or hw.get('cpu') or 'CPU'}；{hw['logical_cpu']} 逻辑 CPU。CPU XPBD Quick，无 GPU 对比。",""]
by={r["case"]:r for r in out}
lines += ["## 可复测结论",""]
if "skirt_layered_seq" in by and "skirt_layered_all" in by:
    a,b=by["skirt_layered_seq"],by["skirt_layered_all"]
    lines.append(f"- 同款双层裙，顺序耗时 {a['mean_ms']:.1f} ms/帧、同时 {b['mean_ms']:.1f} ms/帧；终帧最大缝口 {a['final_seam_max_mm']:.3f} / {b['final_seam_max_mm']:.3f} mm。顺序模式先只模拟内层，再冻结内层，因此每帧工作量不同，不能当作求解器本身加速比例。")
    lines.append(f"- 双层裙终帧 BVH 重叠候选数：顺序 {a['final_interlayer_overlap_pairs']}、同时 {b['final_interlayer_overlap_pairs']}；目前均未达到零层间穿插的目标，应优先优化层间碰撞、宽相位与连续接触。")
if "top" in by and "top_fine" in by:
    a,b=by["top"],by["top_fine"]
    lines.append(f"- 同款上衣 25→15 mm：{a['triangles']}→{b['triangles']} 三角面；CPU 平均 {a['mean_ms']:.1f}→{b['mean_ms']:.1f} ms/帧；约 {b['mean_ms']/a['mean_ms']:.2f} 倍耗时。")
lines.append("- 建议回归验收阈值（项目暂定，非行业标准）：终帧最大缝口 ≤2 mm、人体穿入超过 0.5mm 的顶点为 0、近退化面为 0；多层另外要求层序违例与 BVH 重叠候选清零。单帧指标不代替全过程检查。")
for r in out:
    ok=r["final_seam_max_mm"]<=2 and r["final_inside_05mm"]==0 and r["near_degenerate_faces"]==0
    layers_ok=(r["final_interlayer_overlap_pairs"] or 0)==0 and (r["final_radial_inside"] or 0)==0
    lines.append(f"  - {titles[r['case']]}：基础指标{'达标' if ok else '未达标'}；"+("层间指标达标" if layers_ok else "层间指标未达标") if r["final_interlayer_overlap_pairs"] is not None else f"  - {titles[r['case']]}：基础指标{'达标' if ok else '未达标'}。")
lines.append("")
failed=[name for name in titles if not (folder/name/"result.json").exists()]
if failed:lines+=["## 未完成项目", ", ".join(failed)]
(dist/"CPU服装Benchmark报告.md").write_text("\n".join(lines),encoding="utf8")
# Data-driven proof: show actual final mesh; no artificial garment visualization.
font=Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
fp=FontProperties(fname=str(font)) if font.exists() else FontProperties()
cols=4 if len(results)>6 else 3
fig=plt.figure(figsize=(18 if cols==4 else 15,10),dpi=155,facecolor="#111a25")
fig.text(.045,.95,"织岚  ·  CPU 布料 Benchmark",color="#eef4ff",fontproperties=fp,fontsize=28)
fig.text(.046,.91,"真实裁片三角网格与实际求解终帧 · 28mm / 25mm / 15mm · 统一重力与 2mm 人体碰撞间距",color="#9bb4c9",fontproperties=fp,fontsize=13)
for k,r in enumerate(results):
    d=folder/r["case"]; ax=fig.add_subplot(2,cols,k+1,projection="3d");ax.set_facecolor("#111a25")
    m=np.load(d/"scene.idx.npz");frames=np.load(d/"s1/frames.npy");F=m["F"];off=np.r_[m["offs"],len(m["Xinit"])]
    avatar=np.load(d/"avatar.npz");x=frames[-1];v=avatar["body_co"];bf=avatar["body_tri"]
    # Crop body to garment region in view without changing collision data.
    lo,hi=x.min(0),x.max(0)
    mask=(v[bf][:,:,2].min(1)<hi[2]+.11)&(v[bf][:,:,2].max(1)>lo[2]-.12)
    bc=Poly3DCollection(v[bf[mask]],facecolors="#738297",edgecolors="none",alpha=.30);ax.add_collection3d(bc)
    for i,n in enumerate(r["pieces"]):
        ff=F[(F[:,0]>=off[i])&(F[:,0]<off[i+1])]
        color="#9b8ac8" if n.startswith(("outer","skirt")) else "#5d75a3" if n.startswith("inner") else "#91c7c9"
        coll=Poly3DCollection(x[ff],facecolors=color,edgecolors="#26384d",linewidths=.16,alpha=.95);ax.add_collection3d(coll)
    span=max(float(np.ptp(x[:,0])),float(np.ptp(x[:,2]))+.05,.35)
    mid=(lo+hi)/2
    ax.set_xlim(mid[0]-span/2,mid[0]+span/2);ax.set_ylim(mid[1]-span/2,mid[1]+span/2);ax.set_zlim(mid[2]-span/2,mid[2]+span/2)
    ax.set_box_aspect((1,1,1));ax.view_init(elev=9,azim=-78);ax.set_axis_off()
    ax.set_title(titles[r["case"]],color="#f0f6ff",fontproperties=fp,fontsize=15,pad=2)
    z=r["final"]
    ax.text2D(.06,.02,f'{r["triangles"]:,} 面 · {r["mean_ms"]:.0f} ms/帧 · 缝隙 P95 {z["seam_p95_mm"]:.3f} mm',color="#bccbdb",fontproperties=fp,fontsize=10,transform=ax.transAxes)
if len(results)==7:
    ax=fig.add_subplot(2,cols,8);ax.set_axis_off()
    ax.text(.08,.84,"关键发现",color="#edf4ff",fontproperties=fp,fontsize=20,transform=ax.transAxes)
    ax.text(.08,.68,"双层裙顺序 / 同时",color="#9bb4c9",fontproperties=fp,fontsize=13,transform=ax.transAxes)
    a,b=by["skirt_layered_seq"],by["skirt_layered_all"]
    ax.text(.08,.57,f"径向层序违例：{a['final_radial_inside']} / {b['final_radial_inside']}",color="#d5c6f3",fontproperties=fp,fontsize=17,transform=ax.transAxes)
    ax.text(.08,.41,"三层裙仍有明显层间穿插",color="#f1bf84",fontproperties=fp,fontsize=13,transform=ax.transAxes)
    ax.text(.08,.23,"下一步：改进多层自碰撞",color="#9bb4c9",fontproperties=fp,fontsize=13,transform=ax.transAxes)
fig.subplots_adjust(left=.03,right=.98,top=.86,bottom=.08,hspace=.23,wspace=.02)
fig.text(.045,.035,"终帧几何可视化（非 AI 图像）；穿插和缝合质量见表格，无 GPU 或收敛等价性声明。",color="#9bb4c9",fontproperties=fp,fontsize=10)
fig.savefig(dist/"CPU服装Benchmark终帧.png",facecolor=fig.get_facecolor())
print("report cases",len(results))

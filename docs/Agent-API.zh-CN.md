# 织岚 · Agent API v1 / 裁片网格工作台

适用于 Blender 5.3+ 扩展 0.9.1-alpha.4。此 API 是 Blender 内部 Python/JSON 接口，不是额外的 HTTP 服务。可由 Blender MCP 的主线程 Python 执行入口或 Blender Python 控制台调用；不依赖模拟鼠标点击或屏幕分辨率。

## 人类工作流

在 3D 视图 N 面板 → 织岚 → **裁片网格**：顶部是全局粒子间距、当前服装总面数与实际面数预检；下方可搜索裁片，每页 8 片。点击裁片名称选中它、点击右侧面数打开设置弹窗。可选择三种模式：

- 继承全局：大面积裁片统一调节。
- 粒子间距：2–30 mm，数值越小网格越密。
- 目标面数：4–100,000 个模拟三角面，按当前纸样净面积换算粒子间距。例：400 面目标不保证恰好 400 面。
- 「计算实际面数」调用与正式模拟相同的网格生成和约束三角剖分，不启动动力学，也不替换目前成衣的形状。
- 核心原则：缝合优先，两个不等密度的边仍使用匹配的缝合采样。镜像裁片取双方较小的粒子间距。关闭裁片不计入模拟总面数。提示表明有效密度可能受镜像或细密缝边影响。面数不是硬上限，内部线、孔、折线、缝边均可能改变实际数量。
- 设置写入同一个裁片 spec，保存 .blend 后保留；修改纸样面积后自动重新计算目标模式的间距。有效间距的夹限仍为 2–30 mm。预检实际值会在 spec 或全局间距变化后失效。

## Agent 入口与结果

~~~python
from bl_ext.user_default.zhilan import api
r = api.execute({"version": 1, "action": "inspect"})
assert r["ok"], r
revision = r["result"]["revision"]
print(r["result"]["pieces"])
~~~

扩展若安装在不同的扩展仓库，包路径随其仓库 ID 变化。另一个不依赖安装位置的入口：

~~~python
import bpy, json
bpy.ops.zhilan.agent_command(request_json=json.dumps({
    "version": 1, "action": "inspect"
}))
result = json.loads(bpy.context.window_manager["zhilan_agent_result"])
~~~

每个响应含 version、ok、action、result 或 error；异常时检查 ok，不要仅依赖操作符返回 FINISHED。写入前必须获取当前 revision，写入后使用返回的新 revision。API 仅操作当前活动服装，不会启动外部服务、执行任意代码、自动保存或推送文件；inspect 查询裁片名称、状态、边 ID、缝线、当前模拟配置与状态。pattern 输出完整的可读纸样。

### 原子批量网格设置

~~~python
updates = [
    {"piece":"前片", "mesh":{"mode":"faces", "faces":400}},
    {"piece":"后片", "mesh":{"mode":"distance", "mm":20}},
    {"piece":"领片", "mesh":{"mode":"inherit"}}
]
plan = api.execute({"version":1,"action":"plan_mesh",
                    "revision":revision,"updates":updates})
assert plan["ok"], plan
r = api.execute({"version":1,"action":"apply_mesh",
                 "revision":revision,"updates":updates})
assert r["ok"], r
revision = r["result"]["revision"]
pre = api.execute({"version":1,"action":"preview_mesh","limit":200000})
assert pre["ok"], pre
print(pre["result"]["total_faces"], pre["result"]["invalid_pieces"])
~~~

预检返回每片实际顶点、三角面、有效间距、是否剖分有效、有无更细的缝合邻片、总缝线采样数；limit 是预估的资源保护上限，不是实际面数硬限制。任何无效裁片、重复 ID、非有限值、超范围密度或过期 revision 会在写入前拒绝整个批次。拓扑修改在模拟运行中拒绝执行。

### 其它确定性的控制命令

| action | 附加字段 |
|---|---|
| inspect / pattern | 无 |
| set_global_distance | revision, mm (2–30) |
| set_seam_gather | revision, seam, side（a/b/none；CPU 纸样原长实验） |
| set_piece_state | revision, piece, state (active/freeze/off_all), solo (可选，默认与镜像联动) |
| add_boundary_seam | revision, a, b；每侧 {piece, from:[edge_id,t], to:[edge_id,t], dir:1 或 -1}；t 在 0–1 |
| configure_simulation | revision, settings（backend CPU/GPU、quality QUICK/BALANCED、gravity/floor/ordered_radial 布尔值、radial_center_mm 两个有限数字、body_recovery_mm 0–30） |
| start_simulation | revision（有 3D 视图、已放置的纸样时，经 GUI 原生模拟入口启动） |
| stop_simulation | 无（请求停止并保留布形） |

先查 inspect 的边 ID，确定两侧缝合方向；add_boundary_seam 使用与 GUI 同样的镜像缝线规则。复杂内部线和 M:N 缝合目前通过原生工具制作。初始创建裁片、编辑尺寸仍可直接走已有 Blender 操作符：

~~~python
bpy.ops.zhilan.add_shape(kind="RECT", width=200, height=120, piece_name="前片")
bpy.ops.zhilan.add_shape(kind="TRAPEZOID", width=200, top_width=100, height=120, piece_name="后片")
bpy.ops.zhilan.split_outline(piece="前片", edge="E1", mode="EVEN", parts=4)
bpy.ops.zhilan.curve_edge(piece="后片", edge="E3", mode="BEND", rise=12)
~~~

CPU XPBD 是预览后备模式，不是 NeDO 的完全等价实现。Linux 云测试覆盖安装、裁片生成、批量预检、缝线、持久化及 CPU worker；GUI 模拟启动/停止仍需有显示的真实会话验证。

[返回审查总览](README.md)

# 织岚 GPU 面料、缝线和弹力核查

版本 `cd85587`。文件行号相对于 `zhilan/`，下文 `N/` 指 `solver/nedo/`。本附录核查实时 GPU 的输入与求解公式。没有启动 Blender 或 OpenCL，没有修改插件、安装副本和工程。结果仅适用于指定输入，无法单独判定手动拖拽后某个点残留的原因。

在仓库根执行 `python -B benchmarks/cloth_audit/fabric/probe.py`，使用 NumPy 与仓库的 Windows x64 原生库。脚本在真实 `Preview` 进入 GPU 初始化之前截取参数，调用原生 CPU 的三角形、材料、拓扑和铰链计算，并单独调用实时参数更新。结果保存在 [面料实测记录](../../benchmarks/cloth_audit/results/fabric.json)。A 表示已通过局部代码或原生函数复现，B 表示源码和解析推导，C 表示待真实场景验证。下述 P1/P2 为修复建议顺序。

## P1　缝线开关在运行中未传到物理约束（A）

`ui/panels.py:877–880` 提供运行中的 On/Off。`operators/garment.py:659–671` 修改纸样，`core/recipe.py:299–303` 生成 `seams_off`，`dress.py:5972–5975` 写入 params.json，`solver/nedo_live.py:141` 调用求解器。给 `N/engine.py:259–275` 的 `Preview.params` 发送仅含 `seams_off` 的更新，读取跟踪只命中 `elastic, nedo_stabilize, gravity, frozen`。本轮已经合并的缝点没有从共享顶点分离。现场感觉像被邻片拉住时，须同时核验缝线开关和冻结状态。

建议先在运行中标明停止后重新生成才生效。若实现实时开关，保留从缝线 ID 到每对原始点的映射。普通点对更新弹簧及投影，已合并点需要拆分并重建质量、接触过滤、固定状态和当前速度。验收要分别测试已合并、未合并、与冻结片相接的三种缝。

## P1　可编辑材料参数与 GPU 实际输入不一致（A、B）

- `operators/garment.py:1934–1961,1999–2004` 与 `ui/tool_tab.py:1094–1105,1140–1150` 允许编辑显示经向、纬向、剪切、弯曲、滞回和克重。`core/fabric.py:248–253,403–436`、`core/recipe.py:73–80,112–124`、`dress.py:3153–3162,3320–3321` 写入默认面料和各片参数。
- `N/engine.py:148–177,201–203` 明确使用独立的各向同性预览。`N/core/solver.py:406–418` 和 `N/core/native/nedo_ocl_kernels.h:435–452` 根据两个方向对称的面积和拉伸项求梯度。改变经、纬、剪切及滞回输入至 100 倍，本例截获的 `tri_ke/tri_ka` 仍为 12/24，质量与弯曲系数也相同。两个数是当前本构系数，不能直接分别当作经纬刚度。
- 克重允许 1–2000 g/m²，GPU 入口截到 50–350 g/m²。默认面料未被逐片覆盖时，弯曲倍率等于自身 D 除以自身 D 再开方。默认 D 由 2 改成 8 µN·m，该片非缝顶点的系数保持 4.5×10⁻⁵，独立 D=8 的副片却从 9×10⁻⁵ 降为 4.5×10⁻⁵。跨面料对比会受默认面料选择影响。
- `properties.py:750–752` 抗拉对应面内整体刚度，`N/elastic.py:129–137` 通过缩放积分面积实现，剪切和面积阻力也被放大。`N/engine.py:121–128` 还令整片禁止临时合并。原先满足合并条件的一对点，抗拉 1→1.01 使合并数 1→0、剩余缝点对 0→1。该逻辑有收褶用途，应与面料调整分开配置。

建议面板显示该后端实际生效值与截幅。逐面保留从纸样经纬方向到局部切平面的变换，分别处理经纬拉力及剪切，按绝对 D 与网格尺度计算铰链权重。改变梯度尺度后，须复查学习优化器的稳定范围。验收用纵横各 10% 的单轴延伸、45° 斜拉、循环卸载和双面料互换默认项，记录反力、滞回曲线与重力下的悬臂挠度。

## P1　混合材料缝点质量和弯曲系数（A）

1. 两三角形面积 50、200 mm²，分别 100、300 g/m²，共缝一个同位置点。按面质量应为 65 mg。原生计算合并后 60.000008 mg，约 −7.69%，分开后 65 mg。`N/engine.py:157–159,201–203` 对材料克重取算术均值，`N/core/native/nedo_frame.h:703,710–711` 和 `N/core/solver.py:209` 再乘两侧面积之和。`N/paper_metric.py:45–49` 切换纸样原长后仍然只有面积累加。按原始面向每个角点分摊 `ρ_f A_f / 3`，按合并映射累加。保留逐顶点密度接口时再除以合并后的顶点面积。
2. 同一对三角形共享的铰链端点有不同系数。仅置换顶点编号并同步更新面索引，所得铰链系数从 6.75×10⁻⁵ 变成 4.5×10⁻⁵。`N/core/native/nedo_frame.h:786,800` 把小编号置前，`N/core/geometry.py:334–337` 仅取首端点。优先按相邻两面及各自贡献高度进行对称组合，并增加随机编号置换回归。

## P2　弯曲和缝合都随离散密度改变（B）

`N/core/geometry.py:301–305` 和 `N/core/solver.py:213–216` 取初始三维共享边长乘局部系数。`N/core/native/nedo_ocl_kernels.h:475–483` 使用零目标二面角。设一段圆柱条带，轴长 100 mm，沿弧长分成 n 段，每个内铰链转角 1/n 弧度。当前梯度对应的总能量为 `(n−1)·k·0.1·(1/n)²/2`。n 为 10、20、40 时，在 k=4.5×10⁻⁵ 下得到约 0.203、0.107、0.055 µJ。该数值是公式推导，未运行 GPU 圆柱模拟。小于 0.5 mm² 的相邻三角形还会触发法向近零保护而跳过该铰链。建议启用以内侧参考面积和边长比例归一化的壳弯曲项，以 3/6/12 mm 三档重复悬臂、圆柱和泡泡袖试验。`core/recipe.py:34–36` 已记录旧路径的间距标定，不能直接沿用其系数。

`N/seams.py:21–59` 对一对一、非固定、距离至多 12 mm 且合并后面质量合格的缝点做临时合并。`N/engine.py:127–128,177` 给剩余点使用固定 30 的弹簧系数。`N/core/native/nedo_ocl_kernels.h:497–504` 的逐点力没有按缝段长度积分，但 `N/core/native/nedo_ocl_impl.h:2313–2328` 还会挑选唯一配对进行 `nedo_ocl_kernels.h:175–207` 的位置投影。多对一配对不参与这一投影，不能用普通两片闭合推断褶边效果。显式抽褶缝边仅向 CPU 试验开放，见 `ui/panels.py:885–894`、`dress.py:3467–3472`。建议同一袖山分别按等长、1.3∶1 和 2∶1 装配，检查缝线间隙、过伸与袖口周长，并用弧长采样和权重统一多对一与一对一的约束强度。

## P2　松紧线覆盖、目标长度和实时编辑（A）

|触发条件|复现值|处理建议|
|---|---|---|
|高 10 mm 的直角三角形，松紧线贴底边。宽度合法下限为 2 mm，见 `operators/elastic_edge.py:141–145`|宽度 2、3、4 mm 分别命中 0、0、1 面。`N/elastic.py:8–31,190–197` 仅判断面心，未覆盖时静默跳过|用线带与三角形相交面积加权。至少在命中为零时报告裁片和边|
|原始纸样边长 10 mm，未开纸样原长。初始三维长度为原长的 1、1.5、2 倍|目标 30% 被 `N/elastic.py:43–58` 的单次限幅变成 30%、37.5%、50%。这些是静止度量，未测最终动态边长|保留稳定性上限，逐步逼近目标并报告可达范围|
|整片含自定义方向 [1,0] 与强度 0.6，从 70% 恢复 100% 再改回 70%|`core/recipe.py:303` 仅传比例，`N/elastic.py:261–268` 删除后重建只剩片名与比例。失去方向和强度，回落到主轴与默认 0.3|实时传完整条目，或把停用状态与作者参数分开保存|

`properties.py:758–759` 默认关闭纸样原长。`N/engine.py:201–210` 首次构建模型时以当前 3D 形状为自然度量。若再次启动时以拉歪的成衣作为输入，局部伸长可能成为新的自然长度（C）。这无法解释同一轮松手后立刻残留固定点。建议将同一轮松手恢复测试与停止再启动的度量继承测试分开。

## 对照研究与取舍

- [A Finite Element Formulation of Baraff-Witkin Cloth](https://graphics.cs.yale.edu/sites/default/files/tkim_sca2020.pdf) 解释经纬拉伸和纤维耦合剪切的各向异性能量及不定性。可先复用论文的能量和梯度验证方向，现有预览优化器没有直接使用其隐式 Hessian 求解。
- [Data-Driven Elastic Models for Cloth: Modeling and Measurement](https://graphics.berkeley.edu/papers/Wang-DDE-2011-08/Wang-DDE-2011-08.pdf) 及[样本补充参数](https://graphics.berkeley.edu/papers/Wang-DDE-2011-08/material_parameters.pdf) 给出十种织物的实测建模。适合设计棉布经纬和弯曲测量，不宜把论文的参数表原样填进另一种本构。
- [Discrete Shells](https://www.cs.columbia.edu/cg/pdfs/10_ds.pdf) 用参考边长和相邻三角形高度构造几何权重。[Simulation of Clothing with Folds and Wrinkles](https://www-graphics.stanford.edu/papers/cloth2003/cloth.pdf) 支持非零静止角。优先修复尺度依赖，再为有意压褶增加静止角，避免把摆放时的每道褶都固定。
- [True Seams: Modeling Seams in Digital Garments](https://gabrielcirio.gitlab.io/projects/trueseams/trueseams.html) 在二维处理叠合、折边、褶量与缝制顺序。适合升级袖山与袖口的缝合对应。完整多层几何会增加碰撞负担。
- [Modeling and Estimation of Internal Friction in Cloth](https://studios.disneyresearch.com/2013/11/01/modeling-and-estimation-of-internal-friction-in-cloth/) 利用内部摩擦描述滞回，可指导加载卸载试验。实现时须增加历史状态，并在复位时清空。未接入前不应将鼠标松手后的悬停解释为材质滞回。
- [Estimating Cloth Elasticity Parameters From Homogenized Yarn-Level Models](https://arxiv.org/abs/2401.15169) 将纱线级响应拟合成面料级非线性模型，包含斜向弯曲。适合后续离线材料库标定，需要有可信织物样本和纱线参数。

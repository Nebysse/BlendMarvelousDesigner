[返回审查总览](README.md)

# 布料模拟研究与织岚的选型

目标是让纸样从自由下落、缝合、贴身、抓取到松手都能连续运行，既有结构的服装可以局部调整。以下把研究结论和本项目建议分开。引用以作者论文、项目页、实现与文档为主。未在本机跑论文作者的完整基准，也没有获得或验证 Marvelous Designer 的内部实现。

**建议保留当前 NeDO 后端作为基线。** 先补足接触与状态记录，然后对比预测、截断与最后提交的单项改动。VBD 可用作同类隐式求解对照，XPBD 适合保留轻量后备，C-IPC 和保守连续碰撞检测适合给小规模基准做独立复核。目前证据不足以支持整套替换求解器或直接重训。

## 一　重力、抓取和解算收敛

| 论文或实现 | 可借鉴的机制 | 在织岚怎样验证 |
|---|---|---|
| [Baraff 与 Witkin，Large Steps in Cloth Simulation](https://www.cs.cornell.edu/courses/cs667/2005sp/readings/baraff98.pdf) | 隐式积分处理刚性面内力，求解中显式处理运动约束 | 用小片隐式高精度参考解检查大步稳定性与数值耗散。对照无载刚体平移、固定角下垂、袖口受拉三组 |
| [Vertex Block Descent，第 6 页图 5–6](https://graphics.cs.utah.edu/research/projects/vbd/vbd-siggraph2024.pdf#page=6) | 逐顶点块下降，用惯性与历史加速度选取初值。固定迭代数下，初值可改变重力响应和伸长 | 分开比较静止释放、持续接触、突然松手，记录预测和迭代分别贡献的位移。旧速度接近零不能单独证明存在支撑 |
| [Newton 的 VBD 求解器文档](https://newton-physics.github.io/newton/latest/solvers/vbd.html) | 公开的布料三角形、弯曲边、碰撞刷新和求解器参数接口 | 在相同网格、密度、时间步和外力下交叉验证。先对齐本构、厚度和接触模型，不能只抄同名系数。文档标记为实验性接口 |
| [Neural Deformable Optimizer 项目](https://ankachan.github.io/Projects/NeDO/)、[论文](https://arxiv.org/abs/2612.31513)、[独立实现](https://github.com/zhojyu/nedo) | 神经网络反复给出隐式增量势的优化更新，历史梯度、上次更新和接触截断共同影响下一步 | 记录初始梯度、各轮更新模长、截断前后位移、最终残差。先判断更新本身过小，还是大部分更新在接触阶段被丢弃 |
| [Projective Dynamics](https://users.cs.utah.edu/~ladislav/bouaziz14projective/bouaziz14projective.pdf) | 把能量优化分解为局部投影与全局线性求解，固定结构允许复用部分计算 | 可作为固定裁片拓扑的拉伸和弯曲对照。实时拆缝、重网格、变化的约束权重会影响复用，必须计入更新成本 |
| [XPBD](https://mmacklin.com/xpbd.pdf) 与 [PositionBasedDynamics 代码](https://github.com/InteractiveComputerGraphics/PositionBasedDynamics/blob/master/PositionBasedDynamics/XPBD.cpp#L12-L57) | 柔度按子步时长平方缩放，每个子步重置乘子，同一子步内累积 | CPU 距离约束已具备这一结构。优先把抓取目标从每迭代固定比例插值改为可标定的柔顺约束，并单独控制释放时保留的动量 |
| [Small Steps in Physics Simulation](https://mmacklin.com/smallsteps.pdf) | 在一定预算下，较多小子步、较少内迭代能改善某些系统的刚度和阻尼误差。跨步复用候选需要覆盖运动范围 | 同时做等迭代和等墙钟两组测试。移动鼠标、冲突缝线和接触释放可能使原来预测的路径失效，因此要有提前刷新条件 |

[本地来源说明](../../zhilan/solver/nedo/NOTICE.txt)记录了 BlenNedo 移植、学习权重和本地 GPU 改动。其批量预测、临时缝点合并、受限邻域及提交时的位置校正共同构成本版行为。论文中的无穿透结果不能直接用作这个插件的验收结果。

### 最小验证顺序

1. 用平移不产生应变的片测试重力。在无支撑、无接触子集中，计算质量加权质心速度增量，与相同阻尼离散参考作差。另测铰链和固定边，避免过强预测把固定点附近拉长。
2. 获取单点从预测至提交的位移分解。至少分出惯性、重力、抓取、学习更新、接触截断、缝线和人体校正。只在测试编译或抽样帧读回，避免每帧阻塞 GPU。
3. 对进入贴身状态、离开接触、松手三种事件分别记录阻尼窗口。比较固定预设、接触感知预测、相对运动预算。固定相同物性和迭代预算，再比较等墙钟结果。

## 二　多层碰撞、防穿和摩擦

| 论文或实现 | 关键思路 | 在织岚怎样取舍 |
|---|---|---|
| [Bridson、Fedkiw 与 Anderson，布料碰撞、接触和摩擦](https://www.cs.ubc.ca/~rbridson/docs/cloth2002.pdf) | 近接触排斥与运动路径上的几何防穿配合，同时覆盖点面和边边 | CPU 先给拖拽、冻结袖口和相向布层做扫掠候选。只扩大终点最近点查询半径无法排除边从边间穿过 |
| [Divide and Truncate，包括 Planar-DAT](https://ankachan.github.io/Projects/DAT/) | 通过划分和截断控制安全更新。Planar-DAT 着重限制朝向接触面的运动，保留切向自由度 | 本版分离面会缩放整个位移，提交时还可能追加位移。优先补最后一道接触检查，再用共同平移和多层滑动验证相对运动处理。多接触情况下，放开一条切线前仍须检查其他平面 |
| [Offset Geometric Contact](https://ankachan.github.io/Projects/OGC/) | 沿面法向构造偏移几何，用逐点位移界处理薄结构接触 | 适合对照裙层间距、折边和非物理切向力。普通布片当前走通用 DAT 路径，源码中出现 OGC 开关并不表示此路径已启用完整 OGC |
| [Incremental Potential Contact](https://ipc-sim.github.io/) 与 [Codimensional IPC](https://ipc-sim.github.io/C-IPC/) | 将接触势垒、可行步长、薄结构厚度、应变限制和加性连续碰撞检测结合 | 用小尺寸折叠、三层夹布和窄袖口做离线质量对照。先处理起始交叉，统一中面间隙定义。线搜索和碰撞重查的实时成本需独立测量 |
| [Tight Inclusion 与连续碰撞检测基准](https://continuous-collision-detection.github.io/tight_inclusion/) | 用区间包含判定保守检测顶点–面、边–边的连续碰撞 | 对每个子步已接受的运动段离线核验。保留首次命中区间、面片编号和容差。只验相邻显示帧会漏掉中途穿越再返回的轨迹。容差内命中需进一步判别 |
| [Li 等，An Implicit Frictional Contact Solver for Adaptive Cloth Simulation](https://www-users.cse.umn.edu/~lixx4611/files/clothNodalContactSolver.pdf) | 在隐式求解中耦合接触与库仑摩擦，处理黏着和滑移 | 先做零摩擦斜坡与离体测试，分别统计受压法向冲量和切向阻力。离体速度不应被零压力下的摩擦消耗。袜口额外防滑应作为单独效果标明 |
| [Untangling Cloth](https://graphics.pixar.com/library/UntanglingCloth/paper.pdf) | 借助全局交线信息识别缠绕与错误的相对朝向 | 初始裁片已穿插时先标出交线、错误侧和可能需要移动的片。用户冻结的布片作为边界，不擅自移动 |
| [ContourCraft](https://rtur.io/contourcraft/) | 用交线损失和布片间关系学习多件衣物的交叉恢复 | 可以先借用交线总长、交线连通分量和解穿时间做评估。完整模型依赖训练与输入表示，不宜混入当前检查逻辑 |

**建议比较两种方案。** 第一版把所有缝线及人体校正并入候选位置，在统一提交前验证扫掠位移，超预算就重查或缩步。第二版在此基础上评估 Planar-DAT 风格的法向限制。两版都要验证点面、边边、冻结层、交叉缝线及候选不足。单纯增加阻尼可能掩盖穿插，单纯关闭自碰撞会失去多层约束。

## 三　从纸样到材料、袖山和裙撑

| 论文或数据 | 关键思路 | 在织岚怎样取舍 |
|---|---|---|
| [Kim，Baraff–Witkin 布料的有限元表达](https://graphics.cs.yale.edu/sites/default/files/tkim_sca2020.pdf) | 含纤维方向拉伸与耦合剪切的各向异性能量，分析能量曲率问题 | 把纸样经纬轴随三角形映射到局部切平面。先用有限差分核验梯度，单独旋转布纹 90° 检查纵横响应是否互换 |
| [Wang 等，实测织物弹性与弯曲](https://wanghmin.github.io/publication/wang-2011-dde/)及[测量参数](https://graphics.berkeley.edu/papers/Wang-DDE-2011-08/material_parameters.pdf) | 用样布的方向性与非线性测量标定模型 | 棉布做经向、纬向、45° 斜拉和悬臂弯曲四组。比较单位宽度反力与挠度，先统一单位、厚度及参考面积 |
| [Discrete Shells](https://www.cs.columbia.edu/cg/pdfs/10_ds.pdf) 与 [Simulation of Clothing with Folds and Wrinkles](https://www-graphics.stanford.edu/papers/cloth2003/cloth.pdf) | 铰链弯曲要考虑参考几何。非零静止角可表示设计褶皱 | 先修正编号依赖与网格加密引起的弯曲变化。只在明确的压褶、翻折线设置静止角，保留泡泡袖随重力变化的自由褶量 |
| [Continuum-based Strain Limiting](https://www-labs.iro.umontreal.ca/~bernhard/PDF/Thomaszewski09CSL.pdf) | 使用连续应变描述和限制过度伸长 | 对比沿布纹与沿三角边的最大拉伸。不能仅看最长边就断言经纬方向符合设计。剪切要单独验收 |
| [Modeling and Estimation of Internal Friction in Cloth](https://studios.disneyresearch.com/2013/11/01/modeling-and-estimation-of-internal-friction-in-cloth/) | 内部摩擦产生与加载历史有关的滞回 | 用循环加载卸载的力–形变曲线标定。显式维护材料历史，定义重置和存档行为。不要通过长期抓取或世界空间支撑模拟棉布的折痕记忆 |
| [True Seams](https://gabrielcirio.gitlab.io/projects/trueseams/trueseams.html) | 在二维构造折边、重叠、褶量、不对称缝线和缝制顺序 | 袖山吃势先基于纸样弧长与对位点分配，保留袖片多出的长度。先做映射与余量验证，再评估显式多层缝份的接触成本 |
| [ARCSim 自适应各向异性重网格](https://graphics.berkeley.edu/resources/ARCSim/index.html) | 将网格分辨率和边方向集中到褶皱、屈曲等细节区域 | 先在生成网格时局部加密袖山、窄松紧带和裙摆。动态重网格需同时迁移速度、质量、缝点、冻结索引、材质和印花 UV，放在编号及尺度不变性验证之后 |
| [GarmentCodeData](https://igl.ethz.ch/projects/GarmentCodeData/) | 提供多体型、多服装类别的参数化纸样和三维服装数据 | 作为后续跨体型测试设计参考。先按上衣、连衣裙、裙装、袖型与松量分组。此次未下载数据或导入用户工程 |

## 四　建议保留的评测指标

| 场景 | 必须一起看 | 避免误判 |
|---|---|---|
| 同一块布拆成两片再合并 | 质心误差、最大应变、每次截断比例、接触候选峰值 | 平均高度相同也可能局部起皱，额外记录高度极差 |
| 松开袖口、拖动袖山 | 抓取残余力、固定点数、缝端反力、低速阻尼、局部恢复时间 | 成衣不必回到初始形状。看是否失去自由度，是否与边界条件相符 |
| 三层裙摆 | 新增交线、最小间隙、共同平移误差、接触滑移、冲突缝线数 | 无可见穿模不代表有合理厚度。正常接触不能被当成固定点 |
| 更换纸样或网格 | 总质量、单位宽度反力、弯曲挠度、缝线弧长误差、UV 与材质对应 | 保持摄像机与姿态相同，避免把渲染厚度或法线当成物理改善 |
| 性能 | 冷启动、稳定帧 P50 / P95、接触重查次数、GPU 读回等待、输入到画面延迟 | 同时报告单位模拟时间成本和真实视口帧率，两者分别测量 |

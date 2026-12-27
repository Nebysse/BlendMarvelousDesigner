[返回审查总览](README.md)

# 织岚 GPU 接触算法审查

审查版本为 `cd85587`。源码路径相对 `zhilan/solver/nedo/`。K 表示 `core/native/nedo_ocl_kernels.h`，H 表示 `core/native/nedo_ocl_impl.h`。本附录只讨论源码和独立标量算例。后续独立进程的 GPU 穿层和容量实测见[总览第 3 节](README.md)。

在仓库根目录执行 `python benchmarks/cloth_audit/contact/check.py` 可复算四个局部算例。脚本按公式计算，[参考输出](../../benchmarks/cloth_audit/results/contact.json)保存在基准目录。所有数值都是单个分支或一次截断的结果，后续迭代、面料力与其他接触可能改变整帧结果。

## 按影响排序

### P1　最终缝合和离体位移没有再经过自碰撞检查

**源码与算例。** H 3506–3588 先做自碰撞预测和迭代，随后提交。K 178–217 在提交时又沿缝线推点。H 2312–2327 限定为仍有唯一配对的独立点缝。已合并的点不适用，见 `seams.py` 21、34、59–62。取无人体接触、两个等质量活动缝端，候选位置为 −0.5 mm 与 +14.5 mm，第三片静止布覆盖 x=0 的运动路径。步长 1/120 s，提交时单端前进 1.333 mm，穿过第三片到 +0.833 mm，交点位于路径的 37.5%。K 244–254 的人体离体修正也会改变提交位置。有限制速度和人体保护，但它们没有对第三片布作几何检查。

把所有位置修正放在最后一次接触检查之前，覆盖从已接受位置到最终位置的每段运动。新位移超出宽相余量时重查候选。碰撞时缩步或回退，随后更新速度，并保持离体纠正不额外注入速度。用三层布、缝线两边不同权重、固定邻片和袖窿夹层测提交前后的首次撞击时间。

### P1　部分拖拽模式在候选对溢出后继续接受当前帧

**源码分支已确认，实际发生频率未知。** `engine.py` 185、213、358–362 将非 fixed_query 布片拖拽时的批次值置 0。该值控制额外查询策略，此时 DAT 仍可运行。K 1235–1237、1292–1294 超容量设置标志，K 1629、1889 将接触梯度与截断两处的点面、边边对数分别裁到 max_pairs。H 1138–1140、3629–3639 在批次非零时返回 −2，批次为零且 OpenCL 调用成功时仍返回成功，只在容量低于 4194304 时为后续扩容。普通 fitted 服装拖拽不走该零批次分支。

所有模式都应拦截截断帧，恢复上个有效位置、速度和接触缓存，扩容后重跑同一步，超上限给出明确错误。测试版强制设极小容量，分别验证普通、拖动、松手三种状态均不发布截断结果。记录点面、边边峰值与实际容量。

### P2　分离面截断可能把共同运动变成两层间滑移或停滞

**源码与两个算例。** K 1660–1668、1742–1748、1895–1959 用静止分离面算每点接受比例，并缩放整个三维位移。设两条非相邻平行边在平面上的投影重合且无过滤，间距为当前自碰半径 0.25 mm。两边同时沿同一世界法向、切向各平移 0.5 mm，间距应保持。扫掠包围盒重叠，位移小于最小查询半径 1.9 mm 对应的 0.8075 mm 预算。取 gamma=0.85，平面比例为 0.95，两侧一次截断分别接受 100% 和 40.205%，人为引入约 0.299 mm 切向差。间隙仅 1.9 µm 时，同向法向平移 0.1 µm、切向平移 0.5 mm，因每侧容差至少 1 µm，一侧接受比例直接为零。

先对拖动前后同一顶点记录连续低接受比例次数、支配接触对、切向误差和查询预算。评估随接触共同平移的分离面或相对运动截断。切向滑动和多接触耦合更新必须复查扫掠路径。单次比例为零无法证明永久固定。

### P2　人体附近的低速稳定器额外消耗切向和离体速度

**源码与算例。** `engine.py` 168–179、433–445 及 `core/solver.py` 361–367 中 fitted 使用 adaptive，默认首帧启用稳定器。仅 gravity 预测模式且 free_motion 时会临时关闭，窗口为模拟时间 0.70 秒。K 218–231、244–262、295、344–345 在人体法线有效、非固定、无独立缝端、距离小于 1.5R 时，低速相对速度最多再减少 60%。取静止人体、R=2 mm、间距 2.5 mm、上一速度与候选切向速度同为 10 mm/s。法向压力为零，一般稳定器把本步位置对应的速度降至 9.25 mm/s，近身分支将写入下一步的速度再降至 3.70 mm/s。该分支独立于摩擦系数。

测试同一布片在 0.9R、1.25R、1.6R 三个距离、零摩擦、不同子步数的水平滑动和离体速度。将接触阻尼限制到受压相对法向，并按真实步长定标，切向阻力交给摩擦模型。与前项均属于松手后发黏的可能原因，尚未定位到具体场景的根因。

### P2　已有交叉需要独立的检测和解穿插流程

**源码限制。** K 1687–1740、1903、1930 无严格分离面时跳过该对，K 1586–1587 对分离向量长度不大于 1e-9 m 的接触跳过梯度。其他约束仍可能使布片分开，但局部接触无法判定原来的内外层关系。建议在开始、恢复、缝合失败后检查非邻接三角形交线，优先回退到最近有效状态，已交叉的导入服装单独执行交线分析与解缠。

## 宽相和 OGC 的适用范围

K 1170–1183、1253–1280 的普通布料路径以当前轴向最大跨度选边边对负责人，按自身半跨度加查询半径搜索另一条边的中点。几何上较长边的半跨度覆盖较短边任一接触点到中点的轴向偏移。本次未发现仅因拉长超过静止边长就漏查的证据。

`engine.py` 201 和 `core/geometry.py` 87、279 构建普通布片时未设置 no_self_body。见 `core/solver.py` 376–381、H 3367–3368、3435–3436、K 1971，普通路径使用 gamma × 查询半径 / 2 的预算。不能将多软体分支的 use_ogc 开关等同于完整 OGC 实现。直接给同一裁片所有点设置相同正标签会屏蔽片内自碰，见 K 1271–1273。

## 已核对的一手研究与可借鉴部分

- Anka He Chen、Jerry Hsu、Youssef Ayman、Miles Macklin，[Divide and Truncate](https://ankachan.github.io/Projects/DAT/)，SIGGRAPH 2026。对照各次位置更新的分区与截断覆盖范围，尤其检查求解后追加的位移。
- Anka He Chen、Jerry Hsu、Ziheng Liu、Miles Macklin、Yin Yang、Cem Yuksel，[Offset Geometric Contact](https://ankachan.github.io/Projects/OGC/)，SIGGRAPH 2025。面对法向偏移体和正交接触适合评估多层布间距与假切向力。
- Bolun Wang、Zachary Ferguson、Teseo Schneider、Xin Jiang、Marco Attene、Daniele Panozzo，[A Large Scale Benchmark and an Inclusion-Based Algorithm for Continuous Collision Detection](https://continuous-collision-detection.github.io/tight_inclusion/)，TOG 2021。用保守 CCD 离线复核提交前后点面、边边轨迹，容差边界上的可疑命中需复核。
- Minchen Li 等，[Incremental Potential Contact](https://ipc-sim.github.io/)，SIGGRAPH 2020。用可行步长配合接触势垒审视当前提交顺序。Minchen Li、Danny M. Kaufman、Chenfanfu Jiang 的 [Codimensional Incremental Potential Contact](https://ipc-sim.github.io/C-IPC/)，SIGGRAPH 2021，引入薄结构间距、应变限制和 ACCD。可做小规模离线质量基线，实时成本需另测。
- Robert Bridson、Ronald Fedkiw、John Anderson，[Robust Treatment of Collisions, Contact and Friction for Cloth Animation](https://graphics.stanford.edu/papers/cloth-sig02/)，SIGGRAPH 2002。借鉴日常接触与几何防穿保护分工，以及摩擦和接触的耦合。
- David Baraff、Andrew Witkin、Michael Kass，[Untangling Cloth](https://doi.org/10.1145/882262.882357)，SIGGRAPH 2003。全局交线分析适合准备状态已有穿插的情况。
- Artur Grigorev、Giorgio Becherini、Michael J. Black、Otmar Hilliges、Bernhard Thomaszewski，[ContourCraft](https://dolorousrtur.github.io/contourcraft/)，SIGGRAPH 2024。其交线损失提供多层服装评估思路，训练得到的模型不能直接替换本工程接触核。

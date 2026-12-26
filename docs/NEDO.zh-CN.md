# AC9 Cloth Sim 与 NeDO 实时预览

本机版 0.7.0+perf.2 · Windows x64 · Blender 5.3.0 实测

## 打开小岚工程

1. 用同目录保留有 `AC9_ClothSim_jobs` 的 v003 工程。进入 **AC9 Cloth Sim** 工作区，右侧属性编辑器选 **工具 → AC9 Run**。
2. **NeDO Fast** 预览已经穿好的衣服。点 **Simulate** 或在工作区按 **Alt+空格**。首次启动会初始化 GPU。开启 Gravity 后才会受重力下垂。
3. 在角色上按 **Ctrl 拖动** 布料。再次按 **Alt+空格**、点 **Stop** 或按 **Esc** 停止并保留当前形状。时间轴播放使用已存的帧。需要回放时，在扩展偏好设置开启保留帧，再开始模拟。
4. **Solver → AC9** 使用原来的布料模型。新画的裁片先用 AC9 完成缝制和初次穿衣，再切换到 NeDO。精确模式优先使用 AC9。原有工程默认继续使用 AC9。

## 调袜口

小岚的左右袜口各由两片组成。**开口松紧 / Opening Elastic** 识别启用裁片上标作 `TOP_OPEN` 的边，当前工程共 4 条。想只改一边，可在 2D 视图选对应边，在 **AC9 Edges → 弹性边 / Elastic Edge** 调整。选内部线也能添加松紧带。

| 控件 | v003 设置 | 怎么调 |
|---|---:|---|
| 放松比例 | 82% | 以纸样为基准。数值越小，目标长度越短。100% 移除当前线的松紧。 |
| 带宽 | 36 mm | 沿边向裁片内影响的距离。内部线影响两侧。过窄时，网格可能没有三角形中心落在带内。 |
| 回缩强度 | 0.60 | 调整带内相对刚度。 |
| 静摩擦 / 动摩擦 | 3.5 / 2.5 | 只影响 NeDO 中与碰撞体接触的弹性区域。动摩擦上限为静摩擦。数值为此预览的调校值。 |
| 接触后沿线固定 | 开 | NeDO 在启动后第 12 到 36 步分批检查接触。只固定靠近静态碰撞体的弹性线顶点，余下布面仍可运动。需要拉开袜口时，停下、取消勾选后重启模拟。 |
| 形状支撑 | 0 | 无额外全衣回位力。调高会倾向保持启动时的三维形状。 |

长度还可用单条长度或总长度输入。总长度按原纸样线长比例分配。左右袜口一起选时，总长度含左右两圈。用比例可以避免把一只袜子的目标周长误用到两只上。局部边弹性保存在 AC9 纸样里，修改后重新开始模拟。静摩擦、动摩擦和沿线固定是本场景 NeDO 的共用设置。长时间滑动、材质和接触状态都会影响自然抓附。要求位置稳定时保留沿线固定。

## 短布条做手环

以周长 160 mm 的圆柱为例。画一片 144 × 18 mm 的纸样，把两个短边缝合，先在 AC9 中让布条套在圆柱外，再在 **NeDO Fast → AC9 Run → Settings** 勾选 **闭合布条按纸样长度回缩 / Closed bands use pattern length**。这项识别一片长条自身的两端相缝，按纸样长轴回缩。长宽比需至少 2.5，两端需有跨宽度的缝点。多片缝成一圈时可以分别设置弹性。

另一种做法是使用 160 mm 的长条，在裁片 **Simulation → Elastic** 中将整片的放松长度设为 90%，目标同样是 144 mm。已有显式弹性时，自动识别会让位给显式设置。贴住圆柱时周长还受碰撞间隙影响。想做可拉开的手环，关闭沿线固定。用尺量长度时注意 Blender 的场景单位和纸样毫米的区别。

## 性能与适用范围

- Fast 在 60 Hz 配置使用 1 个子步，每子步 4 次迭代。Balanced 使用 2 个子步，每子步 5 次迭代。60 Hz 是配置的物理时间步长，实际每秒能推进的步数取决于硬件和网格。用同一工程的性能对比表查看实测速度。
- NeDO 从当前 3D 形状建立近似的各向同性材料，沿指定纸样方向调整松紧带。再次启动会重置速度、接触历史和临时固定点。可编辑的原纸样、三维结果及缓存保持 AC9 的顶点顺序。预览中的临时接缝合并不会改 Blender 拓扑。
- 需要支持 OpenCL 的 GPU。实测机为 NVIDIA GeForce RTX 3070 Laptop GPU。AC9 既有的 Newton 和 Warp 仍随包提供。若 NeDO 初始化失败，切换到 AC9。小岚的预览网格使用视口展示，原服装仍负责最终渲染。两者独立。
- 预览按启动时的静态碰撞体计算。动态碰撞体、精确材料、初缝、复杂层级、折叠和可拖动绘制固定点等操作使用 AC9。密集蕾丝、袜尖和多层接缝仍可能交叠，出片前检查。沿线固定只用于静态 NeDO 预览。
- 本版沿用固定拓扑缓存，不提供撕裂。参考 [NeDO 论文](https://arxiv.org/html/2612.31513v1) 和 [作者项目](https://zhoujingyu.com/nedo/)。使用本机 BlenNedo 1.18.2 提供的模型权重 `nedo_2026_12_05.npz`。网络依据物理梯度预测逐点更新，接触、弹性和约束仍由求解器计算。
- 交互设计参考 Marvelous Designer 的 [Elastic](https://support.marvelousdesigner.com/hc/en-us/articles/47358239485593-Elastic)、[Avatar Friction Setting](https://support.marvelousdesigner.com/hc/en-us/articles/47358326952601-Avatar-Friction-Setting) 和 [Line Tack on Avatar](https://support.marvelousdesigner.com/hc/en-us/articles/47358294114969-Line-Tack-on-Avatar)。各参数的数值和求解效果以此插件为准。

## 给开发者

`dress.py` 负责选择 Live 求解器。原生 AC9 继续处理纸样、初次缝合及结果管理。`solver/run_stages.py` 启动独立的 `solver/nedo_live.py` 进程，采用原有的停止、预览和回放文件。几何转换、松紧区和缝点映射见 `solver/nedo/{engine,elastic,seams}.py`。模型权重和版本说明见 `solver/nedo/NOTICE.txt`。接触缓冲溢出时拒绝该步，避免保存不完整的计算。

从扩展的解压副本进入 `solver` 目录。安装 MSVC x64 C++ 工具并使用 Blender 自带 Python，执行以下命令重编译本机库。退出使用该 DLL 的进程后再替换。运行预览只读取现有 DLL。

```powershell
python -c "from nedo.core.native_bridge import compile_native_library; ok, msg = compile_native_library(); print(msg); raise SystemExit(int(not ok))"
```

在解压副本的 `tests/live_preview` 下，用同一 Python 分别运行 `test_elastic.py`、`test_seams.py`、`test_strap.py`、`test_grip.py`、`test_pull.py` 和 `test_dynamic.py`。其中 GPU 测试需使用 OpenCL。视口 DLL 的重编译方式见 `PERFORMANCE.zh-CN.md`。


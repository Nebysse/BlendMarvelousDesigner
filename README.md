# 织岚 · Zhilan

在 Blender 中按毫米绘制裁片，编辑贝塞尔轮廓，分点量角，生成缝份并导出原尺寸 SVG。将净样摆放到三维空间后，可配对缝线并使用 NeDO 进行 GPU 布料模拟。当前面向 Blender 5.3：Windows x64 支持原 NeDO OpenCL GPU，Windows 与 Linux x64 支持独立的 CPU XPBD 预览。CPU 为后备模式，不等同于 NeDO。

[使用指南](zhilan/织岚使用指南.md) · [开发交接与功能路线](docs/功能路线.md) · [半裙工程](examples/弧线半裙.blend) · [半裙纸样 SVG](examples/弧线半裙.svg)

![织岚工作区中的弧线半裙、缝线和缝份](docs/images/精确制版.png)

## 构建与安装

[布料模拟修复与实测](docs/cloth-audit/repairs.md) · [运行基准测试](benchmarks/cloth_audit/README.md)

在仓库根目录打开 PowerShell，替换为本机 Blender 路径。构建脚本使用独立的测试配置。

```powershell
.\scripts\build.ps1 -Blender 'C:\Program Files\Blender Foundation\Blender 5.3\blender.exe' -Test
```

1. 在 Blender 偏好设置的扩展菜单中选择「从磁盘安装」，选取 `dist/zhilan-0.9.1-alpha.11-windows-x64.zip`。GitHub 的 Code 下载包包含整个仓库，不能直接安装。扩展入口和清单位于 [zhilan/](zhilan/)，参见 [Blender 扩展文档](https://docs.blender.org/manual/zh-hans/5.3/advanced/extensions/getting_started.html)。
2. 启用「织岚」，新建工程或打开半裙示例。旧版工程无需迁移到本项目，当前版本不提供旧版兼容入口。
3. 在三维视图按 **N → 织岚 → 精确制版**。点击 **编辑轮廓与曲线**，选中边后按 **C** 转换直线与曲线。拖动方柄或输入控制柄偏移量，按住 Shift 加选第二条边量角。

## 穿着时改版

停止模拟后，在织岚工作区点 **初始摆放** 或 **成衣** 切换三维状态。两种状态共用可编辑的二维纸样。点 **改版** 调整轮廓或曲线，启用 **跟随版型** 可在修改后同步两种形状。重新模拟可查看修改后的垂坠效果。

## 选片装配和衣橱联动

点 **全部模拟** 可同时解算整件衣服。在部件集合或视图选一片或多片，点 **仅模拟选中**，其余裁片保持原位。已装好的裁片提供缝合和碰撞支撑。停止后可另选下一组，或单选袖片点 **手动拖拽选中** 调整褶皱。旧工程的层号不再控制装配顺序。[Agent 选片接口](docs/Agent-API.zh-CN.md#按裁片装配)

关联衣橱的工程默认开启 **自动同步衣橱**。保留结果时只更新本次模拟的裁片，沿用原材质、印花 UV、厚度和相对修形。改版重划网格时按原始纸样坐标转移印花。可关闭自动同步进行试算，再点刷新图标发布最近一次结果。切换初始摆放或修改纸样不会覆盖衣橱。

## 厚度预览与部件集合

在 **N → 织岚** 或织岚工作区的模拟面板中点 **厚度预览**，统一查看衣片边缘，默认 1.2 毫米。下方的 **部件集合** 按父子层级显示整套衣服。点集合选择整个分支，用眼睛切换可见性，用星形独显。点集合旁的 **⋮** 可新建子集合、移入所选裁片、改名或更换父级。[操作说明](zhilan/织岚使用指南.md#厚度预览与部件集合)

## GPU 裁片抗拉与保形

在「弹性与贴合」选中袖口带，调高 **抗拉倍率**。选中泡袖，用 **局部保形** 维持预摆放的蓬量。参数保存在纸样中，可多选并同步镜像配对。详见[使用指南](zhilan/织岚使用指南.md#选片装配)。

## CPU 后备模拟

在 **N → 织岚 → 全部模拟** 上方选择 **CPU / XPBD**，再选择快速或精细。Windows 默认仍是 GPU，Linux 默认 CPU。CPU 不需要 OpenCL、CUDA 或原生 DLL。支持常规制版缝合、重力、硬固定、局部模拟、拖拽、静态碰撞和缓存。详细限制与实测数据见 [CPU 预览说明](docs/CPU-preview.zh-CN.md)。

Linux 云端构建与测试：

```bash
./scripts/build.sh /path/to/blender --test
```

Windows 可用构建脚本的 `-Cpu` 运行同一 CPU 验收测试。

## 分支和许可证

- `main` 为 0.9.1-alpha.11 开发主线（修复松手悬停、缝线穿层及面料参数传递）。历史稳定节点仍可从 v0.9.0 标签取回。
- `experiment/layered-sewing` 为 0.9.1-alpha.1 顺序分层缝合实验，完整服装验收仍待完成。
- 标签 `archive/2026-12-26`、`v0.8.4`、`v0.8.5-dev` 保存原始资料和两个历史版本。八个历史 ZIP 仅在原工作站保留，[校验值](SHA256SUMS.txt)可供核对。历史切换脚本依赖本机文件。
- 项目基于 AC9 Cloth Sim 和 NeDO 开发，采用 [GPL-3.0-or-later](LICENSE)。第三方组件和素材见 [授权说明](zhilan/THIRD_PARTY_NOTICES.txt)。

### 裁片网格与 Agent（0.9.1-alpha.3）

裁片网格工作台提供全局间距、独立裁片的继承 / 毫米间距 / 目标三角面数、搜索分页与真实网格预检。面数为近似预算，缝合和镜像约束优先。Agent 可通过版本化 JSON 接口读取当前服装、原子批量设置网格、添加边界缝线、配置并控制模拟。见 [Agent API v1 使用手册](docs/Agent-API.zh-CN.md)。

### 0.9.1-alpha.4 CPU 实验：抽褶缝
- 显式在缝线属性中标记较长的 A / B 边为抽褶边；CPU + 纸样原长时，仅使用匹配较短缝边的逐段有效长度，保留整个裁片净样和其他边长。此为低分辨率微褶的近似，不等价于真实线迹或完整 GPU NeDO。
- 可选静态人体深穿插恢复半径 0–30 mm，默认 0，不改变此前默认行为。
- JSON Agent：set_seam_gather(revision,seam,side='a'/'b'/'none')；configure_simulation 可传 body_recovery_mm。

### 实测服装基准
- [七类 CPU Benchmark 使用指南](benchmarks/CPU_BENCHMARK_GUIDE.zh-CN.md)：双层裙同时/顺序解算、三层裙、两档上衣密度、连衣裙和内置人体半裙。
- [八层蛋糕裙制版、试衣与三轮比较](benchmarks/八层蛋糕裙_制版与试衣笔记.md)：20 片、9,802 三角面、812 组缝点的 V3。终帧人体穿入超过 0.5 mm 的顶点为 0，仍有层间相交，不能视为完全收敛。
- Linux Blender 5.3 实测 43 项单元测试、扩展安装 smoke 与 CPU worker 验证通过；Windows GPU 和真实 GUI 模拟交互仍待复测。

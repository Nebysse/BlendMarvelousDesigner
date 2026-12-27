# 织岚布料模拟复现实验

[审查结论](../../docs/cloth-audit/README.md) · [相关研究](../../docs/cloth-audit/research.md)

基线 `cd85587`。从仓库根目录执行。测试机使用 Windows x64、Python 3.14.4 和 NumPy 2.4.4。GPU 脚本使用仓库自带的 NeDO 动态库和权重，需要可用的 OpenCL GPU。未启动 Blender。各脚本应分别在单独的 Python 进程中运行，避免不同用例的全局后端配置相互干扰。

## 0.9.1-alpha.11 回归测试

[本次结果与限制](../../docs/cloth-audit/repairs.md) · [原版失败清单](results/verify_before.json) · [修复后检查](results/verified.json)

以下命令各自启动新进程。不要使用 Python 的 `-O`，部分程序通过断言检查数值。运行时间受 GPU 功耗、后台负载和驱动缓存影响。不要并行跑计时任务。

```powershell
$env:PYTHONUTF8 = "1"
$bench = "benchmarks/cloth_audit"
python -B "$bench/verify_gpu.py" --repeats 5 --out build/repair/verified.json
python -B "$bench/release_gpu.py" --repeats 20 --out build/repair/released.json
python -B "$bench/motion_gpu.py"
python -B "$bench/bend_gpu.py"
python -B "$bench/live_seams.py"
python -B "$bench/capacity_gpu.py"
python -B "$bench/fabric/probe.py"
python -B "$bench/cpu/probe_cpu.py"
python -B "$bench/cpu/hinge_cpu.py"
```

- `verify_gpu.py` 检查 38 个条件。自由下落相对带阻尼参考值的偏差小于 5%，触地最小间距在 −0.05 至 3 mm 之间，松手 30 帧后每次下落超过 30 mm。缝线和抓取不能把测试点带到隔层背面，受阻短缝也不能直接焊接。任一失败均以非零状态退出。
- `release_gpu.py` 分别测快速、均衡和整片、拼片。每组最后 5 条为单变量对照，计算松手中位数时剔除。见[逐次测量](results/release_after.csv)。
- `motion_gpu.py` 比较长时间冻结后的释放、零摩擦贴身运动与两层同步平移。`bend_gpu.py` 检查铰链历史、硬固定与弯曲响应。`live_seams.py` 在两种后端反复打开和关闭同一条缝。见[附加检查记录](results/checks_after.txt)。文件末尾的溢出注入记录取自独立的测试构建，普通容量测试不会强制缩小缓冲区。
- 有 MSVC 的 Windows 机器可单独执行 `python -B benchmarks/cloth_audit/rollback_gpu.py`。它复制求解器到临时构建目录，在副本中把接触候选上限降为 1，检查设备真实溢出时的回滚与扩容重试。原始源码、交付版 DLL 和本机安装保持不变。

### 带已生成的织岚任务运行

将 `$job` 设为任务目录，包含 `scene.idx.npz`、`avatar.npz` 和 `s1/config.json`。下列脚本不写入原任务，也不需要打开角色工程。

```powershell
python -B "$bench/verify_gpu.py" --job "$job" --frames 120 --repeats 5
python -B "$bench/cpu/bench_cpu.py" "$job" --frames 15
python -B "$bench/collar_gpu.py" "$job" --frames 240
python -B "$bench/garment_drag_gpu.py" "$job"
```

前两项可换完整服装任务。后两项针对小岚的星汐水手洛丽塔样例。领片摆位需要 `Sea_Collar_L`、`Sea_Collar_R`，在内存里对领片外侧及其锚点做平滑偏移。拖拽回放依赖原来的 16,075 点拓扑和裙片顺序。已归档[摆位对照](results/collar_after.json)与[三次拖拽](results/garment_drag.json)，不含角色资产。

## GPU 原始审查实验

```powershell
$env:PYTHONUTF8 = "1"
python -B benchmarks/cloth_audit/release_gpu.py --repeats 10 --out build/audit_cloth/release-a.json
python -B benchmarks/cloth_audit/release_gpu.py --repeats 10 --out build/audit_cloth/release-b.json
python -B benchmarks/cloth_audit/audit_gpu.py
python -B benchmarks/cloth_audit/contact_gpu.py
python -B benchmarks/cloth_audit/capacity_gpu.py
```

| 脚本 | 输入与检查 | 本版基准 |
|---|---|---|
| [release_gpu.py](release_gpu.py) | 冻结层下拖动 20 帧，释放后检查固定点掩码、目标及外力，测第 1、6、12、30 帧下落量 | [两轮 120 项](results/release_gpu.csv)，含 80 次默认实验与 40 次对照 |
| [audit_gpu.py](audit_gpu.py) | 同一方布的整片与中缝版本，计算阻尼后自由运动参考，切换模拟频率、预测、查询半径与批数，附密网格压力测试 | [50 项配置](results/probes.csv) |
| [contact_gpu.py](contact_gpu.py) | `sew` 让缝线越过冻结层，`control` 保持相同预设但去掉缝线。`grab` 向下拖。`release` 及 `release_fitted` 在平面下方松手后才开启重力 | [20 个场景](results/contact_gpu.csv)，`first_mm_v0` 是第一个上片顶点在第一帧的高度 |
| [capacity_gpu.py](capacity_gpu.py) | 三次新进程分别测试静置、拖动和手动设置批数后的拖动 | [返回与报错记录](results/capacity.txt) |

前三个脚本输出 JSON 到 `build/audit_cloth/` 或 `--out` 指定的路径。容量脚本输出到终端。压力场景会打印已知的接触点过多提示。其他运行时错误仍抛出。关闭自碰撞、覆盖内部预设、手改批数仅用于定位差异，未修改应用设置。

已归档 CSV 是审查快照，长度保留到小数点后六位。CSV 省略设备和单次耗时。`release_gpu.csv` 将两次运行按批次编号拼接，展开 `drop_mm` 四个采样点。`contact_gpu.csv` 逐顶点展开三个高度数组。`probes.csv` 不对可能触地的情形提供自由运动参考。`fps` 为配置的模拟频率，`mean_ms` 仅为独立进程调用 `step()` 的平均时间，未计算视口刷新。

## CPU 与独立算例

```powershell
python -B benchmarks/cloth_audit/cpu/probe_cpu.py
python -B benchmarks/cloth_audit/cpu/hinge_cpu.py
python -B benchmarks/cloth_audit/contact/check.py
python -B benchmarks/cloth_audit/fabric/probe.py
```

- [CPU 记录](results/cpu.txt)含冻结层、拖拽、三角形投影、密度与折片测试，以及下面两项可选的任务测量。
- [接触公式](results/contact.json)为从内核抽出的四个局部算例。只运行标准库算术，不会验证整帧 GPU 行为。
- [面料基线](results/fabric.json)和[修复后结果](results/fabric_after.json)使用原生 DLL 的 CPU 几何函数，在 GPU 初始化前截取预处理结果。当前脚本额外验证混合克重守恒、经纬及剪切增益、铰链权重、松紧带和原生梯度。膜内梯度用三组材料的能量中心差分核对，条带弯曲能由实际铰链系数解析计算。两项均未启动 OpenCL。

可选的小岚任务测量需要将 `$job` 指向已生成的织岚任务文件夹，内含 `scene.idx.npz`、`avatar.npz` 与 `s1/config.json`。可用其他任务检查相同路径。脚本只读文件，不分发角色网格、项目文件或个人绝对路径。

```powershell
python -B benchmarks/cloth_audit/cpu/area.py $job
python -B benchmarks/cloth_audit/cpu/bench_cpu.py $job
```

脚本运行完成只说明取到了测量结果。判断算法是否改善时，要同时对照位移、间隙、守恒性与运行代价。GPU 重跑的结果会有波动，松手数据应看分布和中位数。

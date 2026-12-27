# 织岚布料模拟复现实验

[审查结论](../../docs/cloth-audit/README.md) · [相关研究](../../docs/cloth-audit/research.md)

基线 `cd85587`。从仓库根目录执行。测试机使用 Windows x64、Python 3.14.4 和 NumPy 2.4.4。GPU 脚本使用仓库自带的 NeDO 动态库和权重，需要可用的 OpenCL GPU。未启动 Blender。各脚本应分别在单独的 Python 进程中运行，避免不同用例的全局后端配置相互干扰。

## GPU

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
- [面料记录](results/fabric.json)使用原生 DLL 的 CPU 几何函数，在 GPU 初始化前截取预处理结果。该脚本依赖当前实现的局部变量与函数入口，修改预处理时需同步核对脚本。解析条带能量与真实求解输出分列。

可选的小岚任务测量需要将 `$job` 指向已生成的织岚任务文件夹，内含 `scene.idx.npz`、`avatar.npz` 与 `s1/config.json`。可用其他任务检查相同路径。脚本只读文件，不分发角色网格、项目文件或个人绝对路径。

```powershell
python -B benchmarks/cloth_audit/cpu/area.py $job
python -B benchmarks/cloth_audit/cpu/bench_cpu.py $job
```

脚本运行完成只说明取到了测量结果。判断算法是否改善时，要同时对照位移、间隙、守恒性与运行代价。GPU 重跑的结果会有波动，松手数据应看分布和中位数。

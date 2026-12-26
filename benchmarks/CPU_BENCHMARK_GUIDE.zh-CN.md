# 织岚 CPU 服装回归基准

基于 0.9.1-alpha.3 CPU XPBD 后备求解器，不修改原版 GPU NeDO。版本化可复测基准来自真实 2D 裁片、正式网格生成器与 Blender CDT、实际 worker 输出，并非人工构造的缝合动画。所有网格的初始纸样映射在进入求解器前校验面积比例，避免多圈绕体等错误输入。使用预摆放沿身体包裹的纸样测试实际缝合与重力褶皱；此组不是从完全未摆放的平片自动制衣的评测。

## 如何运行

将本目录的脚本放入 0.9.1-alpha.3 源码仓库 benchmarks/。在 Blender 5.3 的命令行中运行：

~~~bash
blender -b --factory-startup --offline-mode --python-exit-code 1 --python benchmarks/cpu_garments.py
blender -b --factory-startup --offline-mode --python-exit-code 1 --python benchmarks/layer_radial_check.py
blender -b --factory-startup --offline-mode --python-exit-code 1 --python benchmarks/export_cpu_bench_blends.py
python benchmarks/cpu_bench_report.py
~~~

也可在 -- 后列出指定案例：skirt_layered_seq、skirt_layered_all、top、dress、skirt_avatar、top_fine、skirt_three。设置环境变量 ZHILAN_BENCH_OUT 可写入另一个输出文件夹，建议每次测试使用独立目录。报告图需要 NumPy 与 Matplotlib（Blender 自带 Python 可用于求解，不要求 Matplotlib）。

每个案例保留：
- pattern.json（可读的纸样和缝线）
- scene.idx.npz（正式索引、2D 纸样坐标、3D 初始摆放、三角面、缝点）
- avatar.npz（碰撞体）
- s1/config.json（CPU 参数）
- s1/frames.npy（完整逐帧实际结果，包含初始帧）
- s1/run_log.json 与 worker.log（实际耗时和运行日志）
- result.json（可机器读取的缝点、碰撞、形变指标及时间序列）

blender/ 内的 .blend 为独立播放检查工程，在 60 FPS 时间轴显示实际求解快照，切换 02 Flat pattern 集合查看原始三角网格；这是检查文件，不是具备实时模拟设置的工作台。如需重新运行，使用上述源码和脚本。

统一比较：CPU QUICK，120 Hz 子步，输出 60 FPS，纸样原长，重力，2mm 静态人体间距，硬固定点。顺序组固定前一层，每 25 步激活下一层（不声称已经收敛）。双层比较采用完全相同的初始裁片、摆放、时间步和碰撞体。上衣密度比较只改变粒子间距。三层案例各半片额外分离 8mm 以增大缝合初始距离。真实人体使用插件 CC0 Avatar 的静态简化网格，其他案例采用统一解析躯干。所有测试在无独显云环境串行执行。

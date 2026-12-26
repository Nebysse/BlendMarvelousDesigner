# 织岚 · Zhilan

在 Blender 中按毫米绘制裁片，编辑贝塞尔轮廓，分点量角，生成缝份并导出原尺寸 SVG。将净样摆放到三维空间后，可配对缝线并使用 NeDO 进行 GPU 布料模拟。当前面向 Blender 5.3、Windows x64 和 OpenCL GPU。

[使用指南](zhilan/织岚使用指南.md) · [开发交接与功能路线](docs/功能路线.md) · [半裙工程](examples/弧线半裙.blend) · [半裙纸样 SVG](examples/弧线半裙.svg)

![织岚工作区中的弧线半裙、缝线和缝份](docs/images/精确制版.png)

## 构建与安装

在仓库根目录打开 PowerShell，替换为本机 Blender 路径。构建脚本使用独立的测试配置。

```powershell
.\scripts\build.ps1 -Blender 'C:\Program Files\Blender Foundation\Blender 5.3\blender.exe' -Test
```

1. 在 Blender 偏好设置的扩展菜单中选择「从磁盘安装」，选取 `dist/zhilan-0.9.0-windows-x64.zip`。GitHub 的 Code 下载包包含整个仓库，不能直接安装。扩展入口和清单位于 [zhilan/](zhilan/)，参见 [Blender 扩展文档](https://docs.blender.org/manual/zh-hans/5.3/advanced/extensions/getting_started.html)。
2. 启用「织岚」，新建工程或打开半裙示例。旧版工程无需迁移到本项目，当前版本不提供旧版兼容入口。
3. 在三维视图按 **N → 织岚 → 精确制版**。点击 **编辑轮廓与曲线**，选中边后按 **C** 转换直线与曲线。拖动方柄或输入控制柄偏移量，按住 Shift 加选第二条边量角。

## 分支和许可证

- `main` 为 0.9.0 主线。后续制版和模拟开发从这里开始。
- `experiment/layered-sewing` 为 0.9.1-alpha.1 顺序分层缝合实验，完整服装验收仍待完成。
- 标签 `archive/2026-12-26`、`v0.8.4`、`v0.8.5-dev` 保存原始资料和两个历史版本。八个历史 ZIP 仅在原工作站保留，[校验值](SHA256SUMS.txt)可供核对。历史切换脚本依赖本机文件。
- 项目基于 AC9 Cloth Sim 和 NeDO 开发，采用 [GPL-3.0-or-later](LICENSE)。第三方组件和素材见 [授权说明](zhilan/THIRD_PARTY_NOTICES.txt)。

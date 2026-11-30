# Photogrammetry Studio

一个桌面端的多视图三维重建工具：选一个图片文件夹，出**彩色点云 / 贴图网格 / 3DGS 场景**。
Flutter 写界面，底层串 COLMAP + OpenMVS + MVS-Texturing + graphdeco 3DGS 的命令行。

> 上游是 [edin45/simple_photogrammetry_gui](https://github.com/edin45/simple_photogrammetry_gui)（MIT）。
> 本仓库在它的基础上做了两件事：**Gaussian Splatting 从 brush 换成官方 CUDA 3DGS**，
> 并把重建链路参数化，方便无 GUI 的服务器批跑。

## 两条路线

| 路线 | 产物 | 用到的工具 |
| --- | --- | --- |
| 网格（Photogrammetry） | `textured.obj` + 贴图、稠密彩色点云 `model_dense.ply` | COLMAP（SfM）→ OpenMVS DensifyPointCloud（MVS）→ PoissonRecon + SurfaceTrimmer（网格）→ texrecon（贴图）→ decimateMesh（抽稀） |
| 3DGS（Gaussian Splatting） | `splat.ply`（高斯）、`splat_cloud.ply`（点云） | COLMAP（SfM）→ image_undistorter → 官方 3DGS `train.py` |

两条路线共用前半段 SfM。3DGS 只接受去畸变的 PINHOLE 数据集，所以比原来多一步 undistort；
相机模型规约、显存自动定档、OOM 降档都在 `3dgs/spg_train.py` 里。

## 和上游的差别（`3dgs` 分支）

1. **Gaussian Splatting 不再用 brush**。`scanningScreenModel.dart` 里 brush 的调用、下载、依赖检查
   全部换成官方 3DGS：`global_mapper → image_undistorter → spg_train.py → splat_to_cloud.py`。
   GNU/Linux 上 brush 依赖 Vulkan，纯 CUDA 服务器跑不动；官方实现和 COLMAP 共用同一套 CUDA 环境。
2. **自动化优先级**：上游 `runCommand` 忽略退出码（任一步失败也继续往下跑，最后拿到一堆垃圾）；
   这里保留 GUI 行为但每一步都写日志，批跑脚本见下。
3. 参数化输出目录，便于批量处理多组数据。

## 构建

Windows / Linux 都用 Flutter 编译（Flutter ≥ 3.12）：

```bash
flutter pub get
flutter build windows --release   # 或 flutter build linux --release
```

> 路径里**不要有中文**：MSBuild 会把中文目录读成乱码，报 `Unable to read file: ...app.dill`。

首次启动时如果缺依赖，程序会提示下载 COLMAP/OpenMVS/texrecon 等工具包；
3DGS 的 Python 环境需要手工准备（见 [3dgs/README.md](3dgs/README.md)）。

## 服务器批跑（无 GUI）

服务器上不需要 Flutter：解包 AppImage 后用 `squashfs-root/usr/bin` 里的二进制直接串流程。
再用 `spg_headless.sh`（网格）/ `spg_train.py`（3DGS）按样本目录批量跑
按样本目录批量跑两条路线，输出规范化为：

```
<OUT>/<sample>/{cloud,mesh,splat,logs}/  +  <OUT>/summary.tsv
```

## 许可

- 本项目代码：MIT（沿用上游）。
- 上游 3DGS（graphdeco-inria/gaussian-splatting）：INRIA/MPII 自定义许可，**仅限非商业研究用途**。
- brush（已不再使用）：Apache-2.0。

## 致谢

edin45/simple_photogrammetry_gui、COLMAP、OpenMVS、MVS-Texturing、graphdeco-inria/gaussian-splatting。

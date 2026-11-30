# 3dgs/ — 官方 3DGS 训练入口

这个目录把 **graphdeco-inria/gaussian-splatting**（官方 3DGS，CUDA 实现）接进本项目的
Gaussian Splatting 流程，替换掉原来的 brush。

## 为什么换

- brush 走 wgpu（Vulkan/Metal/DX12），在只有 CUDA 的服务器上跑不起来；
- 官方 3DGS 走 CUDA，和 COLMAP/OpenMVS 用的是同一套 GPU 环境；
- 官方实现有 SIBR 查看器、社区生态和大量可调项（SH 阶数、densify 策略等）。

## 文件

| 文件 | 作用 |
| --- | --- |
| `spg_train.py` | 训练入口：校验数据集/环境 → 规约相机模型 → 调上游 `train.py` → 收 `splat.ply`/`meta.json` |
| `splat_to_cloud.py` | 把 `splat.ply`（高斯属性表）转成普通 xyz+rgb 点云，任何查看器能开 |
| `setup_env.sh` | 在 Linux 上装 torch + 编译三个 CUDA 扩展（`--no-build-isolation` 那套坑都处理了） |

## 上游源码怎么来

本目录**不含**上游代码（体积大且有自己的许可），需要自己放一份：

```bash
git clone --recursive https://github.com/graphdeco-inria/gaussian-splatting.git
# 注意 diff-gaussian-rasterization 要用 dr_aa 分支，simple-knn 用 GitLab 版本
```

然后把本目录的 `spg_train.py`/`splat_to_cloud.py` 拷进该仓库根目录（或反过来把上游仓库
指到 `3dgs/`），`spg_train.py` 会用同目录的 `train.py`。

## GUI 怎么找到它

| 环境变量 | 默认 | 说明 |
| --- | --- | --- |
| `SPG_3DGS` | Windows: `%APPDATA%\com.example\simple_photogrammetry_gui\3dgs`；Linux: `$APPDIR/usr/bin/3dgs` | 3DGS 仓库目录（含 `spg_train.py` + `train.py`） |
| `SPG_PYTHON` | Windows: `<同上>/python/python.exe` 或 PATH 里的 `python`；Linux: `python3` | 装了 torch 的解释器 |

## 流程

```
fast_downscaler → colmap feature_extractor → matcher → view_graph_calibrator
→ global_mapper → image_undistorter（必须，3DGS 只吃 PINHOLE）
→ spg_train.py --from-dense <output>/temp/dense_splat -o <output>/splat
→ splat_to_cloud.py splat.ply splat_cloud.ply
```

产物：`<output>/splat/splat.ply`（高斯）、`splat_cloud.ply`（点云）、`train.log`、`meta.json`。

## 许可

上游是 INRIA/MPII 的自定义许可（**仅限非商业研究用途**），见上游仓库 LICENSE.md。
本目录脚本为 MIT，可自由改。

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""spg_train.py —— 我们的 3DGS 训练入口（fork 自 graphdeco-inria/gaussian-splatting）。

相对上游的差异（详见 OURS.md）：
  1. 直接吃 image_undistorter 产出的 PINHOLE 数据集，不需要 convert.py、不重跑 COLMAP；
     --from-dense 还能直接把网格路线的 <sample>/mesh/temp/dense 建成软链数据集。
  2. 开训前做硬校验（torch/CUDA/两个 CUDA 子模块/sparse-0 三件套），失败立刻退出，
     不会像 GUI 链路那样吞掉错误继续往下跑。
  3. --resolution auto：按首图长边 + 显存自动定档，避免 4K 图直接 OOM。
  4. OOM 自动降分辨率重试一次。
  5. 输出规范化：<out>/splat.ply + <out>/train.log + <out>/meta.json（供 run_all.sh 汇总）。
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

REPO = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(REPO, "train.py")


def die(msg, code=2):
    print("[spg_train] ERROR: " + msg, file=sys.stderr)
    sys.exit(code)


def log(msg):
    print("[spg_train] " + msg, flush=True)


def check_env():
    try:
        import torch
    except Exception as e:
        die("torch 不可用（%s）；先跑 ./setup_env.sh" % e)
    if not torch.cuda.is_available():
        die("torch 看不到 CUDA（torch=%s，cuda=%s）" % (torch.__version__, torch.version.cuda))
    for mod in ("diff_gaussian_rasterization", "simple_knn"):
        try:
            __import__(mod)
        except Exception as e:
            die("CUDA 子模块 %s 不可用（%s）；pip install -e ./submodules/%s"
                % (mod, e, mod.replace("_", "-")))
    return torch


def link_or_copy(src, dst):
    if os.path.lexists(dst):
        return
    try:
        os.symlink(src, dst, target_is_directory=os.path.isdir(src))
    except OSError:
        if os.path.isdir(src):
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)


def make_view(dense_dir, out_dir):
    """把 image_undistorter 的输出建成 3DGS 要的 <dataset>/{images,sparse/0} 视图。"""
    dense_dir = os.path.abspath(dense_dir)
    if not os.path.isdir(os.path.join(dense_dir, "images")):
        die("--from-dense 目录里没有 images/: %s" % dense_dir)
    if not os.path.isdir(os.path.join(dense_dir, "sparse")):
        die("--from-dense 目录里没有 sparse/: %s" % dense_dir)
    view = os.path.join(os.path.abspath(out_dir), "dataset")
    os.makedirs(os.path.join(view, "sparse"), exist_ok=True)
    link_or_copy(os.path.join(dense_dir, "images"), os.path.join(view, "images"))
    link_or_copy(os.path.join(dense_dir, "sparse"), os.path.join(view, "sparse", "0"))
    log("数据集视图: %s -> %s" % (view, dense_dir))
    return view


def check_dataset(src):
    if not os.path.isdir(src):
        die("数据集不存在: %s" % src)
    sp = os.path.join(src, "sparse", "0")
    for f in ("cameras.bin", "images.bin", "points3D.bin"):
        if not os.path.isfile(os.path.join(sp, f)):
            die("缺 %s —— 3DGS 只认 undistorted PINHOLE，用 colmap image_undistorter 的产物"
                "（或 --from-dense <sample>/mesh/temp/dense）" % os.path.join(sp, f))
    imgdir = os.path.join(src, "images")
    exts = (".jpg", ".jpeg", ".png", ".tif", ".tiff")
    names = sorted(x for x in os.listdir(imgdir) if x.lower().endswith(exts)) if os.path.isdir(imgdir) else []
    if not names:
        die("images/ 里没有图片: %s" % imgdir)
    return imgdir, names


# COLMAP 相机模型 → 参数个数（顺序见 colmap/src/colmap/sensor/models.h）
CAM_PARAMS = {
    "SIMPLE_PINHOLE": 3, "PINHOLE": 4, "SIMPLE_RADIAL": 4, "RADIAL": 5,
    "OPENCV": 8, "OPENCV_FISHEYE": 8, "FULL_OPENCV": 12, "FOV": 5,
    "SIMPLE_RADIAL_FISHEYE": 4, "RADIAL_FISHEYE": 5, "THIN_PRISM_FISHEYE": 12,
}


def pinhole_from(model, p):
    """把任意 COLMAP 相机模型折成 PINHOLE 的 (fx, fy, cx, cy)；不认识返回 None。

    喂进来的图像已被 colmap image_undistorter 去畸变，k/p 系数本应≈0，
    丢它们对几何是恒等变换。"""
    if model == "PINHOLE" and len(p) >= 4:
        return p[0], p[1], p[2], p[3]
    if model == "SIMPLE_PINHOLE" and len(p) >= 3:
        return p[0], p[0], p[1], p[2]
    if model in ("SIMPLE_RADIAL", "SIMPLE_RADIAL_FISHEYE",
                 "RADIAL", "RADIAL_FISHEYE") and len(p) >= 3:
        return p[0], p[0], p[1], p[2]
    if model in ("OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV",
                 "THIN_PRISM_FISHEYE", "FOV") and len(p) >= 4:
        return p[0], p[1], p[2], p[3]
    return None


def rewrite_cameras_txt(path):
    """就地重写 cameras.txt 成 PINHOLE；返回 (改动条数, [(原模型, 最大畸变系数)])。"""
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.read().splitlines()
    out, changed = [], []
    for line in lines:
        if line.lstrip().startswith("#"):
            out.append(line)
            continue
        f = line.split()
        if len(f) < 5:
            out.append(line)
            continue
        model = f[1]
        try:
            params = [float(x) for x in f[4:]]
        except ValueError:
            out.append(line)
            continue
        pin = pinhole_from(model, params)
        if pin is None:
            die("不认识的 COLMAP 相机模型 %r（%s）" % (model, path))
        if model == "PINHOLE":
            out.append(line)
            continue
        dist = max([abs(x) for x in params[4:]] or [0.0])
        changed.append((model, dist))
        out.append(" ".join([f[0], "PINHOLE", f[2], f[3]]
                            + ["%.10g" % v for v in pin]))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out) + "\n")
    return len(changed), changed


def find_colmap(explicit=None):
    for c in (explicit, os.environ.get("COLMAP"), "colmap",
              "/w/squashfs-root/usr/bin/colmap"):
        if not c:
            continue
        p = shutil.which(c)
        if not p and os.path.isfile(c) and os.access(c, os.X_OK):
            p = c
        if p:
            return p
    return None


def normalize_cameras(src, colmap_opt=None):
    """把 <src>/sparse/0 的相机模型规约成 PINHOLE（3DGS 只认 PINHOLE/SIMPLE_PINHOLE）。"""
    sp = os.path.join(src, "sparse", "0")
    cam = os.path.join(sp, "cameras.bin")
    if os.path.lexists(sp) and os.path.islink(sp):
        tgt = os.path.realpath(sp)
        os.unlink(sp)
        shutil.copytree(tgt, sp)
        log("sparse/0 原为软链 → 复制成独立副本（不动原始数据集）")

    tmp = tempfile.mkdtemp(prefix="spgcam_")
    txt = os.path.join(sp, "cameras.txt")
    colmap = None
    if os.path.isfile(txt):
        work = sp                      # 数据集自带 TXT，直接改
    else:
        colmap = find_colmap(colmap_opt)
        if not colmap:
            die("需要 colmap 才能把 %s 读成 TXT；用 --colmap <路径> 指定" % cam)
        r = subprocess.run([colmap, "model_converter", "--input_path", sp,
                            "--output_path", tmp, "--output_type", "TXT"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            die("model_converter 读 TXT 失败: " + (r.stderr or r.stdout).strip()[-300:])
        work = tmp

    n, changed = rewrite_cameras_txt(os.path.join(work, "cameras.txt"))
    if not n:
        log("相机模型已是 PINHOLE")
        return
    for model, dist in changed:
        log("相机模型 %s → PINHOLE（丢掉的畸变系数最大 %.3g）" % (model, dist))
        if dist > 1e-3:
            log("警告: 畸变系数不为 0，说明图像可能没真去畸变，几何会偏")
    if work is sp:
        return
    out = tempfile.mkdtemp(prefix="spgcam_bin_")
    r = subprocess.run([colmap, "model_converter", "--input_path", work,
                        "--output_path", out, "--output_type", "BIN"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        die("写回 BIN 失败: " + (r.stderr or r.stdout).strip()[-300:])
    shutil.copyfile(os.path.join(out, "cameras.bin"), cam)
    log("cameras.bin 已规约成 PINHOLE: " + cam)


def auto_resolution(imgdir, names, torch):
    from PIL import Image
    w, h = Image.open(os.path.join(imgdir, names[0])).size
    long_side = max(w, h)
    vram = torch.cuda.get_device_properties(0).total_memory / float(2 ** 30)
    if long_side <= 1600:
        res = -1
    elif long_side <= 3200:
        res = 2 if vram >= 16 else -1
    else:
        res = 2 if vram >= 20 else 4
    log("首图 %dx%d，显存 %.1f GB → --resolution %d" % (w, h, vram, res))
    return res


def run_train(src, model_dir, steps, res, extra, log_path):
    cmd = [sys.executable, TRAIN, "-s", src, "-m", model_dir,
           "--iterations", str(steps), "-r", str(res),
           "--save_iterations", str(steps), "--test_iterations", str(steps),
           "--disable_viewer", "--quiet"] + extra
    log("训练: " + " ".join(cmd))
    t0 = time.time()
    keep = ("Optimizing", "Training complete", "PSNR", "Training progress", "out of memory")
    with open(log_path, "w", encoding="utf-8", errors="replace") as lf:
        p = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            lf.write(line)
            if any(k in line for k in keep):
                sys.stdout.write(line)
                sys.stdout.flush()
        rc = p.wait()
    return rc, time.time() - t0, log_path


def ply_count(path):
    try:
        with open(path, "rb") as f:
            for _ in range(64):
                line = f.readline()
                if line.startswith(b"element vertex"):
                    return int(line.split()[-1])
                if line.strip() == b"end_header":
                    break
    except Exception:
        pass
    return None


def collect(model_dir, out_dir, meta):
    plys = glob.glob(os.path.join(model_dir, "point_cloud", "iteration_*", "point_cloud.ply"))
    if not plys:
        die("训练结束但没有 point_cloud.ply（看 %s）" % os.path.join(out_dir, "train.log"))
    def _it(p):
        m = re.search(r"iteration_(\d+)", p)
        return int(m.group(1)) if m else -1
    src = max(plys, key=_it)
    dst = os.path.join(out_dir, "splat.ply")
    shutil.copyfile(src, dst)
    meta["ply"] = "splat.ply"
    meta["ply_bytes"] = os.path.getsize(dst)
    meta["gaussians"] = ply_count(dst)
    meta["ply_source"] = os.path.relpath(src, model_dir)
    return dst


def main():
    ap = argparse.ArgumentParser(description="我们的 3DGS 训练入口")
    ap.add_argument("-s", "--source", default=None, help="含 images/ 与 sparse/0/ 的数据集目录")
    ap.add_argument("--from-dense", default=None, help="image_undistorter 输出目录（含 images/ 与 sparse/），自动建视图")
    ap.add_argument("-o", "--out", required=True, help="输出目录：splat.ply / train.log / meta.json")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--resolution", default="auto", help="auto | -1 | 1 | 2 | 4 | 8 | 具体宽度")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--colmap", default=None, help="colmap 可执行文件路径（改写相机模型时用）")
    ap.add_argument("--no-fix-cameras", dest="fix_cameras", action="store_false",
                    help="不把相机模型规约成 PINHOLE")
    ap.add_argument("--white-background", action="store_true")
    ap.add_argument("--no-retry-on-oom", dest="retry_on_oom", action="store_false")
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="原样透传给 train.py 的参数")
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    t_start = time.time()

    if args.from_dense:
        src = make_view(args.from_dense, out_dir)
    elif args.source:
        src = os.path.abspath(args.source)
    else:
        die("必须给 -s/--source 或 --from-dense")
    if args.white_background:
        args.extra = ["--white_background"] + args.extra

    imgdir, names = check_dataset(src)
    if args.fix_cameras:
        normalize_cameras(src, args.colmap)
    torch = check_env()
    res = auto_resolution(imgdir, names, torch) if args.resolution == "auto" else args.resolution
    res = int(res) if str(res).lstrip("-").isdigit() else res

    model_dir = os.path.join(out_dir, "model")
    log_path = os.path.join(out_dir, "train.log")
    rc, secs, _ = run_train(src, model_dir, args.steps, res, args.extra, log_path)

    if rc != 0 and args.retry_on_oom:
        try:
            tail = open(log_path, encoding="utf-8", errors="replace").read()[-4000:]
        except OSError:
            tail = ""
        if "out of memory" in tail.lower():
            new_res = 4 if res in (-1, 1, 2) else (int(res) * 2 if str(res).isdigit() else 4)
            log("检测到 OOM → 降分辨率重试: %s -> %s" % (res, new_res))
            shutil.rmtree(model_dir, ignore_errors=True)
            rc, secs2, _ = run_train(src, model_dir, args.steps, new_res, args.extra,
                                     log_path.replace(".log", "_retry.log"))
            secs += secs2
            res = new_res
            shutil.copyfile(log_path.replace(".log", "_retry.log"), log_path)

    meta = {
        "source": src,
        "steps": args.steps,
        "resolution": res,
        "images": len(names),
        "seconds": round(secs, 1),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "rc": rc,
        "upstream": "graphdeco-inria/gaussian-splatting@54c035f",
    }
    if rc != 0:
        meta["status"] = "failed"
        json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=2, ensure_ascii=False)
        die("train.py 退出码 %d，日志 %s" % (rc, log_path), rc)

    collect(model_dir, out_dir, meta)
    meta["status"] = "ok"
    meta["wall_seconds"] = round(time.time() - t_start, 1)
    json.dump(meta, open(os.path.join(out_dir, "meta.json"), "w"), indent=2, ensure_ascii=False)
    log("完成: %s（%s 个高斯，%d 步，%.0fs）"
        % (os.path.join(out_dir, "splat.ply"), meta["gaussians"], args.steps, secs))


if __name__ == "__main__":
    main()

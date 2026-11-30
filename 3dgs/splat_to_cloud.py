#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""splat_to_cloud.py —— 把 3DGS 的 splat.ply 转成普通彩色点云。

3DGS 每"点"是一个高斯：x y z nx ny nz + f_dc_0..2(SH 直流) + f_rest_45 + opacity + scale_0..2 + rot_0..3。
普通查看器（CloudCompare / MeshLab / 任何 ply 工具）只认 x y z + 颜色，这里把 SH 直流项
按 rgb = 0.5 + 0.28209479177387814 * f_dc 还原（0.282... 是 SH 的 C0），其余属性丢掉。

用法:
  python3 splat_to_cloud.py splat.ply [out.ply] [--alpha 0.05]
  --alpha 只保留 sigmoid(opacity) >= 该值的高斯（默认 0.05，滤掉近透明的浮点）
纯标准库，无需 numpy。
"""
import math
import struct
import sys

C0 = 0.28209479177387814
TYPES = {"char": "b", "uchar": "B", "int8": "b", "uint8": "B",
         "short": "h", "ushort": "H", "int16": "h", "uint16": "H",
         "int": "i", "uint": "I", "int32": "i", "uint32": "I",
         "float": "f", "float32": "f", "double": "d", "float64": "d"}


def die(msg):
    print("[splat2cloud] ERROR: " + msg, file=sys.stderr)
    sys.exit(2)


def read_header(f):
    if f.readline().strip() != b"ply":
        die("不是 ply 文件")
    fmt, elems = "ascii", []
    while True:
        line = f.readline()
        if not line:
            die("ply 头没有 end_header")
        s = line.decode("ascii", "replace").strip()
        if s == "end_header":
            break
        p = s.split()
        if not p:
            continue
        if p[0] == "format":
            fmt = p[1]
        elif p[0] == "element":
            elems.append([p[1], int(p[2]), []])
        elif p[0] == "property":
            if p[1] == "list":
                die("不支持 list 属性（这不是 splat.ply？）")
            elems[-1][2].append((p[2], p[1]))
    return fmt, elems


def load(path):
    with open(path, "rb") as f:
        fmt, elems = read_header(f)
        vert = next((e for e in elems if e[0] == "vertex"), None)
        if vert is None:
            die("没有 vertex 元素")
        n, props = vert[1], vert[2]
        names = [p[0] for p in props]
        for need in ("x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity"):
            if need not in names:
                die("缺属性 %s —— 这不像 3DGS 的 splat.ply（属性: %s）"
                    % (need, ",".join(names[:8]) + "..."))
        ix = [names.index(k) for k in ("x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity")]
        if fmt == "ascii":
            rows = []
            for line in f:
                p = line.split()
                if len(p) < len(props):
                    continue
                rows.append([float(p[i]) for i in ix])
                if len(rows) >= n:
                    break
            return rows
        if fmt != "binary_little_endian":
            die("只支持 ascii / binary_little_endian，收到 %s" % fmt)
        st = struct.Struct("<" + "".join(TYPES[p[1]] for p in props))
        rows = []
        for _ in range(n):
            buf = f.read(st.size)
            if len(buf) < st.size:
                break
            v = st.unpack(buf)
            rows.append([float(v[i]) for i in ix])
        return rows


def main():
    argv = [a for a in sys.argv[1:]]
    alpha = 0.05
    if "--alpha" in argv:
        i = argv.index("--alpha")
        alpha = float(argv[i + 1])
        del argv[i:i + 2]
    if not argv:
        die("用法: splat_to_cloud.py splat.ply [out.ply] [--alpha 0.05]")
    src = argv[0]
    dst = argv[1] if len(argv) > 1 else src[:-4] + "_cloud.ply"
    rows = load(src)
    keep = []
    for x, y, z, r, g, b, op in rows:
        a = 1.0 / (1.0 + math.exp(-op))
        if a < alpha:
            continue
        rgb = [int(max(0.0, min(1.0, 0.5 + C0 * v)) * 255 + 0.5) for v in (r, g, b)]
        keep.append((x, y, z, rgb))
    if not keep:
        die("一个点都没留下（--alpha 太高？原文件 %d 个高斯）" % len(rows))
    with open(dst, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\nelement vertex %d\n"
                 "property float x\nproperty float y\nproperty float z\n"
                 "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                 "end_header\n" % len(keep)).encode("ascii"))
        st = struct.Struct("<fffBBB")
        for x, y, z, rgb in keep:
            f.write(st.pack(x, y, z, rgb[0], rgb[1], rgb[2]))
    print("[splat2cloud] %d/%d 个高斯 → %s" % (len(keep), len(rows), dst))


if __name__ == "__main__":
    main()

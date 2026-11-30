#!/usr/bin/env bash
# 装 3DGS 训练环境（Linux/CUDA）。用法：bash setup_env.sh [上游仓库目录]
set -euo pipefail
REPO="${1:-$(cd "$(dirname "$0")" && pwd)}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6}"
PIP_INDEX="${PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"

echo "== 依赖"
apt-get update -qq
apt-get install -y -qq build-essential cmake git libglm-dev

echo "== torch (cu121)"
pip3 install -q --index-url "$PIP_INDEX" torch==2.4.1 torchvision==0.19.1
pip3 install -q --index-url "$PIP_INDEX" plyfile tqdm opencv-python-headless joblib

echo "== CUDA 扩展（必须 --no-build-isolation，否则会拉到不匹配的 torch）"
for m in submodules/diff-gaussian-rasterization submodules/simple-knn submodules/fused-ssim; do
  [ -d "$REPO/$m" ] || { echo "缺 $REPO/$m（git submodule update --init --recursive）"; exit 1; }
  pip3 install -q --no-build-isolation "$REPO/$m"
done

python3 -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.is_available())"
echo "== 完成"

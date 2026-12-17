#!/usr/bin/env bash
# Build the Praxis-1 policy server environment and the merged ViFailback checkpoint.
# Idempotent: each step is skipped when its result exists.
#
#   bash scripts/setup_praxis_piper.sh
#
# Result:
#   /workspace/project/praxis-1-oss         runwayml/praxis-1-oss at PRAXIS_COMMIT
#   /workspace/project/praxis-1-oss/.venv   Python 3.12, torch 2.13 cu130, praxis[kernels]
#   /workspace/dataset/checkpoints/praxis-1-yam_vifailback_step001280_merged
#
# The container has gcc 9 and CUDA 12.1 only, which cannot build causal-conv1d
# for torch cu130. The script puts nvcc 13.0 (pip) into the venv's nvidia/cu13
# (next to the CUDA headers and libraries that torch already brings) and uses
# gcc 13 from conda-forge in /workspace/.toolchains/gcc13 for that one build.
set -euo pipefail
DEPLOY_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PRAXIS_REPO="${PRAXIS_REPO:-/workspace/project/praxis-1-oss}"
PRAXIS_COMMIT="${PRAXIS_COMMIT:-2042edf}"
CKPT_ROOT="${CKPT_ROOT:-/workspace/dataset/checkpoints}"
BASE="$CKPT_ROOT/praxis-1-yam"
ADAPTER="$CKPT_ROOT/praxis-1-yam_lora_vifailback_step001280"
MERGED="$CKPT_ROOT/praxis-1-yam_vifailback_step001280_merged"
TOOLCHAIN="${TOOLCHAIN:-/workspace/.toolchains/gcc13}"
export UV_PYTHON_INSTALL_DIR=/workspace/.python
export UV_CACHE_DIR=/workspace/.uv-cache
export UV_LINK_MODE=copy

if [[ ! -d "$PRAXIS_REPO/.git" ]]; then
  git clone https://github.com/runwayml/praxis-1-oss.git "$PRAXIS_REPO"
fi
git -C "$PRAXIS_REPO" checkout --quiet "$PRAXIS_COMMIT"
cd "$PRAXIS_REPO"
PY="$PRAXIS_REPO/.venv/bin/python"
if [[ ! -x "$PY" ]]; then
  uv venv --python 3.12 .venv
fi

# 1) torch and praxis (README "Install"), plus the bridge protocol packages.
uv pip install --python "$PY" torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu130
uv pip install --python "$PY" -e . packaging ninja wheel setuptools "flash-linear-attention==0.5.0" \
  "pyzmq>=25" opencv-python-headless scipy pyyaml pytest pyarrow imageio imageio-ffmpeg

# 2) causal-conv1d 1.6.1 (no wheel for torch 2.13): build it.
if ! "$PY" -c "import torch, causal_conv1d_cuda" 2>/dev/null; then
  uv pip install --python "$PY" "nvidia-cuda-nvcc==13.0.88" "nvidia-cuda-crt==13.0.*" \
    "nvidia-nvvm==13.0.*" "nvidia-cuda-cccl==13.0.*"
  CUDA13="$("$PY" -c 'import nvidia, os; print(os.path.join(nvidia.__path__[0], "cu13"))')"
  ln -sfn lib "$CUDA13/lib64"
  ln -sf libcudart.so.13 "$CUDA13/lib/libcudart.so"
  if [[ ! -x "$TOOLCHAIN/bin/x86_64-conda-linux-gnu-g++" ]]; then
    conda create -y -q -p "$TOOLCHAIN" -c conda-forge --override-channels \
      "gxx_linux-64=13" "gcc_linux-64=13" "sysroot_linux-64=2.28"
  fi
  mkdir -p "$TOOLCHAIN/shim"
  ln -sf "$TOOLCHAIN/bin/x86_64-conda-linux-gnu-gcc" "$TOOLCHAIN/shim/gcc"
  ln -sf "$TOOLCHAIN/bin/x86_64-conda-linux-gnu-gcc" "$TOOLCHAIN/shim/cc"
  ln -sf "$TOOLCHAIN/bin/x86_64-conda-linux-gnu-g++" "$TOOLCHAIN/shim/g++"
  ln -sf "$TOOLCHAIN/bin/x86_64-conda-linux-gnu-g++" "$TOOLCHAIN/shim/c++"
  PATH="$TOOLCHAIN/shim:$CUDA13/bin:$PATH" CUDA_HOME="$CUDA13" CC=gcc CXX=g++ \
    CAUSAL_CONV1D_FORCE_BUILD=TRUE MAX_JOBS="${MAX_JOBS:-16}" \
    uv pip install --python "$PY" --no-build-isolation --no-cache causal-conv1d==1.6.1
fi

# 3) cuDNN 9.24 (praxis is checked with it; torch asks for 9.20). After torch.
uv pip install --python "$PY" --no-deps nvidia-cudnn-cu13==9.24.0.43
"$PY" -c "import torch, causal_conv1d_cuda, fla, praxis; print('praxis env OK', torch.__version__, torch.backends.cudnn.version())"

# 4) The LoRA folded into praxis-1-yam (CPU, ~60 GB RAM, ~55 GB disk).
if [[ ! -f "$MERGED/config.json" ]]; then
  cd "$DEPLOY_ROOT"
  "$PY" -m cobotmagic_deployment.tools.merge_praxis_lora --base "$BASE" --adapter "$ADAPTER" --out "$MERGED"
fi
echo "done. Start the server with: bash $DEPLOY_ROOT/scripts/serve_praxis_piper.sh"

#!/bin/bash
# The Python environment that converts models for Rockchip NPUs (tools/convert_rknn.py, tools/rknn_sim.py):
# rknn-toolkit2 and everything it needs, on an x86-64 Linux PC (WSL2 with Ubuntu 24.04 is fine).
#
#     bash tools/setup_rknn_env.sh [folder]            # default folder: ~/rknn-env, about 1.5 GB
#     PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple bash tools/setup_rknn_env.sh   # a mirror
#
# Everything goes into that one folder (a venv), nothing else on the computer is touched, and running it again
# only completes what is missing. Then:  ~/rknn-env/bin/python tools/convert_rknn.py ...
#
# Why exactly these versions (the toolkit is fussy):
#  - rknn-toolkit2 2.3.2: 2.5.0 fails some YOLO builds (airockchip/rknn-toolkit2#581); the toolkit on the PC and
#    librknnrt.so + rknn-toolkit-lite2 on the board should be the same version, and 2.3.2 is what boards with the
#    vendor 6.1 kernel (rknpu driver 0.9.8) are documented with
#  - numpy 1.26.4, protobuf 4.25.4: the toolkit breaks with numpy >= 2.4 and protobuf >= 7 (its own pins: <= 1.26.4, <= 4.25.4)
#  - torch 2.4.0 (CPU): the toolkit imports torch at start-up, even for ONNX models; it is the newest it supports
#  - setuptools < 80.1: the toolkit still imports pkg_resources
#  - opencv 4.11, scipy 1.14: the last ones that still work with numpy 1.x on Python 3.12
set -eu
ENV=${1:-$HOME/rknn-env}
export PIP_CONFIG_FILE=/dev/null                       # a machine-wide pip config may add other package sources
export PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.org/simple}
export PIP_DISABLE_PIP_VERSION_CHECK=1

python3 - <<'EOF' || { echo "Python 3.8 .. 3.12 is needed (the toolkit has no wheels for newer ones)"; exit 1; }
import sys
sys.exit(0 if (3, 8) <= sys.version_info[:2] <= (3, 12) else 1)
EOF
[ -x "$ENV/bin/python" ] || python3 -m venv "$ENV"
PY=$ENV/bin/python
PIP="$PY -m pip install --timeout 30 --retries 5 --only-binary :all:"

$PY -m pip install --quiet --upgrade pip
# the toolkit itself without its dependency list: that one would fetch the CUDA build of torch (several GB)
$PIP --no-deps "rknn-toolkit2==2.3.2"
$PIP "numpy==1.26.4" "protobuf==4.25.4" "onnx==1.16.1" "onnxruntime==1.20.1" "scipy==1.14.1" \
     psutil ruamel.yaml tqdm fast-histogram "opencv-python-headless==4.11.0.86" "setuptools<80.1.0"
# CPU-only torch, ~200 MB, from PyTorch's own index (PyPI would give the CUDA one)
$PIP --index-url https://download.pytorch.org/whl/cpu --extra-index-url "$PIP_INDEX_URL" "torch==2.4.0"

$PY - <<'EOF'
import importlib.metadata as md
import torch  # noqa: F401
from rknn.api import RKNN  # noqa: F401
print("ready:", ", ".join("%s %s" % (n, md.version(n)) for n in
      ("rknn-toolkit2", "numpy", "onnx", "onnxruntime", "torch", "opencv-python-headless")))
EOF

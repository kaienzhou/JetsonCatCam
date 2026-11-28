#!/usr/bin/env bash
# Export YOLOv8n to ONNX with a static input shape that TensorRT 8.0 (JetPack 4.6) accepts.
# Run this on a normal PC (Linux / WSL) with Python 3.9+; it uses its own virtualenv.
#
#     bash tools/export_yolo.sh                  # 384x512 480x640 576x768 768x1024
#     SIZES="768x1024" bash tools/export_yolo.sh # only the sizes you name
#
# A model you trained yourself (docs/tutorial/05-train.md): WEIGHTS is the .pt the training made,
# NAME is what the files are called (default yolov8n). The class list must stay the 80 of COCO.
#
#     WEIGHTS=runs/detect/cat1/weights/best.pt NAME=cat1 SIZES="384x512 768x1024" bash tools/export_yolo.sh
#       -> $WORK/cat1_384x512.onnx  $WORK/cat1_768x1024.onnx
#
# Then copy the .onnx files to the Jetson (models/ in this project) and build the engines
# there with tools/build_engine.sh (an engine only works on the GPU and TensorRT version
# it was built with).
#
# Input size is height x width, a multiple of 32; 3:4 sizes match the 4:3 frames of the
# camera (no padding). A bigger input finds smaller / more distant cats but costs time:
# the network takes about as long as the number of pixels, 24 ms at 384x512 on a Nano 2GB.
set -e
SIZES="${SIZES:-384x512 480x640 576x768 768x1024}"
WORK="${WORK:-$HOME/yolo-export}"
WEIGHTS="${WEIGHTS:-yolov8n.pt}"
NAME="${NAME:-yolov8n}"
# a weights file named relative to where you are now has to be found again after the cd below
[ -f "$WEIGHTS" ] && WEIGHTS="$(cd "$(dirname "$WEIGHTS")" && pwd)/$(basename "$WEIGHTS")"
mkdir -p "$WORK" && cd "$WORK"
[ -d .venv ] || python3 -m venv .venv
. .venv/bin/activate
pip install --quiet --upgrade pip
# CPU PyTorch is enough for exporting (about 200 MB instead of several GB)
pip install --quiet torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install --quiet ultralytics onnx onnxslim onnxruntime
python - "$WEIGHTS" "$NAME" $SIZES <<'PY'
import shutil
import sys
from ultralytics import YOLO
weights, name = sys.argv[1:3]
for size in sys.argv[3:]:
    h, w = (int(v) for v in size.split("x"))
    out = YOLO(weights).export(format="onnx", imgsz=(h, w), opset=12, simplify=True,
                               dynamic=False, batch=1)
    shutil.copy(out, "%s_%dx%d.onnx" % (name, h, w))
    print("wrote %s_%dx%d.onnx" % (name, h, w))
PY
ls -la "$WORK"/*.onnx

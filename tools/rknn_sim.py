"""The simulator of rknn-toolkit2 as a detector, for judging a model before there is a board (PC only).

    from rknn_sim import make_sim
    det = make_sim("yolov8n_768x1024.onnx", "int8", "calib/768x1024/list.txt")
    det.detect(frame)      # like every other detector in catcam.yolo

The simulator computes what the NPU computes (8-bit numbers and all), slowly. It cannot open a finished
.rknn file ("not support inference on the simulator"): it has to build the model itself, so this
quantizes again every time it is called - a minute or so for the calibration pictures. The speed of the
real NPU cannot be learned from it, only what the quantization does to the results.

tools/range_test.py takes these as pipes: "1024x768:yolov8n_768x1024.onnx@int8=calib/768x1024/list.txt".
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import convert_rknn  # noqa: E402
from catcam.yolo import CAT, RknnYolo  # noqa: E402


def make_sim(onnx_path, quant="fp16", dataset=None, hybrid=None, conf=0.4, iou=0.5, class_ids=(CAT,)):
    """quant: "fp16" or "int8" (needs dataset, a list of calibration pictures); hybrid: see convert_rknn.py."""
    from rknn.api import RKNN
    rknn = RKNN(verbose=False)
    shape, _ = convert_rknn.build_model(rknn, onnx_path, quant, dataset, hybrid)
    if rknn.init_runtime() != 0:   # no target: the simulator
        raise RuntimeError("the simulator did not start")
    return RknnYolo.around(rknn, shape[2:], conf=conf, iou=iou, class_ids=class_ids)


def parse_spec(spec):
    """"model.onnx@int8=list.txt", "model.onnx@fp16", "model.onnx@int8hybrid=list.txt" -> make_sim arguments,
    or None if the spec has no @ (an ordinary file)."""
    if "@" not in spec:
        return None
    path, _, how = spec.partition("@")
    mode, _, dataset = how.partition("=")
    hybrid = None
    if mode.endswith("hybrid"):
        mode, hybrid = mode[:-len("hybrid")], 0.999
    if mode not in ("fp16", "int8") or (mode == "int8" and not dataset):
        raise SystemExit("%s: expected <model>.onnx@fp16 or <model>.onnx@int8[hybrid]=<calibration list>" % spec)
    return path, mode, dataset or None, hybrid

"""YOLOv8 ONNX -> RKNN model for a Rockchip NPU (RK3588 / RK3588S: Orange Pi 5, Radxa Rock 5 ...).

Run it on an x86-64 Linux PC (WSL2 is fine) in an environment made by tools/setup_rknn_env.sh:

    python tools/convert_rknn.py yolov8n_768x1024.onnx models/yolov8n_768x1024.fp16.rknn --quant fp16
    python tools/convert_rknn.py yolov8n_768x1024.onnx models/yolov8n_768x1024.int8.rknn \
        --quant int8 --dataset calib/768x1024/list.txt

The .onnx files are the ones tools/export_yolo.sh makes (static input size, opset 12, any size that
is a multiple of 32). The network is cut after the six 1x1 convolutions of the detection head: what
comes after them (sigmoid, softmax over the box bins, anchors, strides) does not survive 8-bit
numbers and is slow on an NPU anyway, so catcam.yolo.decode_split does it on the CPU.

Next to the model it writes <model>.rknn.json with the input size and how it was made; catcam.yolo
reads the size from there.

--quant int8 needs --dataset: a text file with one picture path per line, pictures of the size the
network takes (tools/make_calib.py makes such a set; pictures of your own camera and your own cat
are better). --hybrid keeps the layers that quantize worst in 16-bit float (slower, more accurate).
"""
import argparse
import json
import os
import re
import sys
import time

# /model.22/cv2.0/cv2.0.2/Conv: box branch (cv2) or class branch (cv3) of a grid level, its last convolution
HEAD_CONV = re.compile(r"^/model\.\d+/cv([23])\.(\d)/cv\1\.\2\.2/Conv$")


def head_cuts(nodes):
    """Tensors where the NPU part of the network ends: the output of the last convolution of every box and
    class branch of the detection head, ordered box, class, box, class ... from the finest grid to the
    coarsest. nodes: the nodes of an ONNX graph (anything with op_type, name, input, output)."""
    plain = ("Reshape", "Concat")
    # a head convolution is a cut if all it feeds is the reshaping and joining of the head's outputs
    feeds = set(x for n in nodes if n.op_type in plain for x in n.input)
    feeds -= set(x for n in nodes if n.op_type not in plain for x in n.input)
    found = []
    for n in nodes:
        m = HEAD_CONV.match(n.name) if n.op_type == "Conv" else None
        if m and n.output[0] in feeds:
            found.append((int(m.group(2)), int(m.group(1)), n.output[0]))
    return [name for _, _, name in sorted(found)]


def input_shape(graph):
    """[1, 3, h, w] of the first input of an ONNX graph."""
    return [d.dim_value for d in graph.input[0].type.tensor_type.shape.dim]


def build_model(rknn, onnx_path, quant="fp16", dataset=None, hybrid=None, algorithm="normal", target="rk3588"):
    """Everything up to a built model inside the RKNN object (which can then be exported, or run in the
    simulator): config, loading the ONNX file cut after the head convolutions, build.
    Returns (input shape [1, 3, h, w], the names of the cut tensors)."""
    import onnx
    graph = onnx.load(onnx_path).graph
    cuts = head_cuts(graph.node)
    if len(cuts) != 6:
        raise SystemExit("expected six head convolutions (box and class, three grid levels) in %s, found %d: this "
                         "is not an Ultralytics YOLOv8-style detector, or its layers are named differently"
                         % (onnx_path, len(cuts)))
    config = {"mean_values": [[0, 0, 0]], "std_values": [[255, 255, 255]], "target_platform": target}
    build = {"do_quantization": quant == "int8", "dataset": dataset}
    if quant == "int8":
        config["quantized_algorithm"] = algorithm
        if hybrid is not None:
            config["auto_hybrid_cos_thresh"] = hybrid
            build["auto_hybrid"] = True
    for step, call in (("config", lambda: rknn.config(**config)),
                       ("load_onnx", lambda: rknn.load_onnx(model=onnx_path, outputs=cuts)),
                       ("build", lambda: rknn.build(**build))):
        if call() not in (0, None):
            raise SystemExit("rknn.%s failed" % step)
    return input_shape(graph), cuts


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("onnx", help="YOLOv8 export with a static input size")
    ap.add_argument("out", help="the .rknn file to write")
    ap.add_argument("--quant", choices=("fp16", "int8"), default="fp16",
                    help="fp16: no calibration, about 3x slower on the NPU; int8: needs --dataset (default fp16)")
    ap.add_argument("--dataset", help="text file, one calibration picture path per line (for --quant int8)")
    ap.add_argument("--target", default="rk3588", help="chip (default rk3588, which is also the RK3588S)")
    ap.add_argument("--hybrid", nargs="?", const=0.999, type=float, metavar="COSINE",
                    help="int8: keep layers in fp16 where the quantized network drifts away from the float one "
                         "(cosine similarity below COSINE, default 0.999)")
    ap.add_argument("--algorithm", choices=("normal", "mmse", "kl_divergence"), default="normal",
                    help="int8: how the value ranges are chosen (mmse is slower, sometimes more accurate)")
    args = ap.parse_args()
    if args.quant == "int8" and not (args.dataset and os.path.isfile(args.dataset)):
        ap.error("--quant int8 needs --dataset <list of pictures>")
    if args.hybrid is not None and args.quant != "int8":
        ap.error("--hybrid only makes sense with --quant int8")

    from rknn.api import RKNN
    try:
        from importlib.metadata import version
    except ImportError:  # python < 3.8
        version = lambda name: "unknown"

    started = time.time()
    rknn = RKNN(verbose=False)
    shape, cuts = build_model(rknn, args.onnx, args.quant, args.dataset, args.hybrid, args.algorithm, args.target)
    print("input %s, the network ends at:" % shape)
    for name in cuts:
        print("   ", name)
    if rknn.export_rknn(args.out) not in (0, None):
        sys.exit("rknn.export_rknn failed")
    rknn.release()

    count = 0
    if args.dataset:
        with open(args.dataset) as f:
            count = sum(1 for line in f if line.strip())
    meta = {"input": shape, "outputs": cuts, "reg_max": 16, "classes": 80, "target": args.target,
            "quant": args.quant, "hybrid": args.hybrid, "algorithm": args.algorithm if args.quant == "int8" else None,
            "calibration_pictures": count, "toolkit": version("rknn-toolkit2"),
            "source": os.path.basename(args.onnx), "seconds": round(time.time() - started, 1)}
    with open(args.out + ".json", "w") as f:
        json.dump(meta, f, indent=2)
    print("wrote %s (%.1f MB) in %.0f s" % (args.out, os.path.getsize(args.out) / 1e6, time.time() - started))


if __name__ == "__main__":
    main()

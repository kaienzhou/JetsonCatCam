"""YOLOv8 on TensorRT for the Jetson Nano (JetPack 4.6: TensorRT 8.0, Python 3.6).

The engine is built from an ONNX export with static input shape, e.g.
    /usr/src/tensorrt/bin/trtexec --onnx=yolov8n_384x512.onnx --fp16 \
        --saveEngine=yolov8n_384x512.fp16.engine
(see tools/export_yolo.sh). Input is 1x3xHxW float32 RGB in 0..1, output is
1x(4+80)xN: rows 0-3 are cx, cy, w, h in input pixels, rows 4.. are the COCO class
scores (sigmoid already applied, no objectness).

Input and output live in CUDA mapped (zero-copy) memory allocated through jetson-utils,
so no pycuda is needed.

Two more ways to run the same network, behind the same detect(): OnnxYolo (onnxruntime, any
computer) and RknnYolo (the NPU of Rockchip chips such as the RK3588; the network ends at the
head convolutions and decode_split does the rest on the CPU, see docs/rockchip.md).
"""
import json
import math
import os
import re

import numpy as np

COCO = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush"]
CAT = COCO.index("cat")


def nms(boxes, scores, iou_thr):
    """Greedy non-maximum suppression. boxes: (n, 4) x1, y1, x2, y2. Returns kept indices."""
    order = scores.argsort()[::-1]
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        rest = order[1:]
        if not rest.size:
            break
        w = np.maximum(0.0, np.minimum(boxes[i, 2], boxes[rest, 2]) - np.maximum(boxes[i, 0], boxes[rest, 0]))
        h = np.maximum(0.0, np.minimum(boxes[i, 3], boxes[rest, 3]) - np.maximum(boxes[i, 1], boxes[rest, 1]))
        inter = w * h
        iou = inter / (area[i] + area[rest] - inter + 1e-9)
        order = rest[iou <= iou_thr]
    return keep


def decode(out, conf=0.4, iou=0.5, class_ids=None):
    """Candidate boxes of one YOLOv8 output (4 + classes, N) -> [(class_id, score, (x1, y1, x2, y2))].

    Boxes are in input pixels, best score first. class_ids limits the work to those
    classes (reading only their score rows); None looks at all of them.
    """
    if class_ids is None:
        scores = out[4:]
        best = scores.max(axis=0)
        idx = np.nonzero(best >= conf)[0]
        if not idx.size:
            return []
        ids = scores[:, idx].argmax(axis=0)  # only for the few candidate anchors
    else:
        rows = out[[4 + c for c in class_ids]]
        best = rows.max(axis=0)
        idx = np.nonzero(best >= conf)[0]
        if not idx.size:
            return []
        ids = np.asarray(class_ids)[rows[:, idx].argmax(axis=0)]
    cx, cy, w, h = out[0, idx], out[1, idx], out[2, idx], out[3, idx]
    boxes = np.stack([cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0], axis=1)
    return suppress(boxes, best[idx], ids, iou)


def suppress(boxes, scores, classes, iou_thr):
    """Candidates -> [(class_id, score, (x1, y1, x2, y2))], best first, overlaps removed within each class only."""
    found = []
    for c in np.unique(classes):
        m = np.nonzero(classes == c)[0]
        for k in nms(boxes[m], scores[m], iou_thr):
            found.append((int(c), float(scores[m[k]]), tuple(float(v) for v in boxes[m[k]])))
    found.sort(key=lambda d: -d[1])
    return found


def decode_split(outputs, size, conf=0.4, iou=0.5, class_ids=None, reg_max=16):
    """Boxes of a YOLOv8 whose graph ends at the convolutions of its detection head (tools/convert_rknn.py).

    A network on an NPU is kept to what the NPU does well: it ends after the six 1x1 convolutions of the
    head, and this turns their output into boxes on the CPU. outputs: those six tensors, any order, each
    (1, C, H, W) or (C, H, W). Per grid level one has 4 * reg_max channels - for the left, top, right and
    bottom side of the box a distribution over reg_max bins, the distance to that side in grid cells - and
    one has a channel per class, before the sigmoid. size: (height, width) of the network input.

    Same result as decode() on the full network: [(class_id, score, (x1, y1, x2, y2))] in input pixels, best
    first. Only the grid cells that can hold a wanted class above conf are looked at (about all of them are
    not), and the sigmoid is only taken of those: sigmoid(x) >= conf is x >= log(conf / (1 - conf)).
    """
    conf = min(max(conf, 1e-6), 1.0 - 1e-6)
    limit = math.log(conf / (1.0 - conf))
    wanted = None if class_ids is None else [int(c) for c in class_ids]
    levels = {}
    for out in outputs:
        out = np.asarray(out)
        if out.ndim == 4:
            out = out[0]
        levels.setdefault(out.shape[1:], {})["box" if out.shape[0] == 4 * reg_max else "cls"] = out
    bins = np.arange(reg_max, dtype=np.float32)[None, :, None]
    boxes, scores, classes = [], [], []
    for (h, w), level in sorted(levels.items(), reverse=True):
        if "box" not in level or "cls" not in level:
            raise ValueError("grid %dx%d: need one box and one class tensor, got %s" % (h, w, sorted(level)))
        logits = level["cls"] if wanted is None else level["cls"][wanted]
        ys, xs = np.nonzero(logits.max(axis=0) >= limit)
        if not ys.size:
            continue
        cand = logits[:, ys, xs]                                    # (classes, candidates)
        best = cand.argmax(axis=0)
        scores.append(1.0 / (1.0 + np.exp(-cand[best, np.arange(best.size)])))
        classes.append(best if wanted is None else np.asarray(wanted)[best])
        dfl = level["box"][:, ys, xs].astype(np.float32).reshape(4, reg_max, -1)
        dfl = np.exp(dfl - dfl.max(axis=1, keepdims=True))          # softmax over the bins
        dist = (dfl * bins).sum(axis=1) / dfl.sum(axis=1)           # (4, candidates): l, t, r, b in cells
        sy, sx = size[0] / float(h), size[1] / float(w)
        cx, cy = xs + 0.5, ys + 0.5
        boxes.append(np.stack([(cx - dist[0]) * sx, (cy - dist[1]) * sy,
                               (cx + dist[2]) * sx, (cy + dist[3]) * sy], axis=1))
    if not boxes:
        return []
    return suppress(np.concatenate(boxes), np.concatenate(scores), np.concatenate(classes), iou)


def letterbox_params(fw, fh, w, h):
    """Fit a (fw, fh) frame into a (w, h) network input keeping the aspect ratio.

    Returns (scale, new width, new height, x offset, y offset) of the resized frame.
    """
    scale = min(w / float(fw), h / float(fh))
    nw, nh = int(round(fw * scale)), int(round(fh * scale))
    return scale, nw, nh, (w - nw) // 2, (h - nh) // 2


def to_frame(box, fw, fh, scale, dx, dy):
    """Box in network-input pixels -> (l, t, r, b) normalized to the frame, clipped to 0..1."""
    x1, y1, x2, y2 = box
    out = ((x1 - dx) / (fw * scale), (y1 - dy) / (fh * scale),
           (x2 - dx) / (fw * scale), (y2 - dy) / (fh * scale))
    return tuple(min(1.0, max(0.0, v)) for v in out)


def pixel_window(window, fw, fh, minimum=16):
    """Window (l, t, r, b normalized) -> ((x0, y0, x1, y1) in pixels of a (fw, fh) frame,
    the window as those pixels really cut it), or None if it is empty or tiny."""
    x0, x1 = int(round(window[0] * fw)), int(round(window[2] * fw))
    y0, y1 = int(round(window[1] * fh)), int(round(window[3] * fh))
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(fw, x1), min(fh, y1)
    if x1 - x0 < minimum or y1 - y0 < minimum:
        return None
    return (x0, y0, x1, y1), (x0 / float(fw), y0 / float(fh), x1 / float(fw), y1 / float(fh))


def from_window(box, window):
    """Box normalized to a window of the picture -> normalized to the whole picture."""
    l, t, r, b = window
    w, h = r - l, b - t
    return (l + box[0] * w, t + box[1] * h, l + box[2] * w, t + box[3] * h)


class YoloBase(object):
    """Everything around a YOLOv8 network, whatever runs it: frame -> network input, and the
    network's output -> boxes normalized to the frame. Subclasses set cv2, conf, iou, class_ids,
    names, w, h and implement _infer(blob)."""

    names = COCO

    def _prepare(self, img):
        """The letterboxed BGR picture (h, w, 3) uint8 -> what the network takes: (1, 3, h, w) float32 RGB 0..1."""
        return self.cv2.dnn.blobFromImage(img, 1.0 / 255.0, (self.w, self.h), swapRB=True, crop=False)

    def _infer(self, blob):
        """What _prepare made -> output of the network, normally (4 + classes, anchors)."""
        raise NotImplementedError

    def _decode(self, out):
        """Output of the network -> [(class id, score, (x1, y1, x2, y2) in input pixels)], best first."""
        return decode(out, self.conf, self.iou, self.class_ids)

    def detect(self, frame, window=None):
        """frame: BGR uint8 (h, w, 3) -> [(class name, score, (l, t, r, b) normalized to the frame)].

        window = (l, t, r, b) normalized: look only at that part of the frame (the network then
        sees it bigger, so smaller or more distant things are found). Boxes still come back
        normalized to the whole frame.
        """
        cv2 = self.cv2
        cut = pixel_window(window, frame.shape[1], frame.shape[0]) if window else None
        if cut is not None:
            (x0, y0, x1, y1), window = cut
            frame = frame[y0:y1, x0:x1]
        else:
            window = None
        fh, fw = frame.shape[:2]
        scale, nw, nh, dx, dy = letterbox_params(fw, fh, self.w, self.h)
        if (nw, nh) == (fw, fh):
            img = frame
        else:  # INTER_AREA averages when shrinking; plain bilinear would skip pixels
            img = cv2.resize(frame, (nw, nh),
                             interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
        if (nw, nh) != (self.w, self.h):  # letterbox: keep the aspect ratio, pad with grey
            canvas = np.full((self.h, self.w, 3), 114, np.uint8)
            canvas[dy:dy + nh, dx:dx + nw] = img
            img = canvas
        results = []
        for cid, score, box in self._decode(self._infer(self._prepare(img))):
            box = to_frame(box, fw, fh, scale, dx, dy)
            results.append((self.names[cid], score, from_window(box, window) if window else box))
        return results


class OnnxYolo(YoloBase):
    """The same thing with onnxruntime on a normal computer (no Jetson): for trying out ideas
    and for tests that need a real network. Takes the .onnx files tools/export_yolo.sh makes."""

    def __init__(self, onnx_path, conf=0.4, iou=0.5, class_ids=(CAT,), threads=0):
        import cv2
        import onnxruntime
        self.cv2 = cv2
        self.conf = conf
        self.iou = iou
        self.class_ids = list(class_ids) if class_ids else None
        options = onnxruntime.SessionOptions()
        if threads:
            options.intra_op_num_threads = threads
        options.log_severity_level = 3
        self.session = onnxruntime.InferenceSession(onnx_path, options, providers=["CPUExecutionProvider"])
        spec = self.session.get_inputs()[0]
        self.input_name = spec.name
        self.h, self.w = int(spec.shape[2]), int(spec.shape[3])

    def _infer(self, blob):
        return self.session.run(None, {self.input_name: blob})[0][0]


_LOGGER = []


def trt_logger(trt):
    """The one TensorRT logger of this process, kept alive for good. TensorRT remembers the first logger it
    is given and keeps using it: a logger that goes out of scope after the first engine was loaded (and a
    second engine, the one that follows the cat, bringing its own) made the process crash on exit."""
    if not _LOGGER:
        _LOGGER.append(trt.Logger(trt.Logger.WARNING))
    return _LOGGER[0]


class YoloTrt(YoloBase):
    """Runs a YOLOv8 TensorRT engine on BGR frames (OpenCV) and returns normalized boxes."""

    def __init__(self, engine_path, utils, conf=0.4, iou=0.5, class_ids=(CAT,)):
        import cv2
        import tensorrt as trt
        self.cv2 = cv2
        self.conf = conf
        self.iou = iou
        self.class_ids = list(class_ids) if class_ids else None
        self.runtime = trt.Runtime(trt_logger(trt))
        with open(engine_path, "rb") as f:
            self.engine = self.runtime.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError("cannot load TensorRT engine %s (built with another TensorRT "
                               "version or for another GPU?)" % engine_path)
        self.ctx = self.engine.create_execution_context()
        shape_in = tuple(self.engine.get_binding_shape(0))    # (1, 3, H, W)
        shape_out = tuple(self.engine.get_binding_shape(1))   # (1, 4 + classes, N)
        if len(shape_in) != 4 or shape_in[0] != 1 or -1 in shape_in + shape_out:
            raise RuntimeError("engine needs static shapes, got %s -> %s" % (shape_in, shape_out))
        self.h, self.w = shape_in[2], shape_in[3]
        self.rows, self.anchors = shape_out[1], shape_out[2]
        self.mem_in = utils.cudaAllocMapped(size=3 * self.h * self.w * 4)
        self.mem_out = utils.cudaAllocMapped(size=self.rows * self.anchors * 4)
        # numpy views of the mapped memory (shape (rows*cols, width, 1) -> reshape is a view)
        self.view_in = utils.cudaToNumpy(self.mem_in, width=self.w, height=3 * self.h, depth=1)
        self.view_in = self.view_in.reshape(3, self.h, self.w)
        self.view_out = utils.cudaToNumpy(self.mem_out, width=self.anchors, height=self.rows, depth=1)
        self.view_out = self.view_out.reshape(self.rows, self.anchors)
        self.bindings = [int(self.mem_in.ptr), int(self.mem_out.ptr)]
        self.names = COCO

    def _infer(self, blob):
        np.copyto(self.view_in, blob.reshape(3, self.h, self.w))
        if not self.ctx.execute_v2(self.bindings):
            raise RuntimeError("TensorRT execution failed")
        # all classes: one bulk copy out of the mapped memory is much faster than letting
        # numpy walk over it; cat only: reading a single row straight from it is cheapest
        return np.array(self.view_out) if self.class_ids is None else self.view_out


def read_meta(model_path):
    """What tools/convert_rknn.py wrote next to a .rknn file (<file>.rknn.json): at least "input": [1, 3, h, w].
    Without that file the h x w in the file name does it (yolov8n_768x1024.int8.rknn: 768 high, 1024 wide)."""
    try:
        with open(model_path + ".json") as f:
            return json.load(f)
    except (IOError, OSError, ValueError):
        pass
    found = re.search(r"(\d+)x(\d+)", os.path.basename(model_path))
    if not found:
        raise RuntimeError("%s.json is missing and the file name has no HxW in it, so the size of the "
                           "network input is not known" % model_path)
    return {"input": [1, 3, int(found.group(1)), int(found.group(2))]}


class RknnYolo(YoloBase):
    """YOLOv8 on the NPU of a Rockchip chip (RK3588: Orange Pi 5, Radxa Rock 5 ...) with rknn-toolkit-lite2.

    The .rknn file comes from tools/convert_rknn.py: the network ends after the six convolutions of its
    detection head and decode_split turns those into boxes on the CPU. The picture goes in as it is (uint8
    RGB): the division by 255 is part of the model. core_mask: "auto", "0", "1", "2", "0_1" or "0_1_2", the
    NPU cores to use (RK3588 has three; a second model can run on another core at the same time).

    On a PC the simulator of the full rknn-toolkit2 can stand in for the NPU (slow, but it computes what
    the NPU computes, so accuracy can be judged before there is a board): see around() and
    tools/rknn_sim.py. The simulator cannot open a finished .rknn file, it has to build the model itself.
    """

    def __init__(self, rknn_path, conf=0.4, iou=0.5, class_ids=(CAT,), core_mask="auto"):
        from rknnlite.api import RKNNLite
        meta = read_meta(rknn_path)
        rknn = RKNNLite(verbose=False)
        if rknn.load_rknn(rknn_path) != 0:
            raise RuntimeError("cannot load %s" % rknn_path)
        if rknn.init_runtime(core_mask=getattr(RKNNLite, "NPU_CORE_" + core_mask.upper().replace("-", "_"))) != 0:
            raise RuntimeError("cannot start the NPU runtime for %s (is the rknpu driver there, does librknnrt.so "
                               "have the same version as the toolkit that made the model?)" % rknn_path)
        self._setup(rknn, meta["input"][2:], conf, iou, class_ids, int(meta.get("reg_max", 16)))

    @classmethod
    def around(cls, rknn, size, conf=0.4, iou=0.5, class_ids=(CAT,), reg_max=16):
        """A detector around anything that already runs the model and has inference(inputs=[picture]) ->
        the six head tensors, like the simulator of rknn-toolkit2. size: (h, w) of the network input."""
        det = cls.__new__(cls)
        det._setup(rknn, size, conf, iou, class_ids, reg_max)
        return det

    def _setup(self, rknn, size, conf, iou, class_ids, reg_max):
        import cv2
        self.cv2 = cv2
        self.rknn = rknn
        self.h, self.w = int(size[0]), int(size[1])
        self.conf = conf
        self.iou = iou
        self.class_ids = list(class_ids) if class_ids else None
        self.reg_max = reg_max

    def _prepare(self, img):
        return self.cv2.cvtColor(img, self.cv2.COLOR_BGR2RGB)[None]     # (1, h, w, 3): the toolkit wants NHWC

    def _infer(self, img):
        return self.rknn.inference(inputs=[img])

    def _decode(self, outputs):
        return decode_split(outputs, (self.h, self.w), self.conf, self.iou, self.class_ids, self.reg_max)

    def close(self):
        self.rknn.release()

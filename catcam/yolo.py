"""YOLOv8 on TensorRT for the Jetson Nano (JetPack 4.6: TensorRT 8.0, Python 3.6).

The engine is built from an ONNX export with static input shape, e.g.
    /usr/src/tensorrt/bin/trtexec --onnx=yolov8n_384x512.onnx --fp16 \
        --saveEngine=yolov8n_384x512.fp16.engine
(see tools/export_yolo.sh). Input is 1x3xHxW float32 RGB in 0..1, output is
1x(4+80)xN: rows 0-3 are cx, cy, w, h in input pixels, rows 4.. are the COCO class
scores (sigmoid already applied, no objectness).

Input and output live in CUDA mapped (zero-copy) memory allocated through jetson-utils,
so no pycuda is needed.
"""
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
    sc, cls = best[idx], ids
    found = []
    for c in np.unique(cls):  # suppress overlaps within each class only
        m = np.nonzero(cls == c)[0]
        for k in nms(boxes[m], sc[m], iou):
            found.append((int(c), float(sc[m[k]]), tuple(float(v) for v in boxes[m[k]])))
    found.sort(key=lambda d: -d[1])
    return found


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

    def _infer(self, blob):
        """(1, 3, h, w) float32 RGB 0..1 -> output of the network as (4 + classes, anchors)."""
        raise NotImplementedError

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
        blob = cv2.dnn.blobFromImage(img, 1.0 / 255.0, (self.w, self.h), swapRB=True, crop=False)
        results = []
        for cid, score, box in decode(self._infer(blob), self.conf, self.iou, self.class_ids):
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

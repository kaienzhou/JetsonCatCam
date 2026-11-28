"""Pure-numpy parts of the YOLO detector: NMS, decoding, letterbox maths."""
import unittest

try:
    import numpy as np
except ImportError:  # e.g. the system python in WSL; the Jetson and the export venv have numpy
    np = None

if np is not None:
    from catcam import yolo


def head(rows):
    """Build a (4 + 80, N) YOLOv8 output from [(cx, cy, w, h, {class_id: score}), ...]."""
    out = np.zeros((4 + 80, len(rows)), np.float32)
    for i, (cx, cy, w, h, scores) in enumerate(rows):
        out[0:4, i] = (cx, cy, w, h)
        for cid, s in scores.items():
            out[4 + cid, i] = s
    return out


@unittest.skipIf(np is None, "numpy not installed")
class NmsTest(unittest.TestCase):
    def test_overlapping_boxes_keep_only_the_best(self):
        boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], np.float32)
        scores = np.array([0.6, 0.9, 0.7], np.float32)
        self.assertEqual(yolo.nms(boxes, scores, 0.5), [1, 2])

    def test_single_box(self):
        self.assertEqual(yolo.nms(np.array([[0, 0, 5, 5]], np.float32), np.array([0.5], np.float32), 0.5), [0])


@unittest.skipIf(np is None, "numpy not installed")
class DecodeTest(unittest.TestCase):
    def test_cat_box_is_converted_from_centre_size_to_corners(self):
        out = head([(100, 80, 40, 20, {yolo.CAT: 0.9})])
        (cid, score, box), = yolo.decode(out, conf=0.4, iou=0.5)
        self.assertEqual(cid, yolo.CAT)
        self.assertAlmostEqual(score, 0.9, places=5)
        self.assertEqual(box, (80.0, 70.0, 120.0, 90.0))

    def test_below_threshold_is_dropped(self):
        self.assertEqual(yolo.decode(head([(10, 10, 5, 5, {yolo.CAT: 0.3})]), conf=0.4), [])

    def test_duplicates_of_one_class_are_merged_but_other_classes_survive(self):
        out = head([(100, 100, 50, 50, {yolo.CAT: 0.9}),
                    (102, 101, 50, 50, {yolo.CAT: 0.8}),           # same cat, shifted a little
                    (100, 100, 50, 50, {yolo.COCO.index("dog"): 0.7})])  # a dog on the same spot
        found = yolo.decode(out, conf=0.4, iou=0.5)
        self.assertEqual([(c, round(s, 2)) for c, s, _ in found],
                         [(yolo.CAT, 0.9), (yolo.COCO.index("dog"), 0.7)])

    def test_class_filter_ignores_other_classes(self):
        out = head([(10, 10, 5, 5, {yolo.COCO.index("dog"): 0.99}),
                    (60, 60, 5, 5, {yolo.CAT: 0.5})])
        found = yolo.decode(out, conf=0.4, class_ids=[yolo.CAT])
        self.assertEqual([c for c, _, _ in found], [yolo.CAT])

    def test_results_are_sorted_best_first(self):
        out = head([(10, 10, 5, 5, {yolo.CAT: 0.5}), (100, 100, 5, 5, {yolo.CAT: 0.8})])
        self.assertEqual([round(s, 1) for _, s, _ in yolo.decode(out)], [0.8, 0.5])


SIZE = (64, 96)                     # network input (h, w) of the little fake networks below
GRIDS = [(8, 12), (4, 6), (2, 3)]   # strides 8, 16, 32


def split_levels(cells):
    """The six head tensors of a tiny YOLOv8 whose graph ends at the head convolutions, built from
    [(level, gy, gx, (l, t, r, b) in grid cells, {class_id: logit})]: the box distribution of each side peaks
    on the chosen bin, every class has a very negative logit except the given ones."""
    boxes = [np.full((1, 64, h, w), -10.0, np.float32) for h, w in GRIDS]
    classes = [np.full((1, 80, h, w), -10.0, np.float32) for h, w in GRIDS]
    for level, gy, gx, dist, logits in cells:
        for side, d in enumerate(dist):
            boxes[level][0, side * 16 + int(d), gy, gx] = 10.0
        for cid, logit in logits.items():
            classes[level][0, cid, gy, gx] = logit
    return [t for pair in zip(boxes, classes) for t in pair]


@unittest.skipIf(np is None, "numpy not installed")
class DecodeSplitTest(unittest.TestCase):
    DOG = yolo.COCO.index("dog") if np is not None else 0

    def test_box_comes_from_the_distances_to_the_four_sides(self):
        # level 1 (stride 16), cell (y 1, x 2): centre (2.5, 1.5) cells; 1 left, 2 up, 3 right, 1 down
        outs = split_levels([(1, 1, 2, (1, 2, 3, 1), {yolo.CAT: 2.0})])
        (cid, score, box), = yolo.decode_split(outs, SIZE, conf=0.4)
        self.assertEqual(cid, yolo.CAT)
        self.assertAlmostEqual(score, 1 / (1 + np.exp(-2.0)), places=4)
        for got, want in zip(box, (24.0, -8.0, 88.0, 40.0)):
            self.assertAlmostEqual(got, want, places=2)

    def test_tensor_order_and_the_batch_dimension_do_not_matter(self):
        outs = split_levels([(0, 3, 4, (1, 1, 1, 1), {yolo.CAT: 3.0})])
        want = yolo.decode_split(outs, SIZE)
        got = yolo.decode_split([o[0] for o in reversed(outs)], SIZE)
        self.assertEqual(len(got), 1)
        self.assertEqual(got, want)

    def test_threshold_and_class_filter(self):
        outs = split_levels([(0, 1, 1, (1, 1, 1, 1), {yolo.CAT: -1.0}),    # 0.27: too weak
                             (0, 5, 8, (1, 1, 1, 1), {self.DOG: 3.0}),
                             (2, 0, 1, (1, 1, 1, 1), {yolo.CAT: 2.5})])
        everything = yolo.decode_split(outs, SIZE, conf=0.4)
        self.assertEqual(sorted(c for c, _, _ in everything), sorted([self.DOG, yolo.CAT]))      # the weak cat is gone
        self.assertEqual([c for c, _, _ in yolo.decode_split(outs, SIZE, conf=0.4, class_ids=[yolo.CAT])], [yolo.CAT])
        self.assertEqual(len(yolo.decode_split(outs, SIZE, conf=0.2, class_ids=[yolo.CAT])), 2)  # lower bar: it is back

    def test_nothing_above_the_threshold_is_no_detection(self):
        self.assertEqual(yolo.decode_split(split_levels([]), SIZE), [])

    def test_the_same_cat_seen_by_neighbouring_cells_is_merged(self):
        outs = split_levels([(0, 3, 4, (2, 2, 2, 2), {yolo.CAT: 3.0}),
                             (0, 3, 5, (3, 2, 1, 2), {yolo.CAT: 2.0})])   # box shifted by one cell
        found = yolo.decode_split(outs, SIZE, conf=0.4, iou=0.5)
        self.assertEqual(len(found), 1)
        self.assertAlmostEqual(found[0][1], 1 / (1 + np.exp(-3.0)), places=4)

    def test_a_missing_half_of_a_level_is_an_error(self):
        with self.assertRaises(ValueError):
            yolo.decode_split(split_levels([])[:-1], SIZE)

    def test_agrees_with_decode_on_the_full_network_output(self):
        # an independent, slow, cell by cell computation of what the full network would have output
        rng = np.random.RandomState(7)
        boxes = [rng.normal(0, 3, (1, 64, h, w)).astype(np.float32) for h, w in GRIDS]
        classes = [rng.normal(-5, 2.5, (1, 80, h, w)).astype(np.float32) for h, w in GRIDS]
        rows = []
        for level, (h, w) in enumerate(GRIDS):
            stride = 64 // h
            for gy in range(h):
                for gx in range(w):
                    d = []
                    for side in range(4):
                        logits = boxes[level][0, side * 16:(side + 1) * 16, gy, gx].astype(np.float64)
                        p = np.exp(logits - logits.max())
                        d.append(float((p / p.sum() * np.arange(16)).sum()))
                    x1, y1 = (gx + 0.5 - d[0]) * stride, (gy + 0.5 - d[1]) * stride
                    x2, y2 = (gx + 0.5 + d[2]) * stride, (gy + 0.5 + d[3]) * stride
                    scores = 1 / (1 + np.exp(-classes[level][0, :, gy, gx].astype(np.float64)))
                    rows.append(((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, dict(enumerate(scores))))
        full = head(rows)
        want = yolo.decode(full, conf=0.3, iou=0.5)
        got = yolo.decode_split([t for pair in zip(boxes, classes) for t in pair], SIZE, conf=0.3, iou=0.5)
        self.assertGreater(len(want), 2)  # a meaningful number of detections to compare
        self.assertEqual([c for c, _, _ in got], [c for c, _, _ in want])
        for (_, gs, gb), (_, ws, wb) in zip(got, want):
            self.assertAlmostEqual(gs, ws, places=4)
            for g, w in zip(gb, wb):
                self.assertAlmostEqual(g, w, places=2)


class FakeRknn(object):
    """Stands in for RKNNLite: remembers the picture it was given and 'finds' one cat in the middle."""

    def __init__(self):
        self.seen = []
        self.released = False

    def inference(self, inputs):
        self.seen.append(inputs[0])
        # network input 64 high, 96 wide: level 1 (stride 16) cell (y 2, x 3) is the centre cell
        return split_levels([(1, 2, 3, (1, 1, 2, 1), {yolo.CAT: 3.0})])

    def release(self):
        self.released = True


@unittest.skipIf(np is None, "numpy not installed")
class RknnYoloTest(unittest.TestCase):
    def make(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV not installed")
        return yolo.RknnYolo.around(FakeRknn(), SIZE, conf=0.4, iou=0.5)

    def test_a_cat_comes_back_in_frame_coordinates(self):
        det = self.make()
        (name, score, box), = det.detect(np.zeros((480, 640, 3), np.uint8))   # same 4:3-ish shape: 64x96 is 2:3
        self.assertEqual(name, "cat")
        # frame 640x480 in a 96x64 input: scale 0.1333, picture 85x64, 5 px padding left and right
        want = ((3.5 - 1) * 16 - 5, (2.5 - 1) * 16, (3.5 + 2) * 16 - 5, (2.5 + 1) * 16)
        for got, w, size in zip(box, want, (85.0, 64.0, 85.0, 64.0)):
            self.assertAlmostEqual(got, min(1.0, max(0.0, w / size)), places=2)

    def test_the_network_gets_the_picture_as_uint8_rgb(self):
        det = self.make()
        frame = np.zeros((64, 96, 3), np.uint8)
        frame[:, :] = (10, 20, 200)                       # BGR: a red-ish picture
        det.detect(frame)
        sent, = det.rknn.seen
        self.assertEqual((sent.dtype, sent.shape), (np.uint8, (1, 64, 96, 3)))   # NHWC
        self.assertEqual(tuple(sent[0, 0, 0]), (200, 20, 10))  # R, G, B

    def test_close_releases_the_npu(self):
        det = self.make()
        det.close()
        self.assertTrue(det.rknn.released)


@unittest.skipIf(np is None, "numpy not installed")
class ReadMetaTest(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.dir = tempfile.mkdtemp()

    def tearDown(self):
        import shutil
        shutil.rmtree(self.dir, ignore_errors=True)

    def path(self, name):
        import os
        return os.path.join(self.dir, name)

    def test_the_file_next_to_the_model_wins(self):
        import json
        with open(self.path("m_384x512.rknn.json"), "w") as f:
            json.dump({"input": [1, 3, 480, 640], "reg_max": 16}, f)
        self.assertEqual(yolo.read_meta(self.path("m_384x512.rknn"))["input"], [1, 3, 480, 640])

    def test_without_it_the_size_in_the_name_is_used(self):
        self.assertEqual(yolo.read_meta(self.path("yolov8n_768x1024.int8.rknn"))["input"], [1, 3, 768, 1024])

    def test_no_size_anywhere_is_an_error(self):
        with self.assertRaises(RuntimeError):
            yolo.read_meta(self.path("model.rknn"))


@unittest.skipIf(np is None, "numpy not installed")
class LetterboxTest(unittest.TestCase):
    def test_same_aspect_needs_no_padding(self):
        self.assertEqual(yolo.letterbox_params(640, 480, 512, 384), (0.8, 512, 384, 0, 0))

    def test_wide_frame_is_padded_top_and_bottom(self):
        scale, nw, nh, dx, dy = yolo.letterbox_params(1280, 720, 512, 384)
        self.assertAlmostEqual(scale, 0.4)
        self.assertEqual((nw, nh, dx, dy), (512, 288, 0, 48))

    def test_box_maps_back_to_normalized_frame_coordinates(self):
        # 1280x720 frame in a 512x384 input: the image occupies y = 48 .. 336
        scale, _, _, dx, dy = yolo.letterbox_params(1280, 720, 512, 384)
        box = yolo.to_frame((256 - 51.2, 192 - 28.8, 256 + 51.2, 192 + 28.8), 1280, 720, scale, dx, dy)
        for got, want in zip(box, (0.4, 0.4, 0.6, 0.6)):
            self.assertAlmostEqual(got, want, places=5)

    def test_boxes_are_clipped_to_the_frame(self):
        self.assertEqual(yolo.to_frame((-10, -10, 600, 500), 640, 480, 0.8, 0, 0), (0.0, 0.0, 1.0, 1.0))


@unittest.skipIf(np is None, "numpy not installed")
class WindowTest(unittest.TestCase):
    def test_pixel_window_cuts_whole_pixels_and_reports_what_it_cut(self):
        (x0, y0, x1, y1), real = yolo.pixel_window((0.25, 0.25, 0.75, 0.75), 640, 480)
        self.assertEqual((x0, y0, x1, y1), (160, 120, 480, 360))
        self.assertEqual(real, (0.25, 0.25, 0.75, 0.75))
        _, real = yolo.pixel_window((0.1234, 0.1, 0.5, 0.5), 640, 480)  # 78.98 px -> 79 px
        self.assertAlmostEqual(real[0], 79 / 640.0)

    def test_pixel_window_is_clipped_and_tiny_ones_are_refused(self):
        (x0, y0, x1, y1), _ = yolo.pixel_window((-0.2, 0.5, 1.3, 1.2), 640, 480)
        self.assertEqual((x0, y0, x1, y1), (0, 240, 640, 480))
        self.assertIsNone(yolo.pixel_window((0.5, 0.5, 0.51, 0.9), 640, 480))

    def test_boxes_in_a_window_map_back_to_the_whole_picture(self):
        got = yolo.from_window((0.5, 0.5, 1.0, 1.0), (0.25, 0.25, 0.75, 0.75))
        for g, w in zip(got, (0.5, 0.5, 0.75, 0.75)):
            self.assertAlmostEqual(g, w)


@unittest.skipIf(np is None, "numpy not installed")
class LoggerTest(unittest.TestCase):
    def setUp(self):
        del yolo._LOGGER[:]

    def tearDown(self):
        del yolo._LOGGER[:]

    def test_every_engine_in_the_process_gets_the_same_logger(self):
        made = []

        class FakeTrt(object):
            class Logger(object):
                WARNING = 1

                def __init__(self, level):
                    made.append(self)
        first, second = yolo.trt_logger(FakeTrt), yolo.trt_logger(FakeTrt)
        self.assertIs(first, second)
        self.assertEqual(len(made), 1)


class FakeContext(object):
    """Stands in for the TensorRT execution context: 'finds' one cat in the middle of the input."""

    def __init__(self, det):
        self.det = det

    def execute_v2(self, bindings):
        self.det.view_out[:] = 0
        self.det.view_out[0:4, 0] = (256, 192, 100, 80)   # cx, cy, w, h in input pixels
        self.det.view_out[4 + yolo.CAT, 0] = 0.9
        return True


@unittest.skipIf(np is None, "numpy not installed")
class DetectWindowTest(unittest.TestCase):
    def make(self):
        try:
            import cv2
        except ImportError:
            self.skipTest("OpenCV not installed")
        det = yolo.YoloTrt.__new__(yolo.YoloTrt)
        det.cv2, det.conf, det.iou, det.class_ids, det.names = cv2, 0.3, 0.5, [yolo.CAT], yolo.COCO
        det.h, det.w = 384, 512
        det.view_in = np.zeros((3, 384, 512), np.float32)
        det.view_out = np.zeros((84, 8), np.float32)
        det.bindings = []
        det.ctx = FakeContext(det)
        return det

    def test_without_a_window_the_whole_frame_is_used(self):
        det = self.make()
        (name, score, box), = det.detect(np.zeros((960, 1280, 3), np.uint8))
        self.assertEqual(name, "cat")
        for g, w in zip(box, (206 / 512.0, 152 / 384.0, 306 / 512.0, 232 / 384.0)):
            self.assertAlmostEqual(g, w, places=4)

    def test_a_window_is_what_the_network_sees_and_boxes_come_back_in_frame_coordinates(self):
        det = self.make()
        frame = np.zeros((960, 1280, 3), np.uint8)
        frame[240:720, 640:1280] = 200                     # the window (0.5, 0.25, 1.0, 0.75)
        (name, score, box), = det.detect(frame, (0.5, 0.25, 1.0, 0.75))
        self.assertAlmostEqual(float(det.view_in.mean()), 200 / 255.0, places=2)  # nothing else in the input
        want = (0.5 + 206 / 512.0 * 0.5, 0.25 + 152 / 384.0 * 0.5,
                0.5 + 306 / 512.0 * 0.5, 0.25 + 232 / 384.0 * 0.5)
        for g, w in zip(box, want):
            self.assertAlmostEqual(g, w, places=4)

    def test_a_window_that_is_too_small_falls_back_to_the_whole_frame(self):
        det = self.make()
        (name, score, box), = det.detect(np.zeros((960, 1280, 3), np.uint8), (0.5, 0.5, 0.505, 0.505))
        self.assertAlmostEqual(box[0], 206 / 512.0, places=4)


if __name__ == "__main__":
    unittest.main()

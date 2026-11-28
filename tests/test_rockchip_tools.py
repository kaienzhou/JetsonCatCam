"""The parts of tools/convert_rknn.py, tools/rknn_sim.py and tools/make_calib.py that need no Rockchip toolkit."""
import importlib.util
import os
import unittest

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None

TOOLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools")


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(TOOLS, name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Node(object):
    """What head_cuts looks at of an ONNX node."""

    def __init__(self, op_type, name, inputs, outputs):
        self.op_type, self.name, self.input, self.output = op_type, name, inputs, outputs


def yolo_graph():
    """The nodes of a YOLOv8 around its head: backbone, per level two branches ending in a 1x1 convolution
    (box: cv2, class: cv3), then reshape + concat + the decoding."""
    nodes = [Node("Conv", "/model.0/conv/Conv", ["images"], ["f0"]),
             Node("Sigmoid", "/model.0/act/Sigmoid", ["f0"], ["f1"])]
    for level in range(3):
        for kind in (2, 3):
            tag = "cv%d.%d" % (kind, level)
            nodes.append(Node("Conv", "/model.22/%s/%s.1/Conv" % (tag, tag), ["f1"], ["mid_%s" % tag]))
            nodes.append(Node("Conv", "/model.22/%s/%s.2/Conv" % (tag, tag), ["mid_%s" % tag], ["out_%s" % tag]))
            nodes.append(Node("Reshape", "/model.22/Reshape_%s" % tag, ["out_%s" % tag], ["flat_%s" % tag]))
    nodes.append(Node("Concat", "/model.22/Concat", ["flat_cv2.0", "flat_cv3.0"], ["cat"]))
    nodes.append(Node("Softmax", "/model.22/dfl/Softmax", ["cat"], ["output0"]))
    return nodes


class HeadCutsTest(unittest.TestCase):
    def setUp(self):
        self.tool = load("convert_rknn")

    def test_six_cuts_box_then_class_finest_grid_first(self):
        self.assertEqual(self.tool.head_cuts(yolo_graph()),
                         ["out_cv2.0", "out_cv3.0", "out_cv2.1", "out_cv3.1", "out_cv2.2", "out_cv3.2"])

    def test_the_order_of_the_nodes_in_the_file_does_not_matter(self):
        nodes = yolo_graph()
        self.assertEqual(self.tool.head_cuts(list(reversed(nodes))), self.tool.head_cuts(nodes))

    def test_a_convolution_that_something_else_also_uses_is_no_cut(self):
        nodes = yolo_graph()
        nodes.append(Node("Add", "/model.22/Add", ["out_cv2.1", "f1"], ["sum"]))
        self.assertEqual(len(self.tool.head_cuts(nodes)), 5)

    def test_a_graph_without_a_head_has_no_cuts(self):
        self.assertEqual(self.tool.head_cuts(yolo_graph()[:2]), [])


@unittest.skipIf(np is None, "numpy not installed")
class SimSpecTest(unittest.TestCase):
    def setUp(self):
        self.sim = load("rknn_sim")

    def test_plain_files_are_not_simulator_specs(self):
        self.assertIsNone(self.sim.parse_spec("yolov8n_384x512.onnx"))

    def test_fp16_int8_and_hybrid(self):
        self.assertEqual(self.sim.parse_spec("m.onnx@fp16"), ("m.onnx", "fp16", None, None))
        self.assertEqual(self.sim.parse_spec("m.onnx@int8=list.txt"), ("m.onnx", "int8", "list.txt", None))
        self.assertEqual(self.sim.parse_spec("m.onnx@int8hybrid=list.txt"), ("m.onnx", "int8", "list.txt", 0.999))

    def test_int8_needs_its_calibration_list_and_other_modes_do_not_exist(self):
        for bad in ("m.onnx@int8", "m.onnx@fp32", "m.onnx@"):
            with self.assertRaises(SystemExit):
                self.sim.parse_spec(bad)


@unittest.skipUnless(cv2 is not None and np is not None, "needs OpenCV and numpy")
class CalibPicturesTest(unittest.TestCase):
    def setUp(self):
        self.tool = load("make_calib")
        self.img = np.zeros((120, 160, 3), np.uint8)

    def test_a_window_stays_inside_the_picture_and_has_the_asked_shape(self):
        for seed in range(30):
            rng = np.random.RandomState(seed)
            crop = self.tool.window_of(self.img, rng, 4 / 3.0, 2.0)
            self.assertEqual(crop.shape[:2], (60, 80))           # half the width and half the height
            crop = self.tool.window_of(self.img, rng, 2.0, 1.0)   # wider than the picture: the width limits it
            self.assertEqual(crop.shape[:2], (80, 160))

    def test_a_window_around_a_point_contains_it(self):
        img = np.zeros((120, 160, 3), np.uint8)
        img[100, 20] = 255
        for seed in range(30):
            crop = self.tool.window_of(img, np.random.RandomState(seed), 4 / 3.0, 2.5, around=(20, 100))
            self.assertEqual(int(crop.max()), 255)

    def test_letterbox_keeps_the_proportions_and_pads_with_grey(self):
        wide = np.full((50, 100, 3), 255, np.uint8)
        out = self.tool.letterbox(wide, 64, 48)
        self.assertEqual(out.shape, (48, 64, 3))
        self.assertEqual(int(out[0, 0, 0]), 114)               # border
        self.assertEqual(int(out[24, 32, 0]), 255)             # the picture
        same = self.tool.letterbox(np.full((48, 64, 3), 7, np.uint8), 64, 48)
        self.assertEqual(int(same.min()), 7)                   # right shape: no border at all


if __name__ == "__main__":
    unittest.main()

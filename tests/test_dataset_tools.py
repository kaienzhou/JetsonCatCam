"""The tools that make a dataset and judge a model: tools/dataset_tools.py, make_dataset.py, make_demo_dataset.py and
eval_model.py. What they get wrong would not show: a split that leaks, a label that is a few pixels off, a metric that
counts a duplicate twice would only make a model look better or worse than it is."""
import contextlib
import io
import os
import shutil
import sys
import tempfile
import time
import unittest
from unittest import mock

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None

TOOLS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools")
sys.path.insert(0, TOOLS)

try:
    import dataset_tools as dt
    import eval_model
except ImportError:      # numpy is missing (catcam/yolo.py needs it): nothing here can run
    dt = eval_model = None


def setUpModule():
    if dt is None:
        raise unittest.SkipTest("needs numpy")


def stamp(t):
    return time.strftime("%Y%m%d-%H%M%S", time.localtime(t))


def bursts(count, frames=10, every=2.0, apart=900.0, start=1795000000.0):
    """Names like the camera saves them: `count` bursts of `frames` pictures, `apart` seconds between the bursts."""
    return [[stamp(start + k * apart + i * every) for i in range(frames)] for k in range(count)]


class TempDir(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def path(self, *parts):
        return os.path.join(self.tmp, *parts)


class LabelFilesTest(TempDir):
    def test_what_is_written_is_read_back(self):
        boxes = [(15, 0.5, 0.25, 0.2, 0.1), (15, 0.9, 0.9, 0.05, 0.05)]
        dt.write_labels(self.path("a.txt"), boxes)
        back = dt.read_labels(self.path("a.txt"))
        self.assertEqual(len(back), 2)
        for a, b in zip(boxes, back):
            self.assertEqual(a[0], b[0])
            for x, y in zip(a[1:], b[1:]):
                self.assertAlmostEqual(x, y, places=5)

    def test_a_missing_or_empty_file_is_a_picture_without_a_cat(self):
        self.assertEqual(dt.read_labels(self.path("nothing.txt")), [])
        open(self.path("empty.txt"), "w").close()
        self.assertEqual(dt.read_labels(self.path("empty.txt")), [])

    def test_a_sixth_number_the_confidence_of_a_prediction_is_dropped(self):
        with open(self.path("p.txt"), "w") as f:
            f.write("15 0.5 0.5 0.2 0.2 0.87\n\n")
        self.assertEqual(dt.read_labels(self.path("p.txt")), [(15, 0.5, 0.5, 0.2, 0.2)])

    def test_wrong_lines_say_where_they_are(self):
        for line in ("15 0.5 0.5 0.2", "x 0.5 0.5 0.2 0.2", "15 1.5 0.5 0.2 0.2", "15 0.5 0.5 0 0.2", "99 0.5 0.5 0.2 0.2"):
            with open(self.path("bad.txt"), "w") as f:
                f.write("15 0.5 0.5 0.2 0.2\n" + line + "\n")
            with self.assertRaises(ValueError) as caught:
                dt.read_labels(self.path("bad.txt"))
            self.assertIn("bad.txt:2", str(caught.exception))

    def test_centre_form_and_corner_form_are_the_same_box(self):
        box = dt.from_xyxy(15, (0.2, 0.3, 0.6, 0.5))
        self.assertEqual(box[0], 15)
        self.assertAlmostEqual(box[1], 0.4)
        self.assertAlmostEqual(box[3], 0.4)
        for a, b in zip(dt.to_xyxy(box), (0.2, 0.3, 0.6, 0.5)):
            self.assertAlmostEqual(a, b)

    def test_a_box_that_sticks_out_is_cut_at_the_picture(self):
        self.assertEqual(dt.from_xyxy(15, (-0.1, 0.0, 0.5, 1.2))[1:], (0.25, 0.5, 0.5, 1.0))

    def test_size_buckets(self):
        self.assertEqual([dt.size_bucket(w) for w in (0.01, 0.05, 0.09, 0.1, 0.19, 0.2, 0.9)], [0, 1, 1, 2, 2, 3, 3])
        self.assertEqual(len(dt.SIZE_LABELS), len(dt.SIZE_EDGES) + 1)


class SplitTest(unittest.TestCase):
    def test_names_the_camera_makes_have_a_time(self):
        t = dt.moment("20261122-121838")
        self.assertEqual(time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t)), "2026-11-22 12:18:38")
        self.assertEqual(dt.moment("20261122-121838-3"), t)
        self.assertIsNone(dt.moment("IMG_0001"))
        self.assertIsNone(dt.moment("demo_val_0001"))

    def test_a_burst_is_one_group_and_a_quiet_gap_ends_it(self):
        names = [n for burst in bursts(3) for n in burst]
        found = dt.groups(names, 120)
        self.assertEqual(sorted(len(v) for v in found.values()), [10, 10, 10])

    def test_a_burst_is_never_cut_in_two_whatever_the_clock(self):
        # a window of fixed length would cut some of these in the middle
        for start in range(1795000000, 1795000000 + 120, 7):
            names = [n for burst in bursts(4, frames=12, every=5.0, start=float(start)) for n in burst]
            train, val = dt.split(names, 0.25, 120, seed=3)
            for burst in (names[i:i + 12] for i in range(0, len(names), 12)):
                sides = set(n in val for n in burst)
                self.assertEqual(len(sides), 1, "the burst %s was split" % burst[0])

    def test_both_sides_get_pictures_and_nothing_gets_lost(self):
        names = [n for burst in bursts(10) for n in burst]
        train, val = dt.split(names, 0.2, 120, seed=1)
        self.assertEqual(sorted(train + val), sorted(names))
        self.assertTrue(set(train).isdisjoint(val))
        self.assertTrue(train and val)
        self.assertTrue(10 <= len(val) <= 40, len(val))

    def test_the_same_seed_gives_the_same_split(self):
        names = [n for burst in bursts(10) for n in burst]
        self.assertEqual(dt.split(names, 0.3, 120, seed=5), dt.split(names, 0.3, 120, seed=5))

    def test_nothing_to_validate_with(self):
        names = [n for burst in bursts(1) for n in burst]
        self.assertEqual(dt.split(names, 0.2, 120), (names, []))      # one single group: it stays for training
        self.assertEqual(dt.split(names, 0.0, 120), (names, []))
        self.assertEqual(dt.split([], 0.2, 120), ([], []))

    def test_names_without_a_time_are_each_their_own_group(self):
        names = ["IMG_%03d" % i for i in range(40)]
        train, val = dt.split(names, 0.25, 120, seed=2)
        self.assertEqual(len(train) + len(val), 40)
        self.assertTrue(5 <= len(val) <= 20, len(val))

    def test_the_newest_pictures_can_be_the_test(self):
        names = [n for burst in bursts(5) for n in burst] + ["IMG_1"]
        after = dt.moment(bursts(5)[3][0])
        train, val = dt.split(names, 0.2, 120, after=after)
        self.assertEqual(val, [n for burst in bursts(5)[3:] for n in burst])
        self.assertIn("IMG_1", train)       # no time known: not used as a test of the future


class DataYamlTest(unittest.TestCase):
    def test_cat_is_class_15_and_there_are_80_classes(self):
        text = dt.data_yaml()
        self.assertIn("\n  15: cat\n", text)
        self.assertEqual(sum(1 for line in text.splitlines() if line.startswith("  ") and ": " in line), 80)
        self.assertIn("train: images/train\n", text)
        self.assertNotIn("path:", text)

    def test_a_yaml_parser_reads_it(self):
        try:
            import yaml
        except ImportError:
            self.skipTest("no PyYAML")
        data = yaml.safe_load(dt.data_yaml())
        self.assertEqual(data["names"][15], "cat")
        self.assertEqual(len(data["names"]), 80)
        self.assertEqual(data["names"][62], "tv")
        self.assertTrue(all(isinstance(v, str) for v in data["names"].values()))


@unittest.skipUnless(cv2 is not None and np is not None, "needs OpenCV and numpy")
class MakeDatasetTest(TempDir):
    def setUp(self):
        TempDir.setUp(self)
        import make_dataset
        self.tool = make_dataset
        self.pics = self.path("raw")
        os.makedirs(self.pics)
        self.names = [n for burst in bursts(6, frames=4, every=1.0) for n in burst]
        for i, name in enumerate(self.names):
            cv2.imwrite(os.path.join(self.pics, name + ".jpg"), np.zeros((24, 32, 3), np.uint8))
            if i != 3:  # the fourth picture has no label file at all
                with open(os.path.join(self.pics, name + ".txt"), "w") as f:
                    f.write("15 0.5 0.5 0.3 0.3 0.9\n" if i % 2 == 0 else "")

    def make(self, *extra):
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["make_dataset.py", self.pics, "--out", self.path("ds")] + list(extra)):
            with contextlib.redirect_stdout(out):
                self.tool.main()
        return out.getvalue()

    def test_makes_the_folders_ultralytics_reads(self):
        text = self.make("--val", "0.34")
        ds = self.path("ds")
        for part in ("images/train", "images/val", "labels/train", "labels/val"):
            self.assertTrue(os.path.isdir(os.path.join(ds, part)), part)
        self.assertTrue(os.path.isfile(os.path.join(ds, "data.yaml")))
        for split in ("train", "val"):
            pictures = sorted(os.path.splitext(n)[0] for n in os.listdir(os.path.join(ds, "images", split)))
            labels = sorted(os.path.splitext(n)[0] for n in os.listdir(os.path.join(ds, "labels", split)))
            self.assertEqual(pictures, labels)      # a label file for every picture, empty ones too
        self.assertIn("have no label file", text)
        self.assertIn("yolo detect train", text)

    def test_the_labels_come_out_clean_with_five_numbers(self):
        self.make()
        first = sorted(os.listdir(os.path.join(self.path("ds"), "labels", "train")))
        for name in first:
            with open(os.path.join(self.path("ds"), "labels", "train", name)) as f:
                for line in f.read().splitlines():
                    self.assertEqual(len(line.split()), 5)

    def test_the_bursts_stay_on_one_side(self):
        self.make("--val", "0.34", "--group-seconds", "60")
        train = set(os.path.splitext(n)[0] for n in os.listdir(os.path.join(self.path("ds"), "images", "train")))
        for k in range(6):
            burst = self.names[k * 4:k * 4 + 4]
            self.assertEqual(len(set(n in train for n in burst)), 1)

    def test_pictures_without_a_label_file_can_be_left_out(self):
        text = self.make("--skip-unlabeled")
        total = sum(len(os.listdir(os.path.join(self.path("ds"), "images", s))) for s in ("train", "val"))
        self.assertEqual(total, len(self.names) - 1)
        self.assertIn("left out", text)

    def test_the_newest_are_the_test(self):
        self.make("--val-after", self.names[16])
        val = sorted(os.path.splitext(n)[0] for n in os.listdir(os.path.join(self.path("ds"), "images", "val")))
        self.assertEqual(val, sorted(self.names[16:]))

    def test_an_existing_output_is_not_touched_without_force_and_not_a_stranger_even_with_it(self):
        self.make()
        with self.assertRaises(SystemExit):
            self.make()
        self.make("--force")                                   # ours: replaced
        stranger = self.path("mine")
        os.makedirs(stranger)
        open(os.path.join(stranger, "precious.txt"), "w").close()
        with mock.patch.object(sys, "argv", ["x", self.pics, "--out", stranger, "--force"]):
            with self.assertRaises(SystemExit):
                self.tool.main()
        self.assertTrue(os.path.exists(os.path.join(stranger, "precious.txt")))

    def test_two_pictures_with_one_name_are_refused(self):
        other = self.path("more")
        os.makedirs(other)
        shutil.copyfile(os.path.join(self.pics, self.names[0] + ".jpg"), os.path.join(other, self.names[0] + ".jpg"))
        with mock.patch.object(sys, "argv", ["x", self.pics, other, "--out", self.path("ds2")]):
            with self.assertRaises(SystemExit) as caught:
                self.tool.main()
        self.assertIn(self.names[0], str(caught.exception))

    def test_a_labelling_tool_that_numbers_cat_as_0(self):
        for name in self.names:                                      # the tool's own class list: 0 = cat, 1 = something else
            with open(os.path.join(self.pics, name + ".txt"), "w") as f:
                f.write("0 0.5 0.5 0.3 0.3\n1 0.2 0.2 0.1 0.1\n")
        text = self.make()                                           # taken as COCO: 0 is a person, and not one cat
        self.assertIn("person", text)
        self.assertIn("--cat-is 0", text)
        text = self.make("--force", "--cat-is", "0")
        self.assertNotIn("person", text)
        with open(os.path.join(self.path("ds"), "labels", "train", sorted(os.listdir(
                os.path.join(self.path("ds"), "labels", "train")))[0])) as f:
            self.assertEqual([line.split()[0] for line in f.read().splitlines()], ["15"])     # cat; the class 1 box is gone

    def test_a_bad_label_file_is_named(self):
        with open(os.path.join(self.pics, self.names[1] + ".txt"), "w") as f:
            f.write("15 0.5 0.5\n")
        with mock.patch.object(sys, "argv", ["x", self.pics, "--out", self.path("ds3")]):
            with self.assertRaises(SystemExit) as caught:
                self.tool.main()
        self.assertIn(self.names[1] + ".txt:1", str(caught.exception))


@unittest.skipUnless(cv2 is not None and np is not None, "needs OpenCV and numpy")
class DemoDatasetTest(TempDir):
    def setUp(self):
        TempDir.setUp(self)
        import make_demo_dataset
        import range_test
        self.tool, self.range_test = make_demo_dataset, range_test

    def test_the_label_is_where_the_cat_was_pasted(self):
        room = np.zeros((300, 400, 3), np.uint8)
        crop = np.full((40, 80, 3), 255, np.uint8)
        for fraction, place in ((0.10, (0.5, 0.5)), (0.25, (0.2, 0.8)), (0.05, (0.95, 0.95)), (0.30, (0.0, 0.0))):
            out, centre = self.range_test.paste(room, crop, fraction, place)
            l, t, r, b = self.tool.box_of(centre, self.tool.pasted_size(400, crop.shape, fraction))
            lit = np.nonzero(out[:, :, 0] > 128)
            self.assertGreaterEqual(lit[1].min(), l)
            self.assertLessEqual(lit[1].max(), r - 1)
            self.assertGreaterEqual(lit[0].min(), t)
            self.assertLessEqual(lit[0].max(), b - 1)
            self.assertGreater((lit[1].max() - lit[1].min() + 1) / float(r - l), 0.7)    # the soft edge is a thin rim
            self.assertGreater((lit[0].max() - lit[0].min() + 1) / float(b - t), 0.7)

    def test_pictures_and_labels(self):
        room = np.full((300, 400, 3), 90, np.uint8)
        crops = [np.full((40, 80, 3), 200, np.uint8)]
        counts = set()
        for seed in range(100):
            rng = np.random.RandomState(seed)
            picture, labels = self.tool.make_picture(room, crops, rng)
            self.assertEqual(picture.shape, room.shape)
            self.assertLessEqual(len(labels), 2)
            counts.add(len(labels))
            for cls, cx, cy, w, h in labels:
                self.assertEqual(cls, dt.CAT)
                self.assertTrue(0 < w <= self.tool.LARGEST + 0.02 and 0 < h <= 1 and 0 <= cx <= 1 and 0 <= cy <= 1)
                self.assertGreaterEqual(cx - w / 2, -1e-6)
                self.assertLessEqual(cx + w / 2, 1 + 1e-6)
        self.assertEqual(counts, set([0, 1, 2]))                      # all three cases turn up

    def test_the_same_seed_makes_the_same_picture(self):
        room = np.full((300, 400, 3), 90, np.uint8)
        crops = [np.full((40, 80, 3), 200, np.uint8)]
        a = self.tool.make_picture(room, crops, np.random.RandomState(4))
        b = self.tool.make_picture(room, crops, np.random.RandomState(4))
        self.assertTrue(np.array_equal(a[0], b[0]))
        self.assertEqual(a[1], b[1])

    def make(self, name, *extra):
        rooms, cats = [], []
        for i in range(3):
            cv2.imwrite(self.path("room%d.jpg" % i), np.full((90, 120, 3), 60 + 40 * i, np.uint8))
            rooms.append(self.path("room%d.jpg" % i))
            cv2.imwrite(self.path("cat%d.jpg" % i), np.full((50, 70, 3), 255 - 60 * i, np.uint8))
            cats.append(self.path("cat%d.jpg" % i))
        argv = ["x", "--rooms"] + rooms + ["--cats"] + cats + ["--out", self.path(name), "--train", "8", "--val", "5",
                                                                "--size", "160x120"] + list(extra)
        out = io.StringIO()
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(out):
            self.tool.main()
        return out.getvalue()

    def test_a_whole_dataset_validated_with_a_cat_it_has_not_seen_in_the_rooms_it_has(self):
        text = self.make("demo")
        demo = self.path("demo")
        self.assertEqual(len(os.listdir(os.path.join(demo, "images", "train"))), 8)
        self.assertEqual(len(os.listdir(os.path.join(demo, "labels", "val"))), 5)
        self.assertTrue(os.path.isfile(os.path.join(demo, "data.yaml")))
        self.assertIn("train cats from 2 photos in 3 rooms; validation cats from 1 photos in 3 rooms", text)
        picture = cv2.imread(os.path.join(demo, "images", "val", "demo_val_0000.jpg"))
        self.assertEqual(picture.shape[:2], (120, 160))

    def test_the_hard_test_keeps_a_room_back_too(self):
        text = self.make("hard", "--holdout-rooms", "1")
        self.assertIn("train cats from 2 photos in 2 rooms; validation cats from 1 photos in 1 rooms", text)

    def test_nothing_can_be_kept_back_from_one_cat(self):
        os.makedirs(self.path("one"))
        cv2.imwrite(self.path("one", "room.jpg"), np.full((90, 120, 3), 90, np.uint8))
        cv2.imwrite(self.path("one", "cat.jpg"), np.full((50, 70, 3), 200, np.uint8))
        argv = ["x", "--rooms", self.path("one", "room.jpg"), "--cats", self.path("one", "cat.jpg"), "--out",
                self.path("single"), "--train", "3", "--val", "2", "--size", "160x120"]
        out = io.StringIO()
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(out):
            self.tool.main()
        self.assertIn("none can be kept back", out.getvalue())
        self.assertIn("validation cats from 1 photos in 1 rooms", out.getvalue())


@unittest.skipUnless(cv2 is not None and np is not None, "needs OpenCV and numpy")
class LabelSheetTest(unittest.TestCase):
    def setUp(self):
        import label_sheet
        self.tool = label_sheet

    def test_the_labels_are_found_beside_the_pictures_folder(self):
        join = os.path.join
        self.assertEqual(self.tool.label_dir_for(join("data", "images", "val")), join("data", "labels", "val"))
        self.assertEqual(self.tool.label_dir_for(join("data", "images")), join("data", "labels"))
        self.assertEqual(self.tool.label_dir_for("raw"), "raw")

    def test_boxes_are_drawn_on_the_picture_not_on_the_black_bars_around_it(self):
        picture = np.zeros((30, 40, 3), np.uint8)                       # 4:3 picture
        tile = self.tool.tile_of(picture, (100, 100), [(0.25, 0.25, 0.75, 0.75)], [(0.9, (0.0, 0.0, 0.5, 0.5))], "x.jpg")
        self.assertEqual(tile.shape, (100, 100, 3))
        green = np.nonzero((tile[:, :, 1] > 200) & (tile[:, :, 0] < 50) & (tile[:, :, 2] < 50))
        self.assertTrue(len(green[0]) > 20)
        top, bottom = (100 - 75) // 2, (100 - 75) // 2 + 75               # a 100 x 75 picture in the middle
        self.assertGreaterEqual(green[0].min(), top)
        self.assertLess(green[0].max(), bottom)
        yellow = (tile[:, :, 0] < 50) & (tile[:, :, 1] > 200) & (tile[:, :, 2] > 200)
        self.assertTrue(yellow.any())

    def test_the_sheet_is_a_grid_and_fills_up_the_last_row(self):
        tiles = [np.full((30, 40, 3), i, np.uint8) for i in range(5)]
        sheet = self.tool.sheet_of(tiles, 2)
        self.assertEqual(sheet.shape, (90, 80, 3))
        self.assertEqual(int(sheet[0, 0, 0]), 0)
        self.assertEqual(int(sheet[0, 40, 0]), 1)
        self.assertEqual(int(sheet[60, 0, 0]), 4)
        self.assertEqual(int(sheet[60, 40, 0]), 0)


class FakeDetector(object):
    """Reports what it was told for each 'picture' (here just a name)."""

    def __init__(self, table):
        self.table = table

    def detect(self, picture):
        return self.table.get(picture, [])


class EvalTest(TempDir):
    def test_overlap(self):
        self.assertAlmostEqual(eval_model.iou((0, 0, 1, 1), (0, 0, 1, 1)), 1.0)
        self.assertAlmostEqual(eval_model.iou((0, 0, 1, 1), (2, 2, 3, 3)), 0.0)
        self.assertAlmostEqual(eval_model.iou((0, 0, 2, 1), (1, 0, 3, 1)), 1.0 / 3.0)

    def test_one_report_finds_one_cat_the_second_on_the_same_cat_is_a_false_alarm(self):
        gts = [(0.1, 0.1, 0.3, 0.3)]
        preds = [(0.9, (0.1, 0.1, 0.3, 0.3)), (0.8, (0.11, 0.1, 0.3, 0.3))]
        flags, used = eval_model.match(preds, gts, 0.3, 0.5)
        self.assertEqual(flags, [True, False])
        self.assertEqual(used, set([0]))

    def test_reports_under_the_confidence_do_not_count(self):
        flags, used = eval_model.match([(0.2, (0.1, 0.1, 0.3, 0.3))], [(0.1, 0.1, 0.3, 0.3)], 0.3, 0.5)
        self.assertEqual((flags, used), ([], set()))

    def test_found_missed_false_and_the_size_of_what_was_missed(self):
        small, big = (0.10, 0.10, 0.14, 0.14), (0.40, 0.30, 0.80, 0.90)    # 4% and 40% of the picture wide
        results = [("a", [small, big], [(0.9, big), (0.6, (0.9, 0.9, 0.95, 0.95))]),   # finds the big one, one false alarm
                   ("b", [], [(0.7, (0.1, 0.1, 0.2, 0.2))]),                          # nothing there, one false alarm
                   ("c", [small], [])]                                                  # misses the small one
        s = eval_model.stats(results, 0.3, 0.5)
        self.assertEqual((s["found"], s["missed"], s["false"]), (1, 2, 2))
        self.assertEqual(s["buckets"][0], [0, 2])       # of the two small cats none was found
        self.assertEqual(s["buckets"][3], [1, 1])       # the big one was
        self.assertEqual(sorted(e[0] for e in s["errors"]), ["a", "b", "c"])

    def test_average_precision_of_a_perfect_and_a_hopeless_and_a_half_right_detector(self):
        box = (0.1, 0.1, 0.3, 0.3)
        perfect = [("a", [box], [(0.9, box)]), ("b", [box], [(0.8, box)])]
        self.assertAlmostEqual(eval_model.average_precision(perfect, 0.5, 0.05), 1.0)
        hopeless = [("a", [box], [(0.9, (0.6, 0.6, 0.8, 0.8))])]
        self.assertAlmostEqual(eval_model.average_precision(hopeless, 0.5, 0.05), 0.0)
        # a sure false alarm ranked above the one right report: precision is 1/2 where the recall gets to 1
        half = [("a", [box], [(0.9, (0.6, 0.6, 0.8, 0.8)), (0.5, box)])]
        self.assertAlmostEqual(eval_model.average_precision(half, 0.5, 0.05), 0.5)
        self.assertIsNone(eval_model.average_precision([("a", [], [(0.9, box)])], 0.5, 0.05))

    def test_the_detector_is_asked_about_cats_only(self):
        box = (0.1, 0.1, 0.3, 0.3)
        det = FakeDetector({"p": [("dog", 0.99, box), ("cat", 0.4, box), ("cat", 0.7, (0.5, 0.5, 0.6, 0.6))]})
        out = eval_model.run(det, [("p", [box])], read=lambda path: path)
        self.assertEqual([round(s, 1) for s, _ in out[0][2]], [0.7, 0.4])

    def test_loading_a_dataset_reads_only_the_cats(self):
        for kind in ("images", "labels"):
            os.makedirs(self.path("ds", kind, "val"))
        for name, text in (("a", "15 0.5 0.5 0.2 0.2\n16 0.1 0.1 0.1 0.1\n"), ("b", "")):
            open(self.path("ds", "images", "val", name + ".jpg"), "w").close()
            with open(self.path("ds", "labels", "val", name + ".txt"), "w") as f:
                f.write(text)
        items = eval_model.load(self.path("ds"), "val")
        self.assertEqual([os.path.basename(p) for p, _ in items], ["a.jpg", "b.jpg"])
        self.assertEqual([len(g) for _, g in items], [1, 0])
        for a, b in zip(items[0][1][0], (0.4, 0.4, 0.6, 0.6)):
            self.assertAlmostEqual(a, b)

    def test_the_report_names_the_models_and_the_worst_pictures(self):
        box = (0.1, 0.1, 0.3, 0.3)
        items = [("a", [box]), ("b", [])]
        good = eval_model.run(FakeDetector({"a": [("cat", 0.9, box)]}), items, lambda p: p)
        bad = eval_model.run(FakeDetector({"b": [("cat", 0.9, box)]}), items, lambda p: p)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            eval_model.report(items, [("old", bad), ("new", good)], [0.3], 0.5, 3)
        text = out.getvalue()
        self.assertIn("2 pictures (1 without a cat), 1 cats", text)
        self.assertIn("AP50", text)
        self.assertIn("new", text)
        self.assertIn("recall by the width", text)
        self.assertNotIn("the pictures new gets most wrong", text)       # the new one is faultless

    def test_names_of_models(self):
        self.assertEqual(eval_model.label_of("models/cat1_768x1024.fp16.engine"), "cat1_768x1024")
        self.assertEqual(eval_model.label_of("/x/yolov8n_384x512.onnx"), "yolov8n_384x512")


if __name__ == "__main__":
    unittest.main()

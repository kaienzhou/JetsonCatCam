"""Small helpers for the pictures a detector is trained and tested with. Used by tools/make_dataset.py,
tools/make_demo_dataset.py and tools/eval_model.py.

- YOLO label files: one line per object, "class cx cy w h", all four numbers between 0 and 1 and relative to the
  picture. A picture without objects has an empty file (or none): it teaches the network what is not a cat.
- A train / validation split that keeps the pictures of one moment together. A burst of 40 pictures half a second
  apart is practically one picture: if some of them were used for training and the others for the test, the test would
  only show whether the network remembers them.
- The data.yaml that the training of ultralytics reads.

Standard library only (and catcam.yolo for the class names).
"""
import os
import random
import re
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from catcam.yolo import CAT, COCO  # noqa: E402

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp")
# the names of the pictures the camera saves (catcam/samples.py): 20261122-121838.jpg, 20261122-121838-1.jpg
SAMPLE_NAME = re.compile(r"^(\d{8})-(\d{6})(?:-\d+)?$")
# how wide a cat is in the picture, as a share of the picture's width: where the buckets of a report end
SIZE_EDGES = (0.05, 0.10, 0.20)
SIZE_LABELS = ("<5%", "5-10%", "10-20%", ">=20%")


def image_files(*places):
    """The pictures in these folders (not below them) and the picture files among them, sorted by path."""
    found = []
    for place in places:
        if os.path.isdir(place):
            found += [os.path.join(place, n) for n in sorted(os.listdir(place))
                      if n.lower().endswith(IMAGE_EXT)]
        elif os.path.isfile(place) and place.lower().endswith(IMAGE_EXT):
            found.append(place)
        else:
            raise ValueError("%s is not a folder or a picture" % place)
    return found


def moment(stem):
    """Seconds since 1970 of a picture named like the ones the camera saves, or None for any other name."""
    found = SAMPLE_NAME.match(stem)
    if not found:
        return None
    return time.mktime(time.strptime(found.group(1) + found.group(2), "%Y%m%d%H%M%S"))


def groups(stems, seconds):
    """{group: [stems]}: pictures are one group while no more than `seconds` pass between one and the next (a burst,
    or a cat that sleeps in the same place for an hour and is photographed every 20 seconds). A name that is not a
    timestamp is a group of its own: all that is known about it is that it is a file."""
    out = {}
    timed = sorted((moment(s), s) for s in stems if moment(s) is not None)
    last, key = None, 0
    for t, stem in timed:
        if last is None or t - last > seconds:
            key += 1
        out.setdefault(("t", key), []).append(stem)
        last = t
    for stem in stems:
        if moment(stem) is None:
            out[("n", stem)] = [stem]
    return out


def split(stems, fraction, seconds=120, seed=1, after=None):
    """-> (train stems, validation stems), each in the order given.

    after: a time (seconds since 1970); the pictures from then on are the validation set (needs timestamp names,
    the rest are all training). Otherwise whole groups go to validation in random order until it has
    `fraction` of the pictures (the share is therefore not exact when the groups are big).
    """
    stems = list(stems)
    if after is not None:
        val = [s for s in stems if (moment(s) or 0) >= after]
        keep = set(val)
        return [s for s in stems if s not in keep], val
    if fraction <= 0 or len(stems) < 2:
        return stems, []
    pool = sorted(groups(stems, seconds).items())
    random.Random(seed).shuffle(pool)
    target = fraction * len(stems)
    val = set()
    for key, members in pool:
        if len(val) >= target or (len(pool) == 1):
            break
        if len(val) + len(members) > 2 * target and val:  # one more big group would make it far too big
            continue
        val.update(members)
    if not val and len(pool) > 1:
        val.update(pool[0][1])
    return [s for s in stems if s not in val], [s for s in stems if s in val]


def parse_label_line(line, where="label", max_class=None):
    """'15 0.5 0.5 0.2 0.3' (an optional sixth number, the confidence, is dropped) -> (15, 0.5, 0.5, 0.2, 0.3).
    The class has to be one of the 80 of COCO unless max_class says how many classes there may be."""
    parts = line.split()
    if len(parts) not in (5, 6):
        raise ValueError("%s: want 'class cx cy w h', got %r" % (where, line))
    try:
        cls = int(parts[0])
        cx, cy, w, h = [float(v) for v in parts[1:5]]
    except ValueError:
        raise ValueError("%s: numbers expected in %r" % (where, line))
    limit = len(COCO) if max_class is None else max_class
    if not 0 <= cls < limit:
        raise ValueError("%s: class %d is not one of the %d classes" % (where, cls, limit))
    if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
        raise ValueError("%s: the numbers must be between 0 and 1 (and w, h above 0): %r" % (where, line))
    return cls, cx, cy, w, h


def read_labels(path, max_class=None):
    """[(class, cx, cy, w, h)] of a YOLO label file; a file that is not there counts as 'nothing in this picture'."""
    try:
        with open(path) as f:
            lines = f.read().splitlines()
    except (IOError, OSError):
        return []
    return [parse_label_line(line, "%s:%d" % (path, n), max_class) for n, line in enumerate(lines, 1) if line.strip()]


def write_labels(path, boxes):
    with open(path, "w") as f:
        for cls, cx, cy, w, h in boxes:
            f.write("%d %.6f %.6f %.6f %.6f\n" % (cls, cx, cy, w, h))


def to_xyxy(box):
    """(class, cx, cy, w, h) -> (left, top, right, bottom), still relative to the picture."""
    _, cx, cy, w, h = box
    return cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0


def from_xyxy(cls, box):
    """(left, top, right, bottom) -> (class, cx, cy, w, h), clipped to the picture."""
    l, t, r, b = [min(1.0, max(0.0, v)) for v in box]
    return cls, (l + r) / 2.0, (t + b) / 2.0, r - l, b - t


def size_bucket(width):
    """Index into SIZE_LABELS for a cat that is `width` (0..1) of the picture wide."""
    for i, edge in enumerate(SIZE_EDGES):
        if width < edge:
            return i
    return len(SIZE_EDGES)


def data_yaml(names=COCO, train="images/train", val="images/val"):
    """The text of a data.yaml. No `path:`: ultralytics then takes the folder the file is in, so the dataset can be
    moved. The class list stays that of COCO: the network that comes out has the same 80 outputs as the one that went
    in, and everything that reads it (catcam/yolo.py) keeps working."""
    lines = ["# written by tools/make_dataset.py (or make_demo_dataset.py); paths are relative to this file",
             "train: %s" % train, "val: %s" % val, "names:"]
    lines += ["  %d: %s" % (i, name) for i, name in enumerate(names)]
    return "\n".join(lines) + "\n"


def count(boxes_by_picture, cls=CAT):
    """({bucket label: cats}, pictures without a cat, all cats) over {name: [(class, cx, cy, w, h)]}."""
    buckets = dict((label, 0) for label in SIZE_LABELS)
    empty = total = 0
    for boxes in boxes_by_picture.values():
        cats = [b for b in boxes if b[0] == cls]
        if not cats:
            empty += 1
        for b in cats:
            buckets[SIZE_LABELS[size_bucket(b[3])]] += 1
            total += 1
    return buckets, empty, total

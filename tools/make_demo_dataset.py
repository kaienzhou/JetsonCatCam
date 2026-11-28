"""A practice dataset that needs no camera and no labelling: cats cut out of photos, pasted into pictures of rooms.

    python tools/make_demo_dataset.py --rooms room1.jpg room2.jpg room3.jpg \
        --cats cat1.jpg cat2.jpg cat3.jpg cat4.jpg --detector yolov8n_768x1024.onnx --out demo

Every picture has 0 to 2 cats of random size (from 4% to 30% of the picture wide: mostly small, far away, which is what
the stock network is bad at), random place on the floor half, sometimes smeared like a cat that moves, with random
brightness and colour and the softness and noise of a small lens. The label of each cat is known exactly, because we put
it there: that is the point of synthetic data, and also its weakness (the cats in the pictures are the cats of your
photos, pasted with soft edges: a network can learn the pasting instead of the cats).

The last cat is kept back for the validation pictures (--holdout-cats), so that the validation shows whether the network
learned "a small cat" or only "these cats". A camera that is fixed always looks at the same room, so by default the
validation pictures show the same rooms; --holdout-rooms 1 keeps the last room back as well: a harder test, which
shows what happens to a network that is trained on two rooms and then put in a third.
Writes the same folders as tools/make_dataset.py.
"""
import argparse
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import dataset_tools as dt  # noqa: E402
from range_test import cut_out, degrade, make_detector, motion_blur, paste  # noqa: E402

SMALLEST, LARGEST = 0.04, 0.30      # the width of a cat, as a share of the picture's width
CATS_IN_PICTURE = (0, 1, 2)
CATS_PROBABILITY = (0.15, 0.70, 0.15)    # one picture in seven has no cat at all: that is what teaches "not a cat"


def pasted_size(picture_width, crop_shape, fraction):
    """(width, height) in pixels of a crop pasted by range_test.paste: the same arithmetic, so that the label is right."""
    cw = max(8, int(round(picture_width * fraction)))
    ch = max(8, int(round(crop_shape[0] * cw / float(crop_shape[1]))))
    return cw, ch


def box_of(centre, size):
    """The pixels range_test.paste covered, as (left, top, right, bottom)."""
    cx, cy = centre
    cw, ch = size
    x, y = cx - cw // 2, cy - ch // 2
    return x, y, x + cw, y + ch


def overlap(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / float(union) if union else 0.0


def jitter(img, rng):
    """Another time of day and another white balance (the NoIR camera is purple in daylight)."""
    gain = rng.uniform(0.6, 1.3)
    tint = rng.uniform(0.85, 1.15, 3)
    return np.clip(img.astype(np.float32) * gain * tint, 0, 255).astype(np.uint8)


def make_picture(room, crops, rng):
    """-> (picture, [(class, cx, cy, w, h) normalized]): `room` with a random number of cats pasted in."""
    h, w = room.shape[:2]
    picture, labels, boxes = room, [], []
    for _ in range(int(rng.choice(CATS_IN_PICTURE, p=CATS_PROBABILITY))):
        crop = crops[rng.randint(len(crops))]
        if rng.rand() < 0.5:
            crop = cv2.flip(crop, 1)
        fraction = math.exp(rng.uniform(math.log(SMALLEST), math.log(LARGEST)))
        size = pasted_size(w, crop.shape, fraction)
        smear = int(rng.uniform(4, 20)) if rng.rand() < 0.5 else 0
        if size[1] > 0.8 * h:  # a very tall photo of a cat at this size would not fit into the room
            continue
        for _ in range(12):  # a place on the floor where it does not sit on the other cat
            place = (rng.uniform(0.08, 0.92), rng.uniform(0.45, 0.90))
            candidate, centre = paste(picture, crop, fraction, place, smear)
            box = box_of(centre, size)
            if all(overlap(box, other) < 0.1 for other in boxes):
                picture = candidate
                boxes.append(box)
                break
    for l, t, r, b in boxes:
        labels.append(dt.from_xyxy(dt.CAT, (l / float(w), t / float(h), r / float(w), b / float(h))))
    picture = jitter(picture, rng)
    if rng.rand() < 0.7:
        picture = degrade(picture, rng)
    return picture, labels


def write(out, split, number, rooms, crops, rng):
    for kind in ("images", "labels"):
        os.makedirs(os.path.join(out, kind, split), exist_ok=True)
    labels = {}
    for i in range(number):
        stem = "demo_%s_%04d" % (split, i)
        picture, boxes = make_picture(rooms[rng.randint(len(rooms))], crops, rng)
        cv2.imwrite(os.path.join(out, "images", split, stem + ".jpg"), picture, [cv2.IMWRITE_JPEG_QUALITY, 92])
        dt.write_labels(os.path.join(out, "labels", split, stem + ".txt"), boxes)
        labels[stem] = boxes
    return labels


def holdout(items, n, what):
    """(for training, for validation): the last n items are only for validation; with none to spare (or n = 0) both
    get all of them."""
    if n <= 0:
        return items, items
    if len(items) <= n:
        print("note: only %d %s: none can be kept back, validation uses the same ones as training" % (len(items), what))
        return items, items
    return items[:-n], items[-n:]


def load_rooms(paths, size):
    rooms = []
    for path in paths:
        img = cv2.imread(path)
        if img is None:
            raise SystemExit("cannot read %s" % path)
        rooms.append(cv2.resize(img, size, interpolation=cv2.INTER_CUBIC))
    return rooms


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rooms", nargs="+", required=True, help="pictures of rooms without a cat (your own camera's are best)")
    ap.add_argument("--cats", nargs="+", required=True, help="photos of cats")
    ap.add_argument("--detector", help="an .onnx YOLO to cut the cats out of their photos (default: use the photos whole)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", type=int, default=160, help="number of training pictures (default 160)")
    ap.add_argument("--val", type=int, default=40, help="number of validation pictures (default 40)")
    ap.add_argument("--size", default="1024x768", help="WxH of the pictures made (default 1024x768)")
    ap.add_argument("--holdout-cats", type=int, default=1,
                    help="how many cats are only used for validation (default 1; 0: the same cats as in training)")
    ap.add_argument("--holdout-rooms", type=int, default=0,
                    help="how many rooms are only used for validation (default 0: the same rooms as in training)")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    if os.path.exists(args.out):
        raise SystemExit("%s exists already" % args.out)
    size = tuple(int(v) for v in args.size.lower().split("x"))
    det = make_detector(args.detector, 0.2, 0.5) if args.detector else None
    crops = [cut_out(p, det) if det else cv2.imread(p) for p in args.cats]
    if any(c is None for c in crops):
        raise SystemExit("cannot read one of the cat photos")
    del det
    rooms = load_rooms(args.rooms, size)
    train_crops, val_crops = holdout(crops, args.holdout_cats, "cats")
    train_rooms, val_rooms = holdout(rooms, args.holdout_rooms, "rooms")

    rng = np.random.RandomState(args.seed)
    train = write(args.out, "train", args.train, train_rooms, train_crops, rng)
    val = write(args.out, "val", args.val, val_rooms, val_crops, rng)
    with open(os.path.join(args.out, "data.yaml"), "w") as f:
        f.write(dt.data_yaml())
    for name, labels in (("train", train), ("val", val)):
        buckets, empty, total = dt.count(labels)
        print("%-6s %4d pictures (%d without a cat), %4d cats   by width: %s" % (
            name, len(labels), empty, total,
            "  ".join("%s %d" % (label, buckets[label]) for label in dt.SIZE_LABELS)))
    print("train cats from %d photos in %d rooms; validation cats from %d photos in %d rooms"
          % (len(train_crops), len(train_rooms), len(val_crops), len(val_rooms)))
    print("train it with:  yolo detect train model=yolov8n.pt data=%s imgsz=1024 epochs=30"
          % os.path.join(args.out, "data.yaml"))


if __name__ == "__main__":
    main()

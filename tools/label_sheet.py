"""Look at your labels: a contact sheet of pictures with their boxes drawn in, and optionally what a model says.

    python tools/label_sheet.py dataset/images/train --out sheet.jpg
    python tools/label_sheet.py dataset/images/val --model cat1_768x1024.onnx --conf 0.3 --out check.jpg

Green boxes are the labels (class cat), yellow ones what the model reports, with its confidence. Twenty pictures
in one look show what no table does: a label that is a little off, a cat nobody marked, a cushion that was marked
as a cat, a picture that is mostly the same as the one next to it. Page through a long folder with --start.

The label files are looked for in labels/ beside images/ (what tools/make_dataset.py makes), or give --labels.
"""
import argparse
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import dataset_tools as dt  # noqa: E402

GREEN, YELLOW = (0, 220, 0), (0, 220, 255)


def label_dir_for(image_dir):
    """dataset/images/val -> dataset/labels/val; any other folder: the same folder."""
    parts = os.path.normpath(image_dir).split(os.sep)
    if "images" in parts:
        i = len(parts) - 1 - parts[::-1].index("images")
        return os.sep.join(parts[:i] + ["labels"] + parts[i + 1:]) or os.sep
    return image_dir


def draw_box(tile, box, color, text=None, thickness=2):
    h, w = tile.shape[:2]
    l, t, r, b = [int(round(v)) for v in (box[0] * w, box[1] * h, box[2] * w, box[3] * h)]
    cv2.rectangle(tile, (l, t), (max(l, r - 1), max(t, b - 1)), color, thickness)
    if text:
        cv2.putText(tile, text, (l, max(12, t - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def tile_of(picture, size, boxes, found, name):
    """One picture shrunk into a (width, height) tile, its labels in green, a model's reports in yellow."""
    tw, th = size
    h, w = picture.shape[:2]
    scale = min(tw / float(w), th / float(h))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    tile = np.zeros((th, tw, 3), np.uint8)
    small = cv2.resize(picture, (nw, nh), interpolation=cv2.INTER_AREA)
    x0, y0 = (tw - nw) // 2, (th - nh) // 2
    tile[y0:y0 + nh, x0:x0 + nw] = small
    inner = tile[y0:y0 + nh, x0:x0 + nw]          # boxes are relative to the picture, not to the tile
    for box in boxes:
        draw_box(inner, box, GREEN)
    for score, box in found:
        draw_box(inner, box, YELLOW, "%.2f" % score, 1)
    label = name[-24:]
    (tw_text, th_text), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
    cv2.rectangle(tile, (0, 0), (tw_text + 6, th_text + 8), (0, 0, 0), -1)
    cv2.putText(tile, label, (3, th_text + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def sheet_of(tiles, cols):
    rows = [tiles[i:i + cols] for i in range(0, len(tiles), cols)]
    blank = np.zeros_like(tiles[0])
    return np.vstack([np.hstack(row + [blank] * (cols - len(row))) for row in rows])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", help="folder with the pictures")
    ap.add_argument("--labels", help="folder with the label files (default: labels/ beside images/)")
    ap.add_argument("--out", default="sheet.jpg")
    ap.add_argument("--model", help="an .onnx file or a TensorRT engine: draw what it reports too")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--only", choices=["all", "cat", "no-cat"], default="all",
                    help="only pictures with a marked cat / without one (default all)")
    ap.add_argument("--cols", type=int, default=4)
    ap.add_argument("--tile", type=int, default=360, help="width of one picture on the sheet (default 360)")
    ap.add_argument("--limit", type=int, default=20, help="pictures on the sheet (default 20)")
    ap.add_argument("--start", type=int, default=0, help="skip this many pictures first")
    args = ap.parse_args()

    labels_dir = args.labels or label_dir_for(args.images)
    chosen = []
    for path in dt.image_files(args.images):
        stem = os.path.splitext(os.path.basename(path))[0]
        boxes = [dt.to_xyxy(b) for b in dt.read_labels(os.path.join(labels_dir, stem + ".txt")) if b[0] == dt.CAT]
        if (args.only == "cat" and not boxes) or (args.only == "no-cat" and boxes):
            continue
        chosen.append((path, boxes))
    chosen = chosen[args.start:args.start + args.limit]
    if not chosen:
        raise SystemExit("no pictures to show in %s" % args.images)
    detector = None
    if args.model:
        from range_test import make_detector
        detector = make_detector(args.model, args.conf, 0.5)
    size = (args.tile, int(round(args.tile * 0.75)))
    tiles = []
    for path, boxes in chosen:
        picture = cv2.imread(path)
        if picture is None:
            raise SystemExit("cannot read %s" % path)
        found = []
        if detector is not None:
            found = [(s, b) for n, s, b in detector.detect(picture) if n == "cat"]
        tiles.append(tile_of(picture, size, boxes, found, os.path.basename(path)))
    cv2.imwrite(args.out, sheet_of(tiles, max(1, args.cols)), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print("%d pictures -> %s  (green: labels%s)" % (len(tiles), args.out, ", yellow: the model" if detector else ""))


if __name__ == "__main__":
    main()

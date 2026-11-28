"""Pictures + label files -> a dataset folder that `yolo detect train` can read.

    python tools/make_dataset.py samples/ --labels labels/ --out dataset

Makes  dataset/images/{train,val}, dataset/labels/{train,val} and dataset/data.yaml, and prints what is in them.

- The label files are YOLO text files, one per picture and named like it (20261122-121838.jpg -> 20261122-121838.txt),
  "class cx cy w h" per object. A picture without a label file counts as "no cat in this picture"
  (--skip-unlabeled leaves those out instead: use it when you have not been through all pictures yet).
- Validation pictures are what the model is judged by, so they must be pictures it has never seen *and* could not
  have half seen. Pictures the camera saved less than --group-seconds apart stay on one side; --val-after
  (a time like 20261125 or 20261125-180000) makes everything from then on the validation set: the newest days are
  the honest test, because that is what the model will meet next.
- The class list stays the 80 of COCO (cat is number 15): the model that comes out has the same outputs as the one
  that went in, and the camera program takes it as it is. A labelling tool that was given a class list of its own
  ("cat" and nothing else) writes 0 for cat: --cat-is 0 turns that into 15.
"""
import argparse
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import dataset_tools as dt  # noqa: E402


def parse_time(text):
    """'20261125' or '20261125-180000' -> seconds since 1970."""
    stem = text if "-" in text else text + "-000000"
    t = dt.moment(stem)
    if t is None:
        raise SystemExit("--val-after wants a time like 20261125 or 20261125-180000, got %r" % text)
    return t


def collect(image_paths, label_dir, skip_unlabeled, cat_is=None):
    """-> ({stem: picture path}, {stem: [labels]}, number of pictures that have no label file, skipped).

    cat_is: the number the labelling tool gave to cat when it is not 15. Boxes of that class become class 15, boxes of
    any other class are dropped (the tool's own list is not the COCO list, so their numbers mean nothing here).
    """
    pictures, labels, missing, skipped = {}, {}, 0, 0
    for path in image_paths:
        stem = os.path.splitext(os.path.basename(path))[0]
        if stem in pictures:
            raise SystemExit("two pictures are called %s: %s and %s (rename one)" % (stem, pictures[stem], path))
        label_path = os.path.join(label_dir or os.path.dirname(path), stem + ".txt")
        if not os.path.isfile(label_path):
            if skip_unlabeled:
                skipped += 1
                continue
            missing += 1
        pictures[stem] = path
        boxes = dt.read_labels(label_path, max_class=None if cat_is is None else 1000)
        if cat_is is not None:
            boxes = [(dt.CAT,) + b[1:] for b in boxes if b[0] == cat_is]
        labels[stem] = boxes
    return pictures, labels, missing, skipped


def write_set(out, name, stems, pictures, labels):
    for kind in ("images", "labels"):
        os.makedirs(os.path.join(out, kind, name))
    for stem in stems:
        src = pictures[stem]
        shutil.copyfile(src, os.path.join(out, "images", name, stem + os.path.splitext(src)[1].lower()))
        dt.write_labels(os.path.join(out, "labels", name, stem + ".txt"), labels[stem])


def describe(name, stems, labels):
    buckets, empty, total = dt.count(dict((s, labels[s]) for s in stems))
    print("%-6s %4d pictures (%d without a cat), %4d cats   by width: %s" % (
        name, len(stems), empty, total,
        "  ".join("%s %d" % (label, buckets[label]) for label in dt.SIZE_LABELS)))
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="+", help="folders with the pictures (or single pictures)")
    ap.add_argument("--labels", help="folder with the label files (default: next to each picture)")
    ap.add_argument("--out", required=True, help="the dataset folder to make (must not exist yet)")
    ap.add_argument("--val", type=float, default=0.2, help="share of the pictures for validation (default 0.2)")
    ap.add_argument("--val-after", help="a time (20261125 or 20261125-180000): everything from then on is validation")
    ap.add_argument("--group-seconds", type=int, default=120,
                    help="pictures taken this close together are never split between train and val (default 120)")
    ap.add_argument("--seed", type=int, default=1, help="same seed, same split (default 1)")
    ap.add_argument("--skip-unlabeled", action="store_true", help="leave out pictures that have no label file")
    ap.add_argument("--cat-is", type=int, metavar="N",
                    help="the number your labelling tool gave to 'cat' if it is not 15 (many tools number the classes "
                         "of your own list from 0): those boxes become class 15, any other class is dropped")
    ap.add_argument("--force", action="store_true", help="replace the output folder if it exists")
    args = ap.parse_args()

    if os.path.exists(args.out):
        if not args.force:
            raise SystemExit("%s exists already (--force replaces it)" % args.out)
        if not os.path.isfile(os.path.join(args.out, "data.yaml")):  # never delete a folder of somebody's
            raise SystemExit("%s has no data.yaml in it, so it was not made by this tool: not deleting it" % args.out)
        shutil.rmtree(args.out)
    try:
        paths = dt.image_files(*args.images)
    except ValueError as exc:
        raise SystemExit(str(exc))
    if not paths:
        raise SystemExit("no pictures found in %s" % ", ".join(args.images))
    try:
        pictures, labels, missing, skipped = collect(paths, args.labels, args.skip_unlabeled, args.cat_is)
    except ValueError as exc:
        raise SystemExit("bad label file: %s" % exc)
    if not pictures:
        raise SystemExit("none of the %d pictures has a label file (looked in %s)"
                         % (len(paths), args.labels or "the folders of the pictures"))

    stems = sorted(pictures)
    after = parse_time(args.val_after) if args.val_after else None
    train, val = dt.split(stems, args.val, args.group_seconds, args.seed, after)
    os.makedirs(args.out)
    write_set(args.out, "train", train, pictures, labels)
    write_set(args.out, "val", val, pictures, labels)
    with open(os.path.join(args.out, "data.yaml"), "w") as f:
        f.write(dt.data_yaml())

    print("%s: %d pictures" % (args.out, len(stems)))
    describe("train", train, labels)
    cats_in_val = describe("val", val, labels)
    if missing:
        print("note: %d pictures have no label file and count as 'no cat in this picture'" % missing)
    if skipped:
        print("note: %d pictures without a label file were left out" % skipped)
    others = sorted(set(b[0] for s in stems for b in labels[s]) - set([dt.CAT]))
    if others:
        print("note: labels of other classes are in the data too: %s (the camera only looks for cats)"
              % ", ".join(dt.COCO[c] for c in others))
        if not any(b[0] == dt.CAT for s in stems for b in labels[s]):
            print("warning: not one box of class %d (cat). A labelling tool with a class list of its own writes 0 for "
                  "the first class: if that is your cat, run again with --cat-is 0" % dt.CAT)
    if not val:
        print("warning: nothing is left for validation (too few pictures or a single group)")
    elif cats_in_val < 30:
        print("warning: only %d cats in validation: the scores of a model move a lot with so few" % cats_in_val)
    if len(train) < 100:
        print("warning: only %d training pictures: do not expect much from training on so few" % len(train))
    print("train it with:  yolo detect train model=yolov8n.pt data=%s imgsz=1024 epochs=60"
          % os.path.join(args.out, "data.yaml"))


if __name__ == "__main__":
    main()

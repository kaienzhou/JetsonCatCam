"""How good is a model on pictures whose cats you have marked? Compares models side by side on one split of a dataset
made by tools/make_dataset.py (the validation pictures by default).

    python tools/eval_model.py dataset --model yolov8n_768x1024.onnx --model cat1_768x1024.onnx
    python3 tools/eval_model.py dataset --model models/cat1_768x1024.fp16.engine --conf 0.3,0.5   # on the Jetson

Every model gets the pictures exactly as the camera program would: the whole picture, shrunk to the size the network wants
(catcam/yolo.py), only the class cat. A cat that the model reports is *found* when its box overlaps a marked cat by
--match-iou (0.5) or more, a report that matches no marked cat is a *false alarm*, a marked cat that no report matched is
*missed*. recall = found / marked cats; precision = found / reports. AP50 is the area under the curve of precision against
recall over all confidences: one number that does not depend on the threshold, good for comparing models.

The model files are .onnx (onnxruntime, any computer) or TensorRT engines (on the Jetson, with the camera service stopped:
two TensorRT processes do not fit into the memory of a Nano 2GB).
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import dataset_tools as dt  # noqa: E402


def iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def load(dataset, split):
    """[(picture path, [marked cat boxes (l, t, r, b) relative to the picture])] of images/<split> in the dataset."""
    labels = os.path.join(dataset, "labels", split)
    items = []
    for path in dt.image_files(os.path.join(dataset, "images", split)):
        stem = os.path.splitext(os.path.basename(path))[0]
        boxes = [dt.to_xyxy(b) for b in dt.read_labels(os.path.join(labels, stem + ".txt")) if b[0] == dt.CAT]
        items.append((path, boxes))
    return items


def run(detector, items, read):
    """[(path, marked boxes, [(score, box)] best first)]: what the detector reports, down to its lowest confidence."""
    out = []
    for path, gts in items:
        found = [(score, box) for name, score, box in detector.detect(read(path)) if name == "cat"]
        out.append((path, gts, sorted(found, key=lambda f: -f[0])))
    return out


def match(preds, gts, conf, iou_thr):
    """-> (for each report at `conf` or more, in order: did it find a cat, indices of the cats that were found)."""
    used, flags = set(), []
    for score, box in preds:
        if score < conf:
            continue
        best, best_i = 0.0, None
        for i, gt in enumerate(gts):
            if i in used:
                continue
            v = iou(box, gt)
            if v >= iou_thr and v > best:
                best, best_i = v, i
        if best_i is not None:
            used.add(best_i)
        flags.append(best_i is not None)
    return flags, used


def stats(results, conf, iou_thr):
    """Counts at one confidence: found, missed, false alarms, per cat-size bucket [found, marked], and per picture."""
    found = missed = false = 0
    buckets = [[0, 0] for _ in dt.SIZE_LABELS]
    errors = []
    for path, gts, preds in results:
        flags, used = match(preds, gts, conf, iou_thr)
        f, fa, m = len(used), len(flags) - len(used), len(gts) - len(used)
        found, false, missed = found + f, false + fa, missed + m
        for i, gt in enumerate(gts):
            b = dt.size_bucket(gt[2] - gt[0])
            buckets[b][1] += 1
            buckets[b][0] += 1 if i in used else 0
        if fa or m:
            errors.append((path, m, fa))
    return {"found": found, "missed": missed, "false": false, "buckets": buckets, "errors": errors}


def average_precision(results, iou_thr, floor):
    """Area under the precision/recall curve (all points, the precision made to never rise with recall), or None
    when no cat is marked at all."""
    scored, marked = [], 0
    for path, gts, preds in results:
        flags, _ = match(preds, gts, floor, iou_thr)
        scored += list(zip([s for s, _ in preds if s >= floor], flags))
        marked += len(gts)
    if not marked:
        return None
    scored.sort(key=lambda s: -s[0])
    tp = fp = 0
    points = []
    for _, ok in scored:
        tp, fp = tp + (1 if ok else 0), fp + (0 if ok else 1)
        points.append((tp / float(marked), tp / float(tp + fp)))
    precision = [p for _, p in points]
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])
    area, last = 0.0, 0.0
    for (recall, _), p in zip(points, precision):
        area += (recall - last) * p
        last = recall
    return area


def percent(a, b):
    return "%5.1f%%" % (100.0 * a / b) if b else "     -"


def label_of(path):
    name = os.path.basename(path)
    for tail in (".fp16.engine", ".engine", ".onnx", ".rknn"):
        if name.endswith(tail):
            return name[:-len(tail)]
    return name


def report(items, models, confs, iou_thr, worst):
    """models: [(label, results)]; prints the tables."""
    marked = sum(len(g) for _, g in items)
    empty = sum(1 for _, g in items if not g)
    width = max([len(label) for label, _ in models] + [5]) + 2
    print("%d pictures (%d without a cat), %d cats; a report is right when its box overlaps a marked cat by %.2f or more"
          % (len(items), empty, marked, iou_thr))
    floor = min([0.05] + confs)
    for conf in confs:
        print("\nreports of conf %.2f or more:" % conf)
        print("%-*s %6s %6s %7s %6s %9s %9s %14s" % (width, "model", "AP50", "found", "missed", "false",
                                                    "recall", "precision", "false/picture"))
        for label, results in models:
            s = stats(results, conf, iou_thr)
            ap = average_precision(results, iou_thr, floor)
            print("%-*s %6s %6d %7d %6d %9s %9s %14.2f" % (
                width, label, "-" if ap is None else "%.3f" % ap, s["found"], s["missed"], s["false"],
                percent(s["found"], marked), percent(s["found"], s["found"] + s["false"]),
                s["false"] / float(len(items) or 1)))
        print("\nrecall by the width of the cat in the picture (found / marked):")
        print("%-*s %s" % (width, "model", "".join("%15s" % label for label in dt.SIZE_LABELS)))
        for label, results in models:
            cells = ["%s (%d/%d)" % (percent(f, m).strip(), f, m) if m else "-" for f, m in
                     stats(results, conf, iou_thr)["buckets"]]
            print("%-*s %s" % (width, label, "".join("%15s" % c for c in cells)))
    if worst:
        label, results = models[-1]
        errors = sorted(stats(results, confs[0], iou_thr)["errors"], key=lambda e: -(e[1] + e[2]))[:worst]
        if errors:
            print("\nthe pictures %s gets most wrong at conf %.2f (look at them: that is where to improve the data):"
                  % (label, confs[0]))
            for path, m, fa in errors:
                print("  %s: %d missed, %d false" % (path, m, fa))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset", help="a dataset folder made by tools/make_dataset.py")
    ap.add_argument("--model", action="append", required=True, help="an .onnx file or a TensorRT engine; repeat to compare")
    ap.add_argument("--split", default="val", help="images/<split> to test on (default val)")
    ap.add_argument("--conf", default="0.3", help="confidence thresholds to report at, comma separated (default 0.3)")
    ap.add_argument("--match-iou", type=float, default=0.5, help="overlap that makes a report 'the same cat' (default 0.5)")
    ap.add_argument("--iou", type=float, default=0.5, help="overlap above which the network's own duplicates are merged")
    ap.add_argument("--limit", type=int, default=0, help="only the first N pictures (a quick look)")
    ap.add_argument("--worst", type=int, default=5, help="list this many pictures the last model gets most wrong")
    args = ap.parse_args()

    import cv2
    from range_test import make_detector

    confs = [float(v) for v in args.conf.split(",")]
    items = load(args.dataset, args.split)
    if not items:
        raise SystemExit("no pictures in %s" % os.path.join(args.dataset, "images", args.split))
    if args.limit:
        items = items[:args.limit]
    models = []
    for path in args.model:
        detector = make_detector(path, min([0.05] + confs), args.iou)
        print("running %s ..." % path, file=sys.stderr)
        results = run(detector, items, cv2.imread)
        models.append((label_of(path), results))
        del detector
    report(items, models, confs, args.match_iou, args.worst)


if __name__ == "__main__":
    main()

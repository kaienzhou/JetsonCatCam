"""Pictures for quantizing a network to 8 bit (tools/convert_rknn.py --dataset).

    python tools/make_calib.py --size 768x1024 --count 120 --out calib/768x1024 \
        --backgrounds room1.jpg room2.jpg --cats cat1.jpg cat2.jpg --detector yolov8n_384x512.onnx

8-bit quantization measures how big the numbers inside the network get on typical pictures and
squeezes them into 256 steps, so the pictures must look like what the camera will really show.
Best are frames of the real camera with the real cat, and a mix of day and evening (the web app's
diagnostics can save them: Settings, "存一张样本" / "连拍"). This makes a stand-in set from
--backgrounds (frames of the room) and --cats (photos of cats, cut out and pasted in at random sizes
as in tools/range_test.py): zoomed windows like the detector uses for a zone, cats 4% .. 35% of the
picture wide, some smeared sideways like a moving cat, some noisy, dim or bright, some letterboxed.

Writes calib_0000.jpg ... and list.txt (absolute paths, what convert_rknn.py wants) into --out.
"""
import argparse
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import range_test  # noqa: E402  (also puts the project folder on the import path)

from catcam import yolo  # noqa: E402


def window_of(img, rng, aspect, zoom, around=None):
    """A part of img, `zoom` times smaller than the whole picture in each direction, with the given
    width / height; it contains the point `around` (x, y) if there is one."""
    h, w = img.shape[:2]
    if w / float(h) > aspect:      # the picture is wider than the window: the height limits it
        wh = h / zoom
        ww = wh * aspect
    else:
        ww = w / zoom
        wh = ww / aspect
    ww, wh = max(16, min(w, int(round(ww)))), max(16, min(h, int(round(wh))))

    def place(size, total, point):
        """Where the window starts along one axis (anywhere it fits, or so that it contains `point`)."""
        low, high = (0, total - size) if point is None else (max(0, point - size + 1), min(total - size, point))
        return int(max(0, min(total - size, rng.uniform(low, high) if high > low else low)))
    x = place(ww, w, None if around is None else around[0])
    y = place(wh, h, None if around is None else around[1])
    return img[y:y + wh, x:x + ww]


def letterbox(img, w, h):
    """The picture the way catcam.yolo feeds a network of w x h: kept in proportion, grey borders."""
    scale, nw, nh, dx, dy = yolo.letterbox_params(img.shape[1], img.shape[0], w, h)
    small = img if (nw, nh) == img.shape[1::-1] else cv2.resize(
        img, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)
    canvas = np.full((h, w, 3), 114, np.uint8)
    canvas[dy:dy + nh, dx:dx + nw] = small
    return canvas


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--size", required=True, metavar="HxW", help="network input, height x width, e.g. 768x1024")
    ap.add_argument("--out", required=True, help="folder for the pictures and list.txt")
    ap.add_argument("--backgrounds", nargs="+", required=True, help="pictures of the room / camera frames")
    ap.add_argument("--cats", nargs="*", default=[], help="photos of cats to paste in")
    ap.add_argument("--detector", help=".onnx used to cut the cats out of their photos (needed with --cats)")
    ap.add_argument("--count", type=int, default=120)
    ap.add_argument("--cat-share", type=float, default=0.7, help="share of the pictures with a cat (default 0.7)")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    if args.cats and not args.detector:
        ap.error("--cats needs --detector to cut the cats out")
    h, w = (int(v) for v in args.size.lower().split("x"))
    rng = np.random.RandomState(args.seed)

    backgrounds = []
    for path in args.backgrounds:
        img = cv2.imread(path)
        if img is None:
            sys.exit("cannot read %s" % path)
        backgrounds.append(img)
    cats = []
    if args.cats:
        det = range_test.make_detector(args.detector, 0.3, 0.5)
        cats = [range_test.cut_out(path, det) for path in args.cats]

    os.makedirs(args.out)
    listing = []
    for i in range(args.count):
        img = backgrounds[rng.randint(len(backgrounds))]
        centre = None
        if cats and rng.uniform() < args.cat_share:
            # width of the cat as a share of the picture: 35 cm at 1 m .. 8 m, log-uniform
            fraction = math.exp(rng.uniform(math.log(0.035), math.log(0.35)))
            blur = int(rng.choice([0, 0, 0, 4, 8, 12, 16])) if rng.uniform() < 0.4 else 0
            place = (rng.uniform(0.15, 0.85), rng.uniform(0.3, 0.9))
            img, centre = range_test.paste(img, cats[rng.randint(len(cats))], fraction, place, blur)
        # a window like the zone window of the detector: whole picture ... 2.5x zoomed; mostly the shape of the
        # network input (no borders), sometimes another shape (borders)
        zoom = math.exp(rng.uniform(0.0, math.log(2.5)))
        aspect = w / float(h) if rng.uniform() < 0.8 else rng.uniform(0.9, 2.2)
        crop = window_of(img, rng, aspect, zoom, centre)
        out = letterbox(crop, w, h)
        if rng.uniform() < 0.6:
            out = range_test.degrade(out, rng)
        if rng.uniform() < 0.5:  # dim evening light .. bright day, with the noise that goes with it
            gain = rng.uniform(0.45, 1.3)
            out = np.clip(out.astype(np.float32) * gain + rng.normal(0, 2.0 / gain, out.shape), 0, 255).astype(np.uint8)
        path = os.path.abspath(os.path.join(args.out, "calib_%04d.jpg" % i))
        cv2.imwrite(path, out, [cv2.IMWRITE_JPEG_QUALITY, 95])
        listing.append(path)
    with open(os.path.join(args.out, "list.txt"), "w") as f:
        f.write("\n".join(listing) + "\n")
    print("wrote %d pictures of %dx%d and list.txt into %s" % (len(listing), w, h, args.out))


if __name__ == "__main__":
    main()

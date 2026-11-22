"""Does following the cat help? A pasted cat walks to and fro in front of your room; the detector
chain (catcam/finder.py + the real networks) runs on it frame by frame, with the clock of a Jetson.

    python tools/track_sim.py room.jpg cat_1.jpg cat_2.jpg \
        --big yolov8n_768x1024.onnx --small yolov8n_384x512.onnx \
        --distance 4 --speed 1.0 --exposure-ms 16

Every run walks the cat back and forth in front of the room for a few seconds at the given speed and
distance (the same cat size as tools/range_test.py), smears it by the way it moves while the shutter
is open (speed x exposure), and plays the camera frames at --fps. Two systems look at them:

  old   the whole picture, DETECT_FPS looks a second, the box stays where it was between two looks;
  new   the whole picture until the cat is found, then small windows around it, FOLLOW_FPS looks a
        second, doubtful detections near the cat believed, the box carried on at the cat's speed.

The networks really run (onnxruntime, any computer); how long a look takes is not measured here but
set to what the Jetson needs (--cost-big, --cost-small, in ms), and the loop waits for it, so frames
pile up unseen exactly as they do on the board. The table is about the picture the viewer gets:
  shown  share of pictures that carry a box at all,
  on cat share of pictures whose box overlaps the cat (IoU >= 0.3): "the box is on the cat",
  IoU    average overlap in those,
  looks  detector looks a second, found: share of looks that found the cat.
"""
import argparse
import math
import os
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))

from range_test import cut_out, make_detector, motion_blur  # noqa: E402
from catcam.finder import CatFinder  # noqa: E402


def make_degrader(shape, seed=1):
    """Softness and sensor noise like range_test's --degrade, but cheap enough for every frame: the noise
    is one picture of noise that is shifted by a random amount each time."""
    rng = np.random.RandomState(seed)
    noise = rng.normal(0.0, 4.0, shape).astype(np.float32)

    def degrade(img):
        soft = cv2.GaussianBlur(img, (0, 0), 0.9).astype(np.float32)
        shifted = np.roll(noise, (rng.randint(shape[0]), rng.randint(shape[1])), (0, 1))
        return np.clip(soft + shifted, 0, 255).astype(np.uint8)
    return degrade


def iou(a, b):
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class Scene(object):
    """The room with a cat that walks to and fro; frame(k) -> (picture, true box normalized)."""

    def __init__(self, background, crop, fraction, px_per_s, exposure_s, rows=0.66, degrade_on=True, seed=1):
        self.bg, self.crop = background, crop
        self.h, self.w = background.shape[:2]
        self.cw = max(8, int(round(self.w * fraction)))
        self.ch = max(8, int(round(crop.shape[0] * self.cw / float(crop.shape[1]))))
        self.small = cv2.resize(crop, (self.cw, self.ch), interpolation=cv2.INTER_AREA)
        self.small_flipped = cv2.flip(self.small, 1)
        self.px_per_s = px_per_s
        self.blur = px_per_s * exposure_s
        self.x0, self.x1 = 0.2 * self.w, 0.8 * self.w
        self.cy = rows * self.h
        self.degrade = make_degrader(background.shape, seed) if degrade_on else None
        self._cache = {}

    def position(self, t):
        span = self.x1 - self.x0
        s = (self.px_per_s * t) % (2 * span) if self.px_per_s > 0 else 0.0
        return (self.x0 + s, True) if s <= span else (self.x0 + 2 * span - s, False)

    def frame(self, k, t):
        if k in self._cache:
            return self._cache[k]
        x, right = self.position(t)
        cat = motion_blur(self.small if right else self.small_flipped, self.blur)
        left = int(min(max(0, x - self.cw / 2.0), self.w - self.cw))
        top = int(min(max(0, self.cy - self.ch / 2.0), self.h - self.ch))
        picture = self.bg.copy()
        alpha = np.zeros((self.ch, self.cw), np.float32)
        edge = max(1, min(self.cw, self.ch) // 12)
        alpha[edge:self.ch - edge, edge:self.cw - edge] = 1.0
        alpha = cv2.GaussianBlur(alpha, (0, 0), max(0.6, edge / 2.5))[:, :, None]
        roi = picture[top:top + self.ch, left:left + self.cw].astype(np.float32)
        picture[top:top + self.ch, left:left + self.cw] = (alpha * cat + (1.0 - alpha) * roi).astype(np.uint8)
        if self.degrade is not None:
            picture = self.degrade(picture)
        truth = (left / float(self.w), top / float(self.h), (left + self.cw) / float(self.w), (top + self.ch) / float(self.h))
        if len(self._cache) > 6:
            self._cache.clear()
        self._cache[k] = (picture, truth)
        return self._cache[k]


def play(scene, finder, fps, seconds, cost_big, cost_small, detect_interval, follow_interval, draw_cost=0.006):
    """Run the loop of the board on the scene. -> dict of numbers about the pictures the viewer gets."""
    dt = 1.0 / fps
    t_loop = 0.0
    last_look = -1e9
    last_result = None          # (time of the look, box of the cat or None)
    pictures = shown = on_cat = looks = found = 0
    iou_sum = 0.0
    looks_time = 0.0
    horizon = seconds
    while t_loop < horizon:
        k = int(t_loop / dt + 1e-9)                    # the newest picture at this moment
        now = t_loop
        picture, truth = scene.frame(k, k * dt)
        following = finder.following(now)
        interval = follow_interval if following else detect_interval
        box = None
        if now - last_look >= interval:                # a look is due
            was_following = following
            found_now = finder.find(picture, now)
            looks += 1
            last_look = now
            cost = cost_small if was_following and finder.track_yolo is not finder.yolo else cost_big
            if was_following and finder.roi is None:
                cost = cost_big                        # the whole picture, whatever network did it
            looks_time += cost
            if found_now.cat is not None:
                found += 1
                box = found_now.cat[2]
                last_result = box
            else:
                last_result = None
            t_loop = now + cost + draw_cost
        else:                                          # between two looks: the picture again
            expected = finder.expected_box(now) if finder.track is not None else None
            box = expected if expected is not None else last_result
            t_loop = now + draw_cost
        pictures += 1
        if box is not None:
            shown += 1
            overlap = iou(box, truth)
            iou_sum += overlap
            if overlap >= 0.3:
                on_cat += 1
        # the loop waits for the next picture if it is early
        t_loop = max(t_loop, (int(now / dt + 1e-9) + 1) * dt)
    return {"pictures_s": pictures / seconds, "shown": shown / float(pictures),
            "on_cat": on_cat / float(pictures), "iou": iou_sum / shown if shown else 0.0,
            "looks_s": looks / seconds, "found": found / float(looks) if looks else 0.0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("background")
    ap.add_argument("cats", nargs="+")
    ap.add_argument("--big", required=True, help="network that looks at the whole picture (.onnx or engine)")
    ap.add_argument("--small", help="network that follows the cat (default: the big one)")
    ap.add_argument("--distance", type=float, default=4.0, help="metres")
    ap.add_argument("--speed", type=float, default=1.0, help="metres a second")
    ap.add_argument("--exposure-ms", type=float, default=16.0, help="shutter time: the cat is smeared by speed x it")
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--fps", type=float, default=15.0, help="camera frames a second")
    ap.add_argument("--sensor", default="1640x1232")
    ap.add_argument("--fov", type=float, default=62.2)
    ap.add_argument("--cat-width", type=float, default=0.35)
    ap.add_argument("--min-conf", type=float, default=0.3)
    ap.add_argument("--detect-fps", type=float, default=4.0, help="looks a second while no cat is followed")
    ap.add_argument("--follow-fps", type=float, default=10.0, help="looks a second while a cat is followed")
    ap.add_argument("--cost-big", type=float, default=150.0, help="ms one look at the whole picture takes")
    ap.add_argument("--cost-small", type=float, default=40.0, help="ms one look with the small network takes")
    ap.add_argument("--no-degrade", action="store_true")
    ap.add_argument("--only", choices=["old", "new"])
    args = ap.parse_args()

    sw, sh = [int(v) for v in args.sensor.lower().split("x")]
    bg = cv2.resize(cv2.imread(args.background), (sw, sh), interpolation=cv2.INTER_CUBIC)
    width_at = 2.0 * args.distance * math.tan(math.radians(args.fov / 2.0))
    fraction = args.cat_width / width_at
    px_per_m = sw / width_at
    big = make_detector(args.big, 0.1, 0.5)
    small = make_detector(args.small, 0.1, 0.5) if args.small else None
    crops = [cut_out(p, big) for p in args.cats]

    print("cat %.0f cm at %.1f m (%.1f%% of the picture), %.1f m/s = %.0f px/s, shutter %.0f ms -> smear %.0f px, "
          "%.0f fps camera" % (args.cat_width * 100, args.distance, fraction * 100, args.speed,
                               args.speed * px_per_m, args.exposure_ms, args.speed * px_per_m * args.exposure_ms / 1000.0,
                               args.fps))
    print("%-6s %8s %8s %8s %8s %8s %8s" % ("", "pics/s", "shown", "on cat", "IoU", "looks/s", "found"))
    for name in ("old", "new"):
        if args.only and args.only != name:
            continue
        rows = []
        for crop in crops:
            scene = Scene(bg, crop, fraction, args.speed * px_per_m, args.exposure_ms / 1000.0,
                          degrade_on=not args.no_degrade)
            if name == "old":
                finder = CatFinder(big, None, min_conf=args.min_conf, track=False)
                numbers = play(scene, finder, args.fps, args.seconds, args.cost_big / 1000.0, args.cost_small / 1000.0,
                               1.0 / args.detect_fps, 1.0 / args.detect_fps)
            else:
                finder = CatFinder(big, small, min_conf=args.min_conf, track=True)
                numbers = play(scene, finder, args.fps, args.seconds, args.cost_big / 1000.0, args.cost_small / 1000.0,
                               1.0 / args.detect_fps, 1.0 / args.follow_fps)
            rows.append(numbers)
        mean = dict((k, sum(r[k] for r in rows) / len(rows)) for k in rows[0])
        print("%-6s %8.1f %7.0f%% %7.0f%% %8.2f %8.1f %7.0f%%" % (
            name, mean["pictures_s"], mean["shown"] * 100, mean["on_cat"] * 100, mean["iou"], mean["looks_s"],
            mean["found"] * 100))
        sys.stdout.flush()


if __name__ == "__main__":
    main()

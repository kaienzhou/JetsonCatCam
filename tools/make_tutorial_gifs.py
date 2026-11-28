"""The animations of the tutorial (docs/tutorial/images/*.gif) that explain how things work.

    python3 tools/make_tutorial_gifs.py                 # debounce.gif, follow.gif, distance.gif
    python3 tools/make_tutorial_gifs.py debounce        # only one
    python3 tools/make_tutorial_gifs.py --assemble frames_dir live.gif   # PNG frames of the web page -> a GIF

They are drawn, not filmed, but the behaviour in them is the project's own code: debounce.gif runs ZoneTracker
(catcam/zones.py) on a jittering point, follow.gif runs CatFinder (catcam/finder.py) with a made-up detector, and
distance.gif computes the cat's width in the network's input with the same arithmetic as chapter 4.

Needs Pillow, numpy and a font with Chinese characters (Microsoft YaHei, PingFang, Noto Sans CJK; or --font).
"""
import argparse
import math
import os
import random
import sys

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))

from catcam.finder import CatFinder  # noqa: E402
from catcam.zones import Zone, ZoneTracker  # noqa: E402

OUT_DIR = os.path.join(HERE, "..", "docs", "tutorial", "images")
FONTS = ["/mnt/c/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyh.ttc", "/System/Library/Fonts/PingFang.ttc",
         "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"]
SS = 2                      # everything is drawn this many times bigger and shrunk, for smooth edges
INK = (31, 35, 40)
GREY = (140, 146, 154)
PAPER = (255, 255, 255)
GREEN = (26, 127, 55)
RED = (207, 34, 46)
ORANGE = (238, 140, 20)
CYAN = (0, 170, 200)
STRIPES = (160, 82, 8)


def font_path(given=None):
    for path in ([given] if given else []) + FONTS:
        if path and os.path.exists(path):
            return path
    raise SystemExit("no font with Chinese characters found; give one with --font")


class Canvas(object):
    """A picture drawn SS times bigger than it will be: coordinates are given in final pixels."""

    def __init__(self, width, height, font, background=PAPER):
        self.w, self.h = width, height
        self.img = Image.new("RGB", (width * SS, height * SS), background)
        self.d = ImageDraw.Draw(self.img, "RGBA")
        self.font = font
        self._fonts = {}

    def f(self, size):
        if size not in self._fonts:
            self._fonts[size] = ImageFont.truetype(self.font, size * SS)
        return self._fonts[size]

    def box(self, xy, fill=None, outline=None, width=1, radius=0):
        xy = [v * SS for v in xy]
        if radius:
            self.d.rounded_rectangle(xy, radius * SS, fill=fill, outline=outline, width=max(1, int(width * SS)))
        else:
            self.d.rectangle(xy, fill=fill, outline=outline, width=max(1, int(width * SS)))

    def dashed(self, xy, color, width=1.5, dash=8):
        l, t, r, b = xy
        for x in range(int(l), int(r), dash * 2):
            self.line((x, t, min(x + dash, r), t), color, width)
            self.line((x, b, min(x + dash, r), b), color, width)
        for y in range(int(t), int(b), dash * 2):
            self.line((l, y, l, min(y + dash, b)), color, width)
            self.line((r, y, r, min(y + dash, b)), color, width)

    def line(self, xy, color, width=1):
        self.d.line([v * SS for v in xy], fill=color, width=max(1, int(width * SS)))

    def dot(self, x, y, r, fill=None, outline=None, width=1):
        self.d.ellipse([(x - r) * SS, (y - r) * SS, (x + r) * SS, (y + r) * SS], fill=fill, outline=outline,
                       width=max(1, int(width * SS)))

    def text(self, x, y, s, size=14, color=INK, anchor="la"):
        self.d.text((x * SS, y * SS), s, font=self.f(size), fill=color, anchor=anchor)

    def paste(self, picture, x, y):
        """An RGBA or RGB picture given in final pixels."""
        big = picture.resize((picture.width * SS, picture.height * SS), Image.LANCZOS)
        self.img.paste(big, (int(x * SS), int(y * SS)), big if big.mode == "RGBA" else None)

    def done(self):
        return self.img.resize((self.w, self.h), Image.LANCZOS)


def palette_of(frames, colors):
    """One palette for the whole animation: a few of its pictures, plus a patch of every colour that carries meaning
    (a colour that only a word or a thin line has would otherwise be replaced by something near it)."""
    meaning = (INK, GREY, PAPER, GREEN, RED, ORANGE, CYAN, (176, 112, 0), (154, 82, 0), (90, 220, 240), STRIPES,
               (90, 100, 110), (255, 237, 213), (243, 244, 246), (255, 196, 80), (28, 32, 38))
    picks = [frames[0], frames[len(frames) // 2], frames[-1]]
    w, h = picks[0].size
    sheet = Image.new("RGB", (w, h * len(picks) + 24 * len(meaning)), PAPER)
    for k, frame in enumerate(picks):
        sheet.paste(frame, (0, h * k))
    d = ImageDraw.Draw(sheet)
    for i, color in enumerate(meaning):
        top = h * len(picks) + 24 * i
        d.rectangle([0, top, w, top + 23], fill=color)
    return sheet.quantize(colors=colors, method=Image.MEDIANCUT)


def save_gif(frames, path, ms, colors=128, hold=1200):
    """frames: RGB pictures; ms per frame; the last one stays `hold` ms so that the result can be read."""
    palette = palette_of(frames, colors)
    flat = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    durations = [ms] * (len(flat) - 1) + [hold]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    flat[0].save(path, save_all=True, append_images=flat[1:], duration=durations, loop=0, optimize=True, disposal=1)
    return os.path.getsize(path)


# ---- 1. why debouncing --------------------------------------------------------------------------------------------

def debounce_frames(font, seconds=12, fps=10):
    """A cat that does not move sits on the right edge of the sofa zone; the detector's answer jumps by a few pixels.
    Same numbers as the experiment of chapter 3 (random.Random(1), +-2% of the picture)."""
    zone = Zone("沙发", [(0.1, 0.1), (0.5, 0.1), (0.5, 0.5), (0.1, 0.5)])
    naive = ZoneTracker([zone], enter_frames=1, leave_seconds=0.0)
    calm = ZoneTracker([zone], enter_frames=5, leave_seconds=3.0)
    rng = random.Random(1)
    W, H = 640, 394
    x0, x1, y0, y1 = 0.42, 0.58, 0.245, 0.355                   # the part of the picture that is shown, enlarged
    view = (20, 52, 620, 262)

    def to_view(x, y):
        return (view[0] + (x - x0) / (x1 - x0) * (view[2] - view[0]), view[1] + (y - y0) / (y1 - y0) * (view[3] - view[1]))

    points, enters = [], {"naive": [], "calm": []}
    frames = []
    total = int(seconds * fps)
    for i in range(total):
        now = i / float(fps)
        p = (0.49 + rng.gauss(0, 0.02), 0.3 + rng.gauss(0, 0.02))
        points.append(p)
        for key, tracker in (("naive", naive), ("calm", calm)):
            enters[key] += [now for ev in tracker.update(now, p) if ev["type"] == "enter"]
        c = Canvas(W, H, font)
        c.text(20, 14, "猫一动不动坐在沙发区域的右边缘，检测框每次都抖一点（放大看）", 16)
        edge = to_view(0.5, y0)[0]
        c.box((view[0], view[1], edge, view[3]), fill=(255, 237, 213, 255))
        c.box((edge, view[1], view[2], view[3]), fill=(243, 244, 246, 255))
        c.line((edge, view[1], edge, view[3]), ORANGE, 3)
        c.text(view[0] + 10, view[1] + 8, "区域内（沙发）", 14, (154, 82, 0))
        c.text(view[2] - 10, view[1] + 8, "区域外", 14, GREY, "ra")
        for age, q in enumerate(reversed(points[-14:-1]), 1):
            x, y = to_view(*q)
            c.dot(x, y, 4, fill=(90, 100, 110, max(20, 150 - age * 11)))
        x, y = to_view(*p)
        inside = zone.contains(*p)
        c.dot(x, y, 9, fill=ORANGE if inside else (90, 100, 110), outline=PAPER, width=2)
        c.box((view[0], view[1], view[2], view[3]), outline=(208, 215, 222), width=1)
        # the two ways of counting
        rows = (("不做防抖（看到一帧就算进入）", "naive", RED, 292),
                ("本项目的防抖（连续 5 帧才算进入，离开 3 秒才算离开）", "calm", GREEN, 340))
        for label, key, color, y_row in rows:
            c.text(20, y_row - 14, label, 13, GREY)
            c.text(620, y_row - 18, "进入 %d 次" % len(enters[key]), 18, color, "ra")
            c.line((20, y_row + 12, 620, y_row + 12), (225, 228, 232), 1)
            for t in enters[key]:
                tx = 20 + 600 * t / float(seconds)
                c.line((tx, y_row + 4, tx, y_row + 20), color, 2)
            c.line((20 + 600 * now / float(seconds), y_row + 6, 20 + 600 * now / float(seconds), y_row + 18), INK, 1)
        c.text(620, H - 8, "第 %4.1f 秒" % now, 12, GREY, "rs")
        frames.append(c.done())
    return frames, 1000 // fps


# ---- 2. find the cat, then follow it --------------------------------------------------------------------------------

def draw_cat(size, color=(238, 150, 40), stripes=STRIPES):
    """A cat seen from the side, facing right, in a picture of `size` (w, h) with a transparent background."""
    w, h = size
    s = 4
    img = Image.new("RGBA", (400 * s, 260 * s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    p = lambda *v: [x * s for x in v]
    d.line(p(70, 150, 30, 120, 22, 70, 46, 46), fill=color + (255,), width=26 * s, joint="curve")        # tail
    for lx in (96, 132, 224, 262):                                                                        # legs
        d.rounded_rectangle(p(lx, 160, lx + 30, 245), 14 * s, fill=color + (255,))
    d.ellipse(p(60, 85, 300, 210), fill=color + (255,))                                                   # body
    for sx in (120, 158, 196):                                                                            # stripes
        d.arc(p(sx, 70, sx + 48, 170), 200, 300, fill=stripes + (255,), width=12 * s)
    d.polygon(p(268, 60, 282, 8, 314, 52), fill=color + (255,))                                           # ears
    d.polygon(p(330, 52, 366, 10, 372, 66), fill=color + (255,))
    d.polygon(p(279, 50, 286, 28, 300, 48), fill=(250, 190, 180, 255))
    d.polygon(p(340, 50, 358, 28, 362, 54), fill=(250, 190, 180, 255))
    d.ellipse(p(256, 36, 386, 146), fill=color + (255,))                                                  # head
    for ex in (298, 346):                                                                                 # eyes
        d.ellipse(p(ex - 9, 74, ex + 9, 98), fill=(40, 60, 30, 255))
        d.ellipse(p(ex - 3, 78, ex + 3, 86), fill=(255, 255, 255, 255))
    d.polygon(p(316, 106, 330, 106, 323, 115), fill=(120, 60, 50, 255))                                   # nose
    for dy in (-6, 6, 18):                                                                                # whiskers
        d.line(p(306, 118, 258, 112 + dy), fill=(255, 255, 255, 220), width=2 * s)
        d.line(p(340, 118, 390, 112 + dy), fill=(255, 255, 255, 220), width=2 * s)
    return img.resize((max(1, w), max(1, h)), Image.LANCZOS)


def room(width, height):
    img = Image.new("RGB", (width, height), (112, 118, 128))
    d = ImageDraw.Draw(img)
    d.rectangle([0, int(height * 0.56), width, height], fill=(170, 134, 100))
    for k in range(1, 6):                                                    # floor boards
        y = int(height * 0.56 + k * k * height * 0.016)
        d.line([0, y, width, y], fill=(150, 116, 86), width=1)
    d.rounded_rectangle([int(width * 0.03), int(height * 0.30), int(width * 0.27), int(height * 0.62)], 10,
                        fill=(146, 72, 92))                                  # sofa
    d.rounded_rectangle([int(width * 0.05), int(height * 0.43), int(width * 0.25), int(height * 0.58)], 8,
                        fill=(166, 86, 104))
    d.ellipse([int(width * 0.80), int(height * 0.80), int(width * 0.93), int(height * 0.88)], fill=(190, 60, 60))
    d.rectangle([int(width * 0.30), int(height * 0.08), int(width * 0.42), int(height * 0.30)], fill=(196, 202, 210),
                outline=(80, 70, 60), width=4)                               # a window
    return img


CABINET = (0.46, 0.34, 0.60, 0.88)         # the cat walks behind it


class FakeDetector(object):
    """Stands in for the network: reports the true box of the cat when its middle is inside the part looked at and it
    is not behind the cabinet. (Only to show what CatFinder does with the answers.)"""

    def __init__(self, w, h, truth):
        self.w, self.h, self.truth = w, h, truth
        self.looked = []

    def detect(self, frame, window=None):
        self.looked.append(window)
        box = self.truth()
        if box is None:
            return []
        cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
        if window and not (window[0] <= cx <= window[2] and window[1] <= cy <= window[3]):
            return []
        if CABINET[0] - 0.02 <= cx <= CABINET[2] + 0.02:
            return []
        return [("cat", 0.82, box)]


class Shape(object):
    """The only thing CatFinder asks of a picture: its shape."""

    def __init__(self, h, w):
        self.shape = (h, w, 3)


def follow_frames(font, seconds=9.0, fps=15):
    W, H = 640, 430
    view_h = 360
    cat_w = 0.15
    cat_h = cat_w * W * 260 / 400.0 / view_h                                # the shape of the drawn cat

    clock = {"t": 0.0}

    def truth():
        t = clock["t"]
        if t < 0.9:
            return None                                                    # no cat yet
        x = min(0.88, 0.10 + (t - 0.9) * 0.108)
        y = 0.70 + 0.05 * math.sin((t - 0.9) * 2.4)
        return (x - cat_w / 2, y - cat_h / 2, x + cat_w / 2, y + cat_h / 2)

    big = FakeDetector(1024, 768, truth)
    small = FakeDetector(512, 384, truth)
    finder = CatFinder(big, small, min_conf=0.4, track=True, track_conf=0.15)
    background = room(W, view_h)
    frames, looks = [], []
    detected_at, box, shown_window = -10.0, None, None
    for i in range(int(seconds * fps)):
        now = i / float(fps)
        clock["t"] = now
        following = finder.following(now)
        interval = 0.1 if following else 0.25                              # track_fps 10, max_fps 4
        looked_now = False
        if now - detected_at >= interval - 1e-9:                           # the same rule as JetsonBackend.read()
            found = finder.find(Shape(view_h, W), now)
            detected_at, looked_now = now, True
            looks.append((now, finder.following(now)))
            box = found.cat[2] if found.cat else None
            shown_window = finder.roi
        else:
            expected = finder.expected_box(now) if box is not None else None
            box = expected or box
        following = finder.following(now)
        scene = background.copy()
        real = truth()
        if real:
            cat = draw_cat((int((real[2] - real[0]) * W), int((real[3] - real[1]) * view_h)))
            scene.paste(cat, (int(real[0] * W), int(real[1] * view_h)), cat)
        d = ImageDraw.Draw(scene)
        d.rounded_rectangle([int(CABINET[0] * W), int(CABINET[1] * view_h), int(CABINET[2] * W), int(CABINET[3] * view_h)],
                            6, fill=(104, 82, 64), outline=(70, 54, 42), width=3)
        d.line([int((CABINET[0] + CABINET[2]) / 2 * W), int(CABINET[1] * view_h) + 8,
                int((CABINET[0] + CABINET[2]) / 2 * W), int(CABINET[3] * view_h) - 8], fill=(70, 54, 42), width=2)
        c = Canvas(W, H, font, (28, 32, 38))
        c.paste(scene, 0, 0)
        if not following:
            c.dashed((3, 3, W - 3, view_h - 3), PAPER, 2.5 if looked_now else 1.2)
            label, color = "全图找猫（大引擎，每秒 4 次）", PAPER
        else:
            if shown_window:
                l, t, r, b = shown_window
                c.box((l * W, t * view_h, r * W, b * view_h), outline=CYAN + (255,), width=3 if looked_now else 1.6)
            misses = finder.track.misses
            if misses:
                label, color = "跟丢了 %d 次（连续 4 次就放弃）" % misses, (255, 196, 80)
            else:
                label, color = "贴着跟（只看猫周围一小块，用小引擎，最多每秒 10 次）", (90, 220, 240)
        if box and following:
            c.box((box[0] * W, box[1] * view_h, box[2] * W, box[3] * view_h), outline=ORANGE + (255,), width=2.5)
        c.text(14, view_h + 10, label, 17, color)
        c.text(W - 14, view_h + 13, "第 %3.1f 秒" % now, 12, GREY, "ra")
        for t, followed in looks:                                          # one tick per look of the detector
            x = 14 + (W - 28) * t / seconds
            c.line((x, view_h + 37, x, view_h + 49), CYAN if followed else PAPER, 2)
        c.text(14, H - 5, "每一道竖线是一次检测（白：全图找；青：贴着跟）", 11, GREY, "ls")
        frames.append(c.done())
    return frames, 1000 // fps


# ---- 3. distance and pixels --------------------------------------------------------------------------------------------

def cat_pixels(distance, input_width, cat_width=0.35, fov=62.2):
    return cat_width / (2 * distance * math.tan(math.radians(fov / 2))) * input_width


def verdict(pixels):
    if pixels >= 70:
        return "认得稳", GREEN
    if pixels >= 40:
        return "勉强", (176, 112, 0)
    return "基本认不出", RED


def as_the_network_sees(pixels_wide, box=(220, 148)):
    """The cat shrunk to the width it has in the network's input, then blown up so that the pixels can be seen."""
    floor = (170, 134, 100)
    w = max(4, int(round(pixels_wide)))
    h = max(3, int(round(w * 260 / 400.0)))
    tiny = Image.new("RGB", (w, h), floor)
    cat = draw_cat((w, h))
    tiny.paste(cat, (0, 0), cat)
    # the crop on show is always the same share of the picture around the cat, so that the cat does not look bigger
    scale = min(box[0] / float(w), box[1] / float(h))
    return tiny.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.NEAREST)


def distance_frames(font, fps=12):
    W, H = 640, 380
    path = [2 + 4 * (0.5 - 0.5 * math.cos(math.pi * i / 48.0)) for i in range(49)]       # 2 m -> 6 m ...
    path = [path[0]] * 8 + path + [path[-1]] * 10 + path[::-1] + [path[0]] * 4              # ... and back
    background = room(360, 270)
    frames = []
    for d in path:
        c = Canvas(W, H, font)
        c.text(14, 10, "猫离镜头 %.1f 米" % d, 20)
        c.text(14, 40, "35 厘米宽的猫，视野 62° 的摄像头", 12, GREY)
        scene = background.copy()
        fraction = cat_pixels(d, 1.0)
        cw = max(6, int(round(fraction * 360)))
        cat = draw_cat((cw, max(4, int(round(cw * 260 / 400.0)))))
        floor_y = int(270 * (0.93 - 0.30 * (d - 2) / 4.0))                  # farther: higher up on the floor
        scene.paste(cat, (180 - cw // 2, floor_y - cat.height), cat)
        c.paste(scene, 14, 64)
        c.text(14, 342, "画面里：猫占画面宽度的 %.1f%%" % (fraction * 100), 13, INK)
        for k, (name, width) in enumerate((("384×512 引擎（网络输入宽 512）", 512), ("768×1024 引擎（网络输入宽 1024）", 1024))):
            top = 10 + k * 182
            px = cat_pixels(d, width)
            label, color = verdict(px)
            c.text(396, top, name, 12, GREY)
            picture = as_the_network_sees(px, (230, 120))
            c.box((396, top + 20, 626, top + 140), fill=(170, 134, 100, 255))
            c.paste(picture, 396 + (230 - picture.width) // 2, top + 20 + (120 - picture.height) // 2)
            c.text(396, top + 146, "猫宽约 %d 像素" % round(px), 15, INK)
            c.text(626, top + 146, label, 15, color, "ra")
        frames.append(c.done())
    return frames, 1000 // fps


# ---- the web page's frames (recorded elsewhere) -----------------------------------------------------------------------

def assemble(frames_dir, out, width=390, colors=128):
    """PNG frames (named so that they sort) and durations.txt (milliseconds per frame, one per line) -> a GIF."""
    names = sorted(n for n in os.listdir(frames_dir) if n.endswith(".png"))
    if not names:
        raise SystemExit("no .png frames in %s" % frames_dir)
    with open(os.path.join(frames_dir, "durations.txt")) as f:
        durations = [int(v) for v in f.read().split()]
    frames, kept = [], []
    for name, ms in zip(names, durations):
        img = Image.open(os.path.join(frames_dir, name)).convert("RGB")
        img = img.resize((width, int(round(img.height * width / float(img.width)))), Image.LANCZOS)
        if frames and img.tobytes() == frames[-1].tobytes():            # nothing changed: show the last one longer
            kept[-1] += ms
            continue
        frames.append(img)
        kept.append(ms)
    palette_source = Image.new("RGB", (width, frames[0].height * 4))
    for k, frame in enumerate(frames[::max(1, len(frames) // 4)][:4]):  # one palette for all, from a few of them
        palette_source.paste(frame, (0, k * frames[0].height))
    palette = palette_source.quantize(colors=colors, method=Image.MEDIANCUT)
    flat = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]
    flat[0].save(out, save_all=True, append_images=flat[1:], duration=kept, loop=0, optimize=True, disposal=1)
    return len(flat), os.path.getsize(out)


ANIMATIONS = {"debounce": debounce_frames, "follow": follow_frames, "distance": distance_frames}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", nargs="*", help="debounce, follow, distance (default: all of them)")
    ap.add_argument("--out", default=OUT_DIR, help="folder the GIFs are written to")
    ap.add_argument("--font", help="a .ttf/.ttc font with Chinese characters")
    ap.add_argument("--assemble", nargs=2, metavar=("FRAMES_DIR", "GIF"), help="make a GIF of recorded PNG frames")
    ap.add_argument("--width", type=int, default=390, help="width of an assembled GIF")
    args = ap.parse_args()
    if args.assemble:
        n, size = assemble(args.assemble[0], args.assemble[1], args.width)
        print("%s: %d frames, %.0f KB" % (args.assemble[1], n, size / 1024.0))
        return
    unknown = [w for w in args.which if w not in ANIMATIONS]
    if unknown:
        ap.error("unknown animation: %s" % ", ".join(unknown))
    font = font_path(args.font)
    for name in args.which or sorted(ANIMATIONS):
        frames, ms = ANIMATIONS[name](font)
        path = os.path.join(args.out, name + ".gif")
        size = save_gif(frames, path, ms)
        print("%s: %d frames, %.0f KB" % (os.path.relpath(path), len(frames), size / 1024.0))


if __name__ == "__main__":
    main()

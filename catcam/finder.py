"""Finding the cat in a camera picture: look everywhere until it shows up, then follow it closely.

Looking at the whole picture is slow (100 ms or more with a big network) and a cat several metres away
is only a few dozen pixels wide in it. Once the cat has been found, the next looks only need the small
part of the picture around where it is going to be: that is quick (a small network will do), the cat is
much bigger in it, and a detection close to where the cat was a moment ago can be believed at a lower
confidence than a stranger somewhere else (a cat seen from behind, or blurred by running, is exactly
what the network is unsure about). So:

  - no cat followed: look at the whole picture (or at the part the zones are in), believe `min_conf`;
  - a cat followed: look at a window around where it should be now, believe `track_conf` there.

CatTrack is the bookkeeping (plain geometry and clocks), CatFinder drives the networks.
"""
import math

from .zones import watch_window, window_around

# animals the network may take the cat for; drawn in the diagnostic view, counted only if listed in cat_like
ANIMALS = ("bird", "dog", "horse", "sheep", "cow", "bear", "teddy bear")


def _centre(box):
    return (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0


def _size(box):
    return max(box[2] - box[0], box[3] - box[1])


class CatTrack(object):
    """Where the cat was last seen and which way it is going (box = (l, t, r, b) normalized)."""

    def __init__(self, max_miss=4, confirm_seconds=3.0, gate=1.5, max_age=1.5, max_speed=2.0):
        self.max_miss = max_miss              # looks in a row without the cat before it is given up
        self.confirm_seconds = confirm_seconds  # longest stretch in which only doubtful detections kept it alive
        self.gate = gate                      # how far from where it should be a detection may be, in cat sizes
        self.max_age = max_age                # seconds without a detection after which the track is stale
        self.max_speed = max_speed            # pictures per second
        self.box = None
        self.t = 0.0
        self.velocity = (0.0, 0.0)
        self.misses = 0
        self.confirmed = 0.0

    def active(self, now):
        if self.box is not None and now - self.t > self.max_age:
            self.box = None
        return self.box is not None

    def start(self, now, box):
        self.box = tuple(box)
        self.t = self.confirmed = now
        self.velocity = (0.0, 0.0)
        self.misses = 0

    def drop(self):
        self.box = None

    def predict(self, now, horizon=0.6):
        """The box where the cat should be now (it keeps moving the way it was), kept inside the picture."""
        if self.box is None:
            return None
        dt = max(0.0, min(now - self.t, horizon))
        l, t, r, b = self.box
        dx = max(-l, min(1.0 - r, self.velocity[0] * dt))
        dy = max(-t, min(1.0 - b, self.velocity[1] * dt))
        return (l + dx, t + dy, r + dx, b + dy)

    def update(self, now, candidates, accept_conf, confirm_conf):
        """candidates: [(name, confidence, box)] found around the place where the cat should be.

        Returns the one that is the cat, or None (and then counts a miss). A candidate must be at least
        accept_conf sure and not further from the expected place than `gate` cat sizes; one that is
        confirm_conf sure proves the track is still the cat. If only doubtful ones have kept the
        track alive for confirm_seconds it is given up: it may have drifted onto something else.
        """
        if self.box is None:
            return None
        ex, ey = _centre(self.predict(now))
        lx, ly = _centre(self.box)
        reach = self.gate * _size(self.box) * (1.0 + 0.5 * self.misses)  # a miss: be less strict
        best = None
        for cand in candidates:
            if cand[1] < accept_conf:
                continue
            cx, cy = _centre(cand[2])
            # near where the cat is expected, or still near where it was (it may have turned round)
            near = min(math.hypot(cx - ex, cy - ey), math.hypot(cx - lx, cy - ly))
            if near <= reach and (best is None or cand[1] > best[1]):
                best = cand
        if best is None:
            self.misses += 1
            if self.misses >= self.max_miss:
                self.drop()
            return None
        if best[1] >= confirm_conf:
            self.confirmed = now
        elif now - self.confirmed > self.confirm_seconds:
            self.drop()
            return None
        dt = max(now - self.t, 0.02)
        if dt <= 0.6:  # after a longer gap the old direction means nothing
            ox, oy = _centre(self.box)
            nx, ny = _centre(best[2])
            vx = max(-self.max_speed, min(self.max_speed, (nx - ox) / dt))
            vy = max(-self.max_speed, min(self.max_speed, (ny - oy) / dt))
            self.velocity = (0.5 * self.velocity[0] + 0.5 * vx, 0.5 * self.velocity[1] + 0.5 * vy)
        else:
            self.velocity = (0.0, 0.0)
        self.box = tuple(best[2])
        self.t = now
        self.misses = 0
        return best


class Found(object):
    """What one look found: `cat` is the detection that counts as the cat (or None); `strong` all
    detections that count (cats and, with all classes, anything else sure enough); `weak` cats the
    network was not sure enough about; `animals` other animals it may have mistaken for one."""

    def __init__(self, cat=None, strong=(), weak=(), animals=(), tracked=False):
        self.cat = cat
        self.strong = list(strong)
        self.weak = list(weak)
        self.animals = list(animals)
        self.tracked = tracked


class CatFinder(object):
    """Runs the networks: look at the whole picture (or the zones) to find the cat, follow it afterwards.

    yolo / track_yolo: objects with detect(frame, window) and w, h (YoloTrt, OnnxYolo). track_yolo is
    what follows the cat (a smaller, quicker network is fine, the window makes the cat big); without it
    yolo does both. Both must report everything down to the lowest confidence that is used.
    """

    def __init__(self, yolo, track_yolo=None, min_conf=0.4, cat_names=("cat",), animal_conf=0.15,
                 zoom=True, zoom_margin=0.08, zoom_min=0.3,
                 track=True, track_conf=0.15, track_scale=2.6, track_min=0.2, **track_options):
        self.yolo = yolo
        self.track_yolo = track_yolo or yolo
        self.min_conf = min_conf
        self.cat_names = set(cat_names)
        self.animal_conf = animal_conf
        self.zoom, self.zoom_margin, self.zoom_min = zoom, zoom_margin, zoom_min
        self.track = CatTrack(**track_options) if track else None
        self.track_conf, self.track_scale, self.track_min = track_conf, track_scale, track_min
        self.window = None       # part of the picture looked at while the cat is not followed (from the zones)
        self.roi = None          # part looked at in the last look that followed the cat, else None
        self._zones = []
        self._window_shape = None

    def set_zones(self, zones):
        self._zones = list(zones)
        self._window_shape = None

    def following(self, now):
        return self.track is not None and self.track.active(now)

    def expected_box(self, now):
        """Where the followed cat should be now (for drawing between two looks), or None."""
        return self.track.predict(now) if self.following(now) else None

    def zone_window(self, shape):
        if shape != self._window_shape:
            self._window_shape = shape
            self.window = None
            if self.zoom and self._zones:
                fh, fw = shape
                aspect = (self.yolo.w / float(self.yolo.h)) / (fw / float(fh))
                self.window = watch_window(self._zones, aspect, self.zoom_margin, self.zoom_min)
        return self.window

    def _follow_window(self, shape, now):
        fh, fw = shape
        aspect = (self.track_yolo.w / float(self.track_yolo.h)) / (fw / float(fh))
        scale = self.track_scale * (1.0 + 0.5 * self.track.misses)  # a miss: look a little wider
        return window_around(self.track.predict(now), aspect, scale, self.track_min)

    def find(self, frame, now):
        """One look at the picture -> Found."""
        shape = frame.shape[:2]
        if self.following(now):
            self.roi = self._follow_window(shape, now)
            found = self.track_yolo.detect(frame, self.roi)
            cats = [d for d in found if d[0] in self.cat_names]
            cat = self.track.update(now, cats, self.track_conf, self.min_conf)
            return self._sort(found, cat, True)
        self.roi = None
        found = self.yolo.detect(frame, self.zone_window(shape))
        sure = [d for d in found if d[0] in self.cat_names and d[1] >= self.min_conf]
        cat = max(sure, key=lambda d: d[1]) if sure else None
        if cat is not None and self.track is not None:
            self.track.start(now, cat[2])
        return self._sort(found, cat, False)

    def _sort(self, found, cat, tracked):
        strong = [d for d in found if d[1] >= self.min_conf and (d[0] in self.cat_names or d[0] not in ANIMALS)]
        if cat is not None and cat not in strong:
            strong.append(cat)  # a doubtful one that the track believed
        weak = [d for d in found if d[0] in self.cat_names and d[1] < self.min_conf and d is not cat]
        animals = [d for d in found if d[0] in ANIMALS and d[0] not in self.cat_names and d[1] >= self.animal_conf]
        return Found(cat, strong, weak, animals, tracked)

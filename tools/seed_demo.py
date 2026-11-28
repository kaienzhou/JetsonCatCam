"""Fill the history of a simulated camera with weeks of believable cat life, so the History page has something to show.

    python3 tools/seed_demo.py                       # into data/ of the project
    python3 tools/seed_demo.py --data-dir /tmp/demo --days 14

For trying the web page on a computer with `--backend fake` (docs/tutorial/01-try-on-pc.md), never for a real camera:
it makes up the stays of a cat in the two zones of config.example.json (沙发 and 食盆) and refuses to write into a
history that already has events in it. Stop the app first (two writers on one database is asking for trouble).
"""
import argparse
import os
import random
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from catcam.store import Store  # noqa: E402

SPOTS = {"沙发": (0.25, 0.32), "食盆": (0.78, 0.80)}   # where the simulated cat is when it is in each zone


def picture_maker():
    """x, y -> JPEG bytes of the simulated room with the cat there, or None without OpenCV."""
    try:
        import cv2
        from catcam.backends import FakeBackend
    except ImportError:
        return lambda x, y: None
    fake = FakeBackend()

    def make(x, y):
        ok, buf = cv2.imencode(".jpg", fake._scene(x, y), [cv2.IMWRITE_JPEG_QUALITY, 70])
        return buf.tobytes() if ok else None
    return make


def seed(data_dir, days=21, seed=7, now=None):
    """Writes data_dir/catcam.db (and snapshots/). Returns the number of events. Raises ValueError if there are some already."""
    rng = random.Random(seed)
    store = Store(os.path.join(data_dir, "catcam.db"), os.path.join(data_dir, "snapshots"))
    try:
        if store.recent(1):
            raise ValueError("%s has events in it already: not mixing made-up ones into them" % data_dir)
        snap = picture_maker()
        count = [0]

        def add(event, jpeg=None):
            store.add(event, jpeg)
            count[0] += 1

        def stay(day_start, hour, minutes, zone):
            t0 = day_start + hour * 3600 + rng.randint(0, 1200)
            x, y = SPOTS[zone]
            near = lambda v: min(0.95, max(0.05, v + rng.uniform(-0.08, 0.08)))
            duration = round(minutes * 60 + rng.uniform(-20, 20), 1)
            add({"t": t0 - 4, "type": "appear", "zone": None}, snap(0.5, 0.5))
            add({"t": t0, "type": "enter", "zone": zone}, snap(near(x), near(y)))
            add({"t": t0 + duration, "type": "leave", "zone": zone, "duration": duration})
            add({"t": t0 + duration + 4, "type": "lost", "zone": None})

        now = time.time() if now is None else now
        today = time.mktime(time.localtime(now)[:3] + (0, 0, 0, 0, 0, -1))
        for back in range(days, 0, -1):
            day = today - back * 86400
            for hour in (7, 12, 18, 22):                   # meals
                stay(day, hour + rng.random() * 0.4, rng.uniform(1, 4), "食盆")
            for hour in (9, 14, 16.5, 20):                 # naps on the sofa
                if rng.random() < 0.85:
                    stay(day, hour, rng.uniform(10, 95), "沙发")
        return count[0]
    finally:
        store.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data", help="the app's data_dir (default data)")
    ap.add_argument("--days", type=int, default=21, help="how many past days to make up (default 21)")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    try:
        n = seed(args.data_dir, args.days, args.seed)
    except ValueError as exc:
        raise SystemExit(str(exc))
    print("%d made-up events in %s" % (n, os.path.join(args.data_dir, "catcam.db")))


if __name__ == "__main__":
    main()

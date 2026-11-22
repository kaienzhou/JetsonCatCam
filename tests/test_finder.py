"""Following the cat: the bookkeeping (CatTrack) and the part that drives the networks (CatFinder)."""
import os
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from catcam.finder import CatFinder, CatTrack

FRAME = SimpleNamespace(shape=(1232, 1640, 3))


def box_at(cx, cy, size=0.1):
    return (cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2)


class FakeYolo(object):
    """Answers each look with the next scripted list (the last one stays), and remembers the windows."""

    def __init__(self, script=(), w=512, h=384):
        self.w, self.h = w, h
        self.script = list(script)
        self.windows = []

    def detect(self, frame, window=None):
        self.windows.append(window)
        return list(self.script.pop(0) if len(self.script) > 1 else (self.script[0] if self.script else []))


class CatTrackTest(unittest.TestCase):
    def make(self, **kw):
        track = CatTrack(**kw)
        track.start(0.0, box_at(0.5, 0.5))
        return track

    def test_it_learns_which_way_the_cat_goes_and_predicts_on(self):
        track = self.make()
        track.update(0.2, [("cat", 0.8, box_at(0.55, 0.5))], 0.15, 0.3)
        now = track.predict(0.2)
        later = track.predict(0.4)
        self.assertGreater(later[0], now[0])                      # still moving right
        self.assertAlmostEqual(later[1], now[1], places=6)         # not moving up or down

    def test_a_stranger_far_away_is_not_the_cat(self):
        track = self.make()
        self.assertIsNone(track.update(0.1, [("cat", 0.9, box_at(0.9, 0.9))], 0.15, 0.3))
        self.assertEqual(track.misses, 1)
        self.assertEqual(track.box, box_at(0.5, 0.5))              # nothing moved

    def test_doubtful_detections_near_the_cat_are_believed(self):
        track = self.make()
        cat = ("cat", 0.2, box_at(0.52, 0.5))
        self.assertIs(track.update(0.1, [cat], 0.15, 0.3), cat)

    def test_too_doubtful_ones_are_not(self):
        track = self.make()
        self.assertIsNone(track.update(0.1, [("cat", 0.1, box_at(0.52, 0.5))], 0.15, 0.3))

    def test_the_most_confident_one_in_reach_wins(self):
        track = self.make()
        best = ("cat", 0.6, box_at(0.53, 0.5))
        got = track.update(0.1, [("cat", 0.3, box_at(0.5, 0.5)), best, ("cat", 0.9, box_at(0.95, 0.1))], 0.15, 0.3)
        self.assertIs(got, best)

    def test_a_run_of_misses_ends_the_track(self):
        track = self.make(max_miss=3)
        for i in range(2):
            track.update(0.1 * (i + 1), [], 0.15, 0.3)
            self.assertTrue(track.active(0.1 * (i + 1)))
        track.update(0.3, [], 0.15, 0.3)
        self.assertFalse(track.active(0.3))

    def test_a_detection_resets_the_misses(self):
        track = self.make(max_miss=3)
        track.update(0.1, [], 0.15, 0.3)
        track.update(0.2, [], 0.15, 0.3)
        track.update(0.3, [("cat", 0.5, box_at(0.5, 0.5))], 0.15, 0.3)
        self.assertEqual(track.misses, 0)
        track.update(0.4, [], 0.15, 0.3)
        self.assertTrue(track.active(0.4))

    def test_only_doubtful_detections_cannot_keep_it_alive_for_ever(self):
        track = self.make(confirm_seconds=3.0)
        t = 0.0
        alive = True
        while alive and t < 10:
            t += 0.5
            alive = track.update(t, [("cat", 0.2, box_at(0.5, 0.5))], 0.15, 0.3) is not None
        self.assertFalse(alive)
        self.assertAlmostEqual(t, 3.5)                              # given up after 3 s without a sure one
        self.assertFalse(track.active(t))

    def test_a_sure_detection_now_and_then_keeps_it(self):
        track = self.make(confirm_seconds=3.0)
        for i in range(1, 21):
            conf = 0.5 if i % 4 == 0 else 0.2
            self.assertIsNotNone(track.update(0.5 * i, [("cat", conf, box_at(0.5, 0.5))], 0.15, 0.3))

    def test_it_goes_stale_without_detections(self):
        track = self.make(max_age=1.5)
        self.assertTrue(track.active(1.4))
        self.assertFalse(track.active(1.6))
        self.assertIsNone(track.box)

    def test_the_prediction_stays_inside_the_picture(self):
        track = self.make()
        track.velocity = (5.0, -5.0)
        l, t, r, b = track.predict(0.5)
        self.assertLessEqual(r, 1.0)
        self.assertGreaterEqual(t, 0.0)
        self.assertAlmostEqual(r - l, 0.1)                          # the box keeps its size

    def test_after_a_long_gap_the_old_direction_is_forgotten(self):
        track = self.make(max_age=5.0)
        track.velocity = (1.0, 0.0)
        track.update(2.0, [("cat", 0.8, box_at(0.52, 0.5))], 0.15, 0.3)
        self.assertEqual(track.velocity, (0.0, 0.0))


class CatFinderTest(unittest.TestCase):
    CAT = ("cat", 0.55, box_at(0.5, 0.5))

    def test_looking_everywhere_believes_only_confident_cats(self):
        yolo = FakeYolo([[("cat", 0.55, box_at(0.3, 0.5)), ("cat", 0.2, box_at(0.7, 0.5)),
                          ("cat", 0.8, box_at(0.7, 0.2))]])
        finder = CatFinder(yolo, min_conf=0.3)
        found = finder.find(FRAME, 0.0)
        self.assertEqual(found.cat[1], 0.8)                          # the best one
        self.assertEqual(sorted(d[1] for d in found.strong), [0.55, 0.8])
        self.assertEqual([d[1] for d in found.weak], [0.2])
        self.assertFalse(found.tracked)

    def test_nothing_found_nothing_followed(self):
        finder = CatFinder(FakeYolo([[]]), min_conf=0.3)
        self.assertIsNone(finder.find(FRAME, 0.0).cat)
        self.assertFalse(finder.following(0.0))

    def test_the_zones_decide_where_to_look_while_no_cat_is_followed(self):
        yolo = FakeYolo([[]])
        finder = CatFinder(yolo, min_conf=0.3)
        zone = SimpleNamespace(points=[(0.6, 0.6), (0.9, 0.6), (0.9, 0.9), (0.6, 0.9)])
        finder.set_zones([zone])
        finder.find(FRAME, 0.0)
        self.assertIsNotNone(yolo.windows[-1])
        self.assertEqual(yolo.windows[-1], finder.window)
        finder.set_zones([])
        finder.find(FRAME, 0.1)
        self.assertIsNone(yolo.windows[-1])

    def test_a_found_cat_is_followed_in_a_window_around_it(self):
        yolo = FakeYolo([[self.CAT]])
        finder = CatFinder(yolo, min_conf=0.3)
        finder.find(FRAME, 0.0)
        self.assertTrue(finder.following(0.1))
        found = finder.find(FRAME, 0.1)
        window = yolo.windows[-1]
        self.assertIsNotNone(window)
        self.assertTrue(found.tracked)
        l, t, r, b = window
        self.assertLessEqual(l, 0.45)                                # the cat (0.45 .. 0.55) is inside it
        self.assertGreaterEqual(r, 0.55)
        self.assertLess(r - l, 0.6)                                  # but it is a small part of the picture
        self.assertEqual(finder.roi, window)

    def test_the_small_network_does_the_following(self):
        big, small = FakeYolo([[self.CAT]], w=1024, h=768), FakeYolo([[self.CAT]])
        finder = CatFinder(big, track_yolo=small, min_conf=0.3)
        finder.find(FRAME, 0.0)
        finder.find(FRAME, 0.1)
        finder.find(FRAME, 0.2)
        self.assertEqual(len(big.windows), 1)
        self.assertEqual(len(small.windows), 2)

    def test_doubtful_detections_near_the_cat_count_while_it_is_followed(self):
        doubtful = ("cat", 0.2, box_at(0.52, 0.5))
        yolo = FakeYolo([[self.CAT], [doubtful]])
        finder = CatFinder(yolo, min_conf=0.3, track_conf=0.15)
        finder.find(FRAME, 0.0)
        found = finder.find(FRAME, 0.1)
        self.assertIs(found.cat, doubtful)
        self.assertIn(doubtful, found.strong)
        self.assertEqual(found.weak, [])

    def test_a_doubtful_detection_far_away_does_not(self):
        yolo = FakeYolo([[self.CAT], [("cat", 0.2, box_at(0.9, 0.1))]])
        finder = CatFinder(yolo, min_conf=0.3)
        finder.find(FRAME, 0.0)
        found = finder.find(FRAME, 0.1)
        self.assertIsNone(found.cat)
        self.assertEqual(len(found.weak), 1)

    def test_losing_the_cat_goes_back_to_looking_everywhere(self):
        yolo = FakeYolo([[self.CAT], []])
        finder = CatFinder(yolo, min_conf=0.3, max_miss=3)
        finder.find(FRAME, 0.0)
        for i in range(3):
            self.assertIsNone(finder.find(FRAME, 0.1 * (i + 1)).cat)
        self.assertFalse(finder.following(0.4))
        finder.find(FRAME, 0.5)
        self.assertIsNone(finder.roi)                                # a look at the whole picture again
        self.assertIsNone(yolo.windows[-1])

    def test_after_a_miss_it_looks_a_little_wider(self):
        yolo = FakeYolo([[self.CAT], []])
        finder = CatFinder(yolo, min_conf=0.3)
        finder.find(FRAME, 0.0)
        finder.find(FRAME, 0.1)
        first = yolo.windows[-1]
        finder.find(FRAME, 0.2)
        second = yolo.windows[-1]
        self.assertGreater(second[2] - second[0], first[2] - first[0])

    def test_the_cat_that_moves_is_expected_further_on(self):
        yolo = FakeYolo([[("cat", 0.6, box_at(0.4, 0.5))], [("cat", 0.6, box_at(0.45, 0.5))]])
        finder = CatFinder(yolo, min_conf=0.3)
        finder.find(FRAME, 0.0)
        finder.find(FRAME, 0.1)
        here = finder.expected_box(0.1)
        later = finder.expected_box(0.3)
        self.assertGreater(later[0], here[0])
        self.assertIsNone(CatFinder(FakeYolo([[]])).expected_box(0.0))

    def test_animals_listed_as_cat_like_count_as_cats(self):
        yolo = FakeYolo([[("dog", 0.45, box_at(0.3, 0.5))]])
        self.assertIsNone(CatFinder(yolo, min_conf=0.3).find(FRAME, 0.0).cat)
        found = CatFinder(yolo, min_conf=0.3, cat_names=("cat", "dog")).find(FRAME, 0.0)
        self.assertEqual(found.cat[0], "dog")

    def test_other_animals_are_only_reported_for_the_diagnostic_view(self):
        yolo = FakeYolo([[("dog", 0.45, box_at(0.3, 0.5)), ("bear", 0.1, box_at(0.6, 0.5)),
                          ("person", 0.9, box_at(0.8, 0.5))]])
        found = CatFinder(yolo, min_conf=0.3).find(FRAME, 0.0)
        self.assertIsNone(found.cat)
        self.assertEqual([d[0] for d in found.animals], ["dog"])       # the bear is below animal_conf
        self.assertEqual([d[0] for d in found.strong], ["person"])     # not drawn as a cat

    def test_following_can_be_switched_off(self):
        yolo = FakeYolo([[self.CAT]])
        finder = CatFinder(yolo, min_conf=0.3, track=False)
        finder.find(FRAME, 0.0)
        found = finder.find(FRAME, 0.1)
        self.assertFalse(found.tracked)
        self.assertFalse(finder.following(0.1))
        self.assertEqual(yolo.windows, [None, None])

    def test_a_cat_that_fills_the_picture_is_followed_in_the_whole_picture(self):
        big = ("cat", 0.9, (0.1, 0.1, 0.9, 0.9))
        yolo = FakeYolo([[big]])
        finder = CatFinder(yolo, min_conf=0.3)
        finder.find(FRAME, 0.0)
        found = finder.find(FRAME, 0.1)
        self.assertTrue(found.tracked)
        self.assertIsNone(yolo.windows[-1])


if __name__ == "__main__":
    unittest.main()

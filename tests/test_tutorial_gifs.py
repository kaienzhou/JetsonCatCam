"""tools/make_tutorial_gifs.py: the animations of the tutorial. Short runs only; what they show is checked by eye."""
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))

try:
    from PIL import Image, ImageDraw
    import make_tutorial_gifs as gifs
    USABLE = hasattr(Image, "Dither") and hasattr(ImageDraw.ImageDraw, "rounded_rectangle")   # an old Pillow cannot
except ImportError:
    gifs = Image = None
    USABLE = False


def font():
    for path in gifs.FONTS:
        if os.path.exists(path):
            return path
    raise unittest.SkipTest("no font with Chinese characters on this computer")


@unittest.skipUnless(USABLE, "needs a recent Pillow")
class TutorialGifsTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)

    def test_the_drawn_animations_make_pictures_of_one_size_and_save_as_a_gif(self):
        for name, args in (("debounce", {"seconds": 1}), ("follow", {"seconds": 1.5})):
            frames, ms = gifs.ANIMATIONS[name](font(), **args)
            self.assertGreater(len(frames), 5, name)
            self.assertEqual(len(set(f.size for f in frames)), 1, name)
            path = os.path.join(self.dir, name + ".gif")
            self.assertGreater(gifs.save_gif(frames, path, ms), 1000)
            with Image.open(path) as saved:
                self.assertGreater(saved.n_frames, 1, name)

    def test_the_numbers_of_the_distance_animation_are_the_ones_of_chapter_4(self):
        self.assertEqual([round(gifs.cat_pixels(d, 512)) for d in (2, 3, 4, 5, 6)], [74, 50, 37, 30, 25])
        self.assertEqual([round(gifs.cat_pixels(d, 1024)) for d in (2, 3, 4, 5, 6)], [149, 99, 74, 59, 50])
        self.assertEqual([gifs.verdict(p)[0] for p in (74, 50, 37)], ["认得稳", "勉强", "基本认不出"])

    def test_recorded_pictures_become_a_gif_that_keeps_their_times(self):
        frames_dir = os.path.join(self.dir, "frames")
        os.makedirs(frames_dir)
        for i, shade in enumerate((10, 10, 200)):                   # the second picture is the same as the first
            Image.new("RGB", (80, 60), (shade, shade, shade)).save(os.path.join(frames_dir, "%04d.png" % i))
        with open(os.path.join(frames_dir, "durations.txt"), "w") as f:
            f.write("100\n300\n500\n")
        out = os.path.join(self.dir, "a.gif")
        count, size = gifs.assemble(frames_dir, out, width=40)
        self.assertEqual(count, 2)
        self.assertGreater(size, 0)
        with Image.open(out) as saved:
            self.assertEqual(saved.size, (40, 30))
            self.assertEqual(saved.info["duration"], 400)           # the two identical ones are shown for their sum
            saved.seek(1)
            self.assertEqual(saved.info["duration"], 500)


if __name__ == "__main__":
    unittest.main()

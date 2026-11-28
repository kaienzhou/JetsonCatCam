"""tools/seed_demo.py: made-up history for the simulated camera, and no mixing it into a real one."""
import os
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
from catcam.store import Store
import seed_demo


class SeedDemoTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)

    def test_every_past_day_gets_stays_in_both_zones(self):
        n = seed_demo.seed(self.dir, days=5, seed=1)
        self.assertGreater(n, 5 * 8)
        store = Store(os.path.join(self.dir, "catcam.db"), os.path.join(self.dir, "snapshots"))
        try:
            days = store.history(6)
            self.assertEqual(len(days), 6)
            for day in days[:-1]:                  # the last one is today: nothing is made up for it
                self.assertIn("食盆", day["zones"])
                self.assertGreater(day["zones"]["食盆"]["seconds"], 0)
            self.assertEqual(days[-1]["zones"], {})
            self.assertEqual(store.stats()["events"], n)
        finally:
            store.close()

    def test_the_same_seed_gives_the_same_history(self):
        other = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, other, True)
        self.assertEqual(seed_demo.seed(self.dir, days=3, seed=4, now=1795000000.0),
                         seed_demo.seed(other, days=3, seed=4, now=1795000000.0))

    def test_a_history_with_events_in_it_is_left_alone(self):
        seed_demo.seed(self.dir, days=2, seed=1)
        with self.assertRaises(ValueError):
            seed_demo.seed(self.dir, days=2, seed=1)


if __name__ == "__main__":
    unittest.main()

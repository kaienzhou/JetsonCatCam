"""tools/collect_licenses.py: what goes on a kit card next to the YOLOv8n engines."""
import hashlib
import io
import os
import shutil
import sys
import tarfile
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import collect_licenses
from collect_licenses import Problem, collect

SIZES = ["384x512", "768x1024"]


class CollectTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.work = os.path.join(self.dir, "work")
        self.out = os.path.join(self.dir, "licenses")
        os.mkdir(self.work)
        for name in ["yolov8n.pt"] + ["yolov8n_%s.onnx" % s for s in SIZES]:
            self.put(os.path.join(self.work, name), name)
        self.licence = os.path.join(self.dir, "LICENSE")
        self.put(self.licence, "GNU AFFERO GENERAL PUBLIC LICENSE")
        self.sdist = self.make_sdist("1.2.3")

    def put(self, path, text):
        with open(path, "w") as f:
            f.write(text)

    def make_sdist(self, version, with_project=True):
        path = os.path.join(self.dir, "ultralytics-%s-%d.tar.gz" % (version, with_project))
        members = {"ultralytics/__init__.py": "__version__ = \"%s\"\n" % version}
        if with_project:
            members["pyproject.toml"] = "[project]\n"
        with tarfile.open(path, "w:gz") as tar:
            for name, text in members.items():
                data = text.encode("utf-8")
                info = tarfile.TarInfo("ultralytics-%s/%s" % (version, name))
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
        return path

    def run_collect(self, exported_by="1.2.3", sdist=None):
        return collect(self.work, self.out, SIZES, "1.2.3", sdist or self.sdist, self.licence,
                       lambda path: exported_by, "torch 9")

    def test_everything_the_card_needs_is_there_with_checksums(self):
        names = self.run_collect()
        expected = ["AGPL-3.0.txt", "NOTICE.txt", "SHA256SUMS", "ultralytics-1.2.3.tar.gz",
                    "yolov8n.pt", "yolov8n_384x512.onnx", "yolov8n_768x1024.onnx"]
        self.assertEqual(sorted(names), expected)
        self.assertEqual(sorted(os.listdir(self.out)), expected)
        with open(os.path.join(self.out, "SHA256SUMS")) as f:
            sums = dict(reversed(line.split()) for line in f)
        self.assertEqual(sorted(sums), [n for n in expected if n != "SHA256SUMS"])
        for name, digest in sums.items():
            with open(os.path.join(self.out, name), "rb") as f:
                self.assertEqual(hashlib.sha256(f.read()).hexdigest(), digest, name)
        with io.open(os.path.join(self.out, "NOTICE.txt"), encoding="utf-8") as f:
            notice = f.read()
        for text in ("AGPL-3.0", "ultralytics-1.2.3.tar.gz", "ultralytics==1.2.3", "yolov8n_768x1024.onnx",
                     "build_engine.sh 384x512", "torch 9"):
            self.assertIn(text, notice)
        self.assertNotIn("{", notice)

    def test_an_onnx_made_by_another_version_is_refused(self):
        with self.assertRaises(Problem) as caught:
            self.run_collect(exported_by="1.0.0")
        self.assertIn("export it again", str(caught.exception))
        self.assertFalse(os.path.exists(self.out))

    def test_a_missing_source_archive_says_how_to_get_it(self):
        with self.assertRaises(Problem) as caught:
            self.run_collect(sdist=os.path.join(self.dir, "nothing.tar.gz"))
        self.assertIn("https://pypi.org/project/ultralytics/1.2.3/#files", str(caught.exception))
        self.assertFalse(os.path.exists(self.out))

    def test_the_source_has_to_be_of_the_same_version_and_complete(self):
        for wrong in (self.make_sdist("2.0.0"), self.make_sdist("1.2.3", with_project=False), self.licence):
            with self.assertRaises(Problem):
                self.run_collect(sdist=wrong)
        self.assertFalse(os.path.exists(self.out))

    def test_a_folder_with_something_in_it_is_left_alone(self):
        os.mkdir(self.out)
        keep = os.path.join(self.out, "yolov8n.pt")
        self.put(keep, "mine")
        with self.assertRaises(Problem):
            self.run_collect()
        with open(keep) as f:
            self.assertEqual(f.read(), "mine")

    def test_a_missing_export_is_named(self):
        os.remove(os.path.join(self.work, "yolov8n_768x1024.onnx"))
        with self.assertRaises(Problem) as caught:
            self.run_collect()
        self.assertIn("yolov8n_768x1024.onnx", str(caught.exception))


if __name__ == "__main__":
    unittest.main()

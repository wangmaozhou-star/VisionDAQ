import json, unittest, hashlib
from pathlib import Path
import numpy as np
import cv2 as cv
from wild import wild, MODES


class TestWild(unittest.TestCase):
    def test_modes(self):
        for i, mode in enumerate(MODES):
            raw, clean, d = wild(i)
            self.assertEqual(d["effect"], mode)
            self.assertIsNone(d["expected"])
            self.assertNotEqual(raw, clean)
            self.assertEqual(d["status"], "reject" if mode == "blackout" else "review")
            self.assertEqual(wild(i)[0], raw)

    @unittest.skipUnless(
        Path("out/wild/labels.jsonl").exists(), "generate wild set first"
    )
    def test_files(self):
        root = Path("out/wild")
        seen = set()
        for line in (root / "labels.jsonl").read_text().splitlines():
            d = json.loads(line)
            raw = (root / d["file"]).read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), d["sha256"])
            im = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_COLOR)
            self.assertEqual(im.shape[:2], (d["height"], d["width"]))
            p = np.array(d["polygons"]).reshape(-1, 2)
            if d["dot"]:
                p = np.vstack([p, d["dot"]])
            self.assertTrue(np.all(p >= 0) and np.all(p < [d["width"], d["height"]]))
            sha = hashlib.sha256((root / d["clean"]).read_bytes()).hexdigest()
            self.assertNotIn(sha, seen)
            seen.add(sha)

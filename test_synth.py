import unittest
import hashlib
import json
from pathlib import Path
import cv2 as cv
import numpy as np
from synth import render


class SyntheticTest(unittest.TestCase):
    def test_determinism(self):
        for i in (0, 10, 19, 36, 75):
            a = render(i, 42)
            self.assertEqual(a, render(i, 42))
            self.assertNotEqual(a[0], render(i, 43)[0])

    def test_dot_pixel(self):
        for i in (0, 1, 3, 10, 12, 19):
            raw, d = render(i)
            a = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_GRAYSCALE)
            x, y = map(round, d["dot"])
            bg = np.median(a)
            contrast = float(a[y, x]) - bg
            self.assertGreater(contrast if d["display"] == "LED" else -contrast, 20)

    def test_annotations(self):
        for i in (0, 9, 10, 12, 24, 36, 48, 60, 73, 75, 83):
            raw, d = render(i)
            check(raw, d)


def check(raw, d):
    assert hashlib.sha256(raw).hexdigest() == d["sha256"]
    a = cv.imdecode(np.frombuffer(raw, np.uint8), cv.IMREAD_COLOR)
    assert a.shape[:2] == (d["height"], d["width"])
    assert (d["dot"] is not None) == ("." in d["target"])
    assert len(d["polygons"]) == len(d["target"].replace(".", ""))
    pts = np.asarray(d["polygons"]).reshape(-1, 2)
    if d["dot"]:
        pts = np.vstack([pts, d["dot"]])
    assert np.all(pts >= 0) and np.all(pts < [d["width"], d["height"]])
    if d["reject"]:
        assert d["expected"] is None
        assert len(d["previous"]) == len(d["target"])
        assert sum(a != b for a, b in zip(d["previous"], d["target"])) == 1
    else:
        assert d["expected"] == d["target"]


if __name__ == "__main__":
    root = Path("out/synthetic")
    data = [
        json.loads(line) for line in (root / "labels.jsonl").read_text().splitlines()
    ]
    for d in data:
        check((root / d["file"]).read_bytes(), d)
    print(
        "Verified", len(data), "files;", len(set(d["sha256"] for d in data)), "unique"
    )
    unittest.main()

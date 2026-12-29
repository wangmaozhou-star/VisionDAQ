import unittest, json, tempfile, zipfile
from pathlib import Path
import cv2 as cv
import numpy as np
from studio_data import load, line, OUT
from line_reader import SECOND, LineReader, luminance


class StudioTests(unittest.TestCase):
    def test_emitter_contrast(self):
        red = np.zeros((40, 160, 3), dtype=np.uint8)
        red[:, 20:60, 2] = 255
        self.assertLess(luminance(red).max(), 100)
        self.assertEqual(luminance(red, True).max(), 255)
        np.testing.assert_array_equal(luminance(255 - red, True), luminance(255 - red))

    def test_zip(self):
        im = np.zeros((50, 160), np.uint8)
        chars = [
            dict(char=k, quad=[[x, 5], [x + 22, 5], [x + 22, 41], [x, 41]])
            for k, x in zip("-001", [10, 45, 80, 115])
        ]
        row = dict(
            expected="-.001",
            target="-.001",
            status="synthetic",
            chars=chars,
            dot=[40, 39],
            width=160,
            height=50,
            file="images/a.jpg",
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "studio.zip"
            with zipfile.ZipFile(path, "w") as z:
                z.writestr(
                    "labels.jsonl",
                    json.dumps(row)
                    + "\n"
                    + json.dumps(dict(row, status="review", expected=None)),
                )
                z.writestr(row["file"], cv.imencode(".jpg", im)[1].tobytes())
            ((label, image),) = list(load(path))
            crop, (dot, minus) = line(image, label, (0.1, 0.1))
            self.assertEqual(crop.shape, (40, 160))
            self.assertTrue(0 < minus < dot < 1)
            with self.assertRaises(ValueError):
                line(image, dict(label, dot=None), (0.1, 0.1))

    @unittest.skipUnless(
        (OUT / "train.npz").exists() and (OUT / "scale.npz").exists(), "no studio split"
    )
    def test_split(self):
        with np.load(OUT / "train.npz") as a, np.load(OUT / "scale.npz") as b:
            self.assertTrue(set(a["devices"]).isdisjoint(b["devices"]))
            for d in (a, b):
                np.testing.assert_array_equal(
                    d["coords"] >= 0,
                    [["." in t, t.startswith("-")] for t in d["labels"]],
                )

    @unittest.skipUnless(
        SECOND.exists() and (OUT / "scale.npz").exists(), "no gen2 export"
    )
    def test_runtime(self):
        with np.load(OUT / "scale.npz") as a:
            imgs = a["images"][:32]
            labels = a["labels"][:32]
        reader = LineReader(dict(line=(0, 0, 160, 40), second=True), imgs[0].shape)
        self.assertTrue(reader.second)
        pairs = [(reader.read(im)[0], t) for im, t in zip(imgs, labels)]
        self.assertTrue(any(v == t for v, t in pairs))

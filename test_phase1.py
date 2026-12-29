import unittest
from unittest.mock import patch
import numpy as np
import json
import cv2 as cv
from read_meter import ROOT, Reader
from calibrate import calibrate

BLIND = ROOT / "out/blind"


class TiltRegression(unittest.TestCase):
    def test_both_directions(self):
        for drift in (4, -4):
            frame = np.zeros((100, 160, 3), np.uint8)
            white = (255, 255, 255)
            for i, segments in enumerate(["abcdg", "abcdfg", "abcdg"]):
                x = 16 + i * 48
                y = 16 + (i - 1) * drift
                p = [
                    (x, y),
                    (x + 26, y),
                    (x + 26, y + 32),
                    (x + 26, y + 64),
                    (x, y + 64),
                    (x, y + 32),
                ]
                for ch in segments:
                    j = ord(ch) - 97
                    u, v = (5, 2) if j == 6 else (j, (j + 1) % 6)
                    cv.line(frame, p[u], p[v], white, 6)
            cv.circle(frame, (101, 80), 4, white, -1)
            (q,) = calibrate(frame, (0, 0, 160, 100))
            self.assertEqual(q["rise"], drift)
            self.assertEqual(Reader(q, frame.shape).read(frame)[0], "39.3")


@unittest.skipUnless(
    (BLIND / "summary.json").exists(), "local video fixtures unavailable"
)
class CalibrationRegression(unittest.TestCase):
    def check_clip(self, key, filename, cases):
        info = json.loads((BLIND / "summary.json").read_text("utf8"))[key]
        cap = cv.VideoCapture(str(BLIND / filename))
        self.addCleanup(cap.release)
        if not cap.isOpened():
            self.skipTest(filename)
        ok, first = cap.read()
        self.assertTrue(ok)
        (q,) = calibrate(first, info["box"])
        reader = Reader(q, first.shape)
        for index, expected in cases.items():
            with self.subTest(index=index):
                cap.set(cv.CAP_PROP_POS_FRAMES, index)
                ok, frame = cap.read()
                self.assertTrue(ok)
                value, reason, _ = reader.read(frame)
                self.assertEqual(value, expected, reason)

    def test_decimal_tail(self):
        self.check_clip(
            "sampleL",
            "sample.mov",
            {
                48: "43.1",
                145: "50.6",
                242: "57.3",
                339: "64.3",
                436: "69.0",
                533: "73.9",
            },
        )

    def test_seven(self):
        self.check_clip("volt", "volt.mov", {409: "0.0017"})

    def test_retry_cannot_drop_digit(self):
        cap = cv.VideoCapture(str(BLIND / "sample.mov"))
        self.addCleanup(cap.release)
        if not cap.isOpened():
            self.skipTest("sample.mov")
        ok, frame = cap.read()
        self.assertTrue(ok)
        box = json.loads((BLIND / "summary.json").read_text("utf8"))["sampleL"]["box"]

        # Simulate an unreadable last digit while the prefix remains valid.
        def fail_full(reader, frame):
            if reader.places:
                return "", "pattern", 0
            return "39", "ok", 1

        with patch.object(Reader, "read", fail_full):
            with self.assertRaises(ValueError):
                calibrate(frame, box)

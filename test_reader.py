import unittest
import cv2 as cv
import numpy as np
from read_meter import Reader
from calibrate import calibrate


class TestReader(unittest.TestCase):
    def test_four_digits(self):
        frame = np.zeros((80, 180, 3), dtype=np.uint8)
        # Render 1234 independently with horizontal and vertical strokes.
        for i, segments in enumerate(["bc", "abdeg", "abcdg", "bcfg"]):
            x = 16 + 40 * i
            vertices = [
                (x, 10),
                (x + 24, 10),
                (x + 24, 40),
                (x + 24, 70),
                (x, 70),
                (x, 40),
            ]
            for c in segments:
                j = ord(c) - 97
                a, b = (5, 2) if j == 6 else (j, (j + 1) % 6)
                cv.line(frame, vertices[a], vertices[b], (255, 255, 255), 4)
        q = dict(
            unit="V",
            x=16,
            y=10,
            left=0,
            right=180,
            digits=4,
            places=0,
            led=True,
            bar=False,
            slant=0,
            width=24,
            pitch=40,
            height=60,
            dot=[88, 70],
        )
        self.assertEqual(Reader(q, frame.shape).read(frame)[0], "1234")
        self.assertEqual(calibrate(frame, (0, 0, 180, 80))[0]["places"], 0)
        q["places"] = 2
        with self.assertRaises(ValueError):
            calibrate(frame * 0, (0, 0, 180, 80))
        reader = Reader(q, frame.shape)
        self.assertEqual(reader.read(frame)[1], "dot")
        cv.circle(frame, (88, 70), 3, (255, 255, 255), -1)
        auto = calibrate(frame, (0, 0, 180, 80))[0]
        self.assertEqual(Reader(auto, frame.shape).read(frame)[0], "12.34")
        self.assertEqual(reader.read(frame)[0], "12.34")
        self.assertEqual(reader.read(frame * 0)[1], "contrast")
        q["x"] = -5
        with self.assertRaises(ValueError):
            Reader(q, frame.shape)

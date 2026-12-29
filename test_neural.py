import unittest
import numpy as np
from line_reader import ALPHABET, decode_line, decide, MODEL, views


class TestLine(unittest.TestCase):
    def test_confirmation(self):
        from read_meter import confirm_next

        row = [5, 0.25, "1.2", "ok", 0.99, "3", "ok", 0.8]
        channels = [{"confirm": True}, {}]
        self.assertEqual(confirm_next(row, row, channels), row)
        for following in (None, [6, 0.30, "1.3", "ok", 1.0]):
            self.assertEqual(
                confirm_next(row, following, channels),
                [5, 0.25, "", "unconfirmed", 0.99, "3", "ok", 0.8],
            )

    def test_repeat_and_sign(self):
        text = "-.000"
        ids = [ALPHABET.index(k) for k in "--..0_0_0"]
        logits = np.zeros((len(ALPHABET), len(ids)))
        logits[ids, np.arange(len(ids))] = 20
        self.assertEqual(decode_line(logits)[0], text)
        self.assertEqual(decide([(text, 0.99)] * 3)[0], text)

    def test_reject(self):
        for text in ["", "1.2.3", "2-11", "11", "123."]:
            self.assertEqual(decide([(text, 1.0)] * 3)[1], "format")
        self.assertEqual(decide([("0.12", 1.0), ("012", 1.0)])[1], "disagree")
        self.assertEqual(decide([("0.12", 0.9)] * 3)[1], "uncertain")

    def test_flat_input(self):
        for img in views(np.full((12, 55, 3), 100, np.uint8)):
            self.assertTrue(np.isfinite(img).all())
            self.assertEqual(img.shape, (40, 160))

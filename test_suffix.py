"""Regression tests for detection boxes that cut off trailing digits."""
import unittest
from unittest.mock import patch

import numpy as np

from tracker import QuadLineReader, read_quad_crop


class SuffixTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((80, 260, 3), np.uint8)
        self.quad = np.float32([[10, 10], [160, 10], [160, 60], [10, 60]])

    def check(self, text, wide, near, *more):
        original = self.quad.copy()
        reader = QuadLineReader(dict(quad=self.quad, generation=3), self.frame)
        with patch("tracker.read_crop", return_value=(text, "ok", 0.999)), patch(
            "tracker.predict", side_effect=[[(v, 0.9) for v in view] for view in (wide, near, *more, [])]
        ):
            result = reader.read(self.frame)
        np.testing.assert_array_equal(self.quad, original)
        return result[:2]

    def test_decimal_and_fraction(self):
        for text, wide, near in [
            ("208", ["208.1", "2081", "208"], ["208.", "208.", "208.1"]),
            ("-0.46", ["-0.465"] * 3, ["-0.465"] * 3),
            ("03876", ["03876.7"] * 3, ["038767"] * 3),
        ]:
            self.assertEqual(self.check(text, wide, near), ("", "truncated"))

    def test_clutter_and_inconsistent_suffix(self):
        for wide, near in [
            (["123-"] * 3, []),
            (["1234", "1235", "123"], []),
            (["1234"] * 3, ["1234", "123", "123"]),
            (["1234"] * 3, ["1235"] * 3),
            (["1245"] * 3, []),
        ]:
            self.assertEqual(self.check("123", wide, near), ("123", "ok"))

    def test_deep_cut_needs_consistent_alternative(self):
        for candidate in ("2433", "248", "248.3"):
            self.assertEqual(
                self.check("243", ["243"] * 3, [candidate] * 3, [candidate] * 2),
                ("", "truncated"),
            )
        for wide, confirm in [
            (["248"] * 2, ["248"] * 3),
            (["248"] * 3, ["248", "243", "243"]),
            (["288"] * 3, ["288"] * 3),
            (["243-"] * 3, ["243-"] * 3),
            (["24345"] * 3, ["24345"] * 3),
        ]:
            self.assertEqual(self.check("243", ["243"] * 3, wide, confirm), ("243", "ok"))

    def test_no_extra_inference_for_legacy_or_rejected_values(self):
        for third, result in [(False, ("123", "ok", 1)), (True, ("", "format", 0))]:
            with patch("tracker.read_crop", return_value=result), patch("tracker.predict") as probe:
                self.assertEqual(read_quad_crop(self.frame, self.quad, self.frame, third=third), result)
                probe.assert_not_called()


if __name__ == "__main__":
    unittest.main()

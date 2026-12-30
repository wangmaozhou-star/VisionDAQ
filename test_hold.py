"""Forward-filled output is separate from raw measurement and confirmation."""
import csv
from pathlib import Path
import tempfile
import unittest

from read_meter import hold_last, save_csv, _apply_window


class HoldTests(unittest.TestCase):
    def test_independent_sources_and_resume(self):
        rows = [
            [0, 0, "", "contrast", 0, "0.00", "ok", 1],
            [1, .1, "-02.0", "ok", 1, "", "transient", .8],
            [2, .2, "", "truncated", .99, "", "pattern", .4],
            [3, .3, "", "uncertain", .7, "1.03", "ok", .99],
            [4, .4, "10.1", "ok", .98, "", "unconfirmed", .8],
        ]
        result = list(hold_last(iter(rows), 2))
        self.assertEqual([r[-2:] for r in result], [["", 0], [1, 0], [1, 0], [1, 3], [4, 3]])
        self.assertEqual(result[0][2], "")
        self.assertEqual(result[2][2:8], ["-02.0", "held:truncated", "", "0.00", "held:pattern", ""])
        self.assertEqual(result[4][2:8], ["10.1", "ok", .98, "1.03", "held:unconfirmed", ""])
        self.assertEqual([r[:2] for r in rows], [r[:2] for r in result])
        self.assertEqual(rows[2][2:5], ["", "truncated", .99])
        self.assertEqual(next(hold_last([rows[2]], 2))[-2:], ["", ""])

    def test_ghost_removed_before_holding(self):
        channels = [dict(temporal="transient_gate")]
        items = [([i, i / 30, s, "ok", 1], [None]) for i, s in enumerate(("123", "188", "123"))]
        middle = _apply_window(*items, channels)
        rows = list(hold_last([items[0][0], middle, items[2][0]], 1))
        self.assertEqual(rows[1][2:], ["123", "held:transient", "", 0])
        self.assertEqual(rows[2][2:], ["123", "ok", 1, 2])

    def test_raw_export_stays_compatible(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "raw.csv"
            save_csv(p, [{"unit": "A"}], [[0, 0, "123", "ok", 1], [1, .1, "", "dot", 0]])
            with p.open() as f:
                data = list(csv.reader(f))
            self.assertEqual(data[0], ["frame", "time_s", "A", "A_status", "A_margin"])
            self.assertEqual(data[2][2:], ["", "dot", "0"])

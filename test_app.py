"""Integration tests using local samples and a hidden Tk window."""

import csv
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from app import App, ROOT, tk, filedialog
from sampling import testframes, extra


@unittest.skipUnless(
    (ROOT / "samples/coin.mp4").exists() and (ROOT / "samples/test.mov").exists(),
    "run fetch.py first",
)
class TestApp(unittest.TestCase):
    def setUp(self):
        w = self.w = tk.Tk()
        w.withdraw()
        self.errors = []
        w.report_callback_exception = lambda kind, e, t: self.errors.append(str(e))
        self.a = App(w)
        w.update()

    def tearDown(self):
        self.a.cap.release()
        self.w.destroy()
        self.assertEqual(self.errors, [])

    def extract(self):
        a = self.a
        with patch("app.messagebox.showerror", side_effect=AssertionError):
            a.process()
            deadline = time.monotonic() + 90
            while a.busy and time.monotonic() < deadline:
                self.w.update()
                time.sleep(0.01)
            self.assertFalse(a.busy)
            self.assertEqual(len(a.rows), a.n)

    @unittest.skipUnless(
        (ROOT / "out/neural/reader.onnx").exists(), "export neural model first"
    )
    def test_neural_video(self):
        self.check_network(False)

    @unittest.skipUnless((ROOT / "out/gen2/reader.onnx").exists(), "export gen2 first")
    def test_gen2_video(self):
        self.check_network(True)

    def check_network(self, second):
        a = self.a
        a.open(ROOT / "samples/test.mov", [])
        a.neural.set(True)
        a.second.set(second)
        a.confirm.set(True)

        def event(x, y):
            return SimpleNamespace(x=a.ox + x * a.s, y=a.oy + y * a.s)

        a.begin(event(243, 220))
        a.end(event(602, 355))
        self.assertIn("line", a.channels[0])
        self.assertEqual(a.channels[0]["second"], second)
        self.extract()
        self.assertTrue(any(r[2] for r in a.rows))
        self.assertTrue(all(len(r) == 5 for r in a.rows))
        self.assertEqual(a.rows[-1][2], "")

    def test_no_preset(self):
        a = self.a
        a.open(ROOT / "samples/coin.mp4", [])

        def event(x, y):
            return SimpleNamespace(x=a.ox + x * a.s, y=a.oy + y * a.s)

        a.begin(event(75, 94))
        a.end(event(189, 162))
        self.assertEqual(a.value["text"], "2.75")
        self.extract()
        checks = []
        for name, indices in [("labels.csv", testframes), ("extra.csv", extra)]:
            with (ROOT / name).open() as f:
                refs = next(r[2].split() for r in csv.reader(f) if r[0] == "coin")
            checks.extend((i, s[0] + "." + s[1:]) for i, s in zip(indices(a.n), refs))
        result = [(a.rows[i][2], ref) for i, ref in checks]
        print(
            "auto ROI",
            len(checks),
            "match",
            sum(x == r for x, r in result),
            "missing",
            sum(not x for x, r in result),
            "wrong",
            [(x, r) for x, r in result if x and x != r],
        )
        self.assertEqual(len(checks), 64)
        self.assertTrue(all(not x or x == r for x, r in result))
        self.assertGreater(sum(x == r for x, r in result), 50)
        a.vars["width"].set(14)
        self.assertFalse(a.rows)

    def test_dual(self):
        a = self.a
        self.assertFalse(a.channels)

        def event(x, y):
            return SimpleNamespace(x=a.ox + x * a.s, y=a.oy + y * a.s)

        a.begin(event(210, 205))
        a.end(event(630, 510))
        self.assertEqual([q["places"] for q in a.channels], [2, 2])
        self.extract()
        self.assertEqual(len(a.rows), 751)
        self.assertFalse(a.rows[497][5])
        self.assertEqual(sum(bool(r[5]) for r in a.rows), 748)
        a.select(1)
        a.jump(SimpleNamespace(x=60 + a.times[350] * a.dx))
        self.assertEqual(a.i, 350)
        self.assertTrue(a.hold.get())
        source = max(i for i in range(497) if a.rows[i][5])
        a.seek(497)
        self.assertEqual(a.display_rows[497][5], a.rows[source][5])
        self.assertIn(f"沿用第 {source} 帧", a.status["text"])
        self.assertIn(f"{a.times[497]-a.times[source]:.3f} 秒", a.status["text"])
        self.assertEqual(a.value["text"], a.rows[source][5])
        self.assertTrue(any(a.chart.itemcget(i, "fill") == "#ffac54" for i in a.chart.find_all()))
        a.hold.set(False)
        self.assertEqual(a.value["text"], "—")
        self.assertFalse(a.display_rows[497][5])
        a.hold.set(True)
        self.assertEqual(a.value["text"], a.rows[source][5])
        with tempfile.TemporaryDirectory() as d:
            path = d + "/result.csv"
            with patch.object(filedialog, "asksaveasfilename", return_value=path):
                a.export()
            with open(path) as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 751)
            self.assertEqual((rows[0]["CH1"], rows[0]["CH2"]), ("5.09", "0.02"))
            self.assertEqual(rows[497]["CH2_source_frame"], str(source))
            self.assertEqual(rows[497]["CH2"], rows[source]["CH2"])
            self.assertEqual(rows[497]["CH2_status"], "held:" + a.rows[497][6])
            self.assertEqual(rows[497]["CH2_margin"], "")
        a.add()
        self.assertFalse(a.zoom)
        a.select(0)
        a.remove()
        self.assertEqual(a.channels[0]["unit"], "CH2")


if __name__ == "__main__":
    unittest.main()

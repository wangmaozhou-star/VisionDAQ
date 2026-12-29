"""CPU regressions for the phase 5 opt-in paths."""

import json
import unittest
from unittest.mock import patch
import numpy as np
from app import App, tk
from line_reader import read_crop, views, session
from locator import locate_lines
from read_meter import make_reader, ROOT
from phase5_auto import select


class Phase5Tests(unittest.TestCase):
    def test_legacy_and_generation(self):
        shape = (60, 180, 3)
        for g in (1, 2, 3):
            reader = make_reader(dict(line=(0, 0, 160, 40), generation=g), shape)
            self.assertEqual((reader.second, reader.third), (g >= 2, g == 3))
        self.assertIsNot(session(True), session(True, True))
        with self.assertRaises(ValueError):
            make_reader(dict(line=(0, 0, 160, 40), generation=4), shape)

    def test_compact_safety(self):
        image = np.random.default_rng(42).integers(0, 256, (40, 160), dtype=np.uint8)
        a, b = list(views(image, True)), list(views(image, True, True))
        self.assertEqual(len(b), 3)
        np.testing.assert_array_equal(a[0], b[0])
        self.assertFalse(np.array_equal(a[-1], b[-1]))
        for values, reason in [
            ([("12.3", 0.98)] * 3, "uncertain"),
            ([("12.3", 1.0)] * 2 + [("123", 1.0)], "disagree"),
            ([("12.", 1.0)] * 3, "format"),
        ]:
            with patch("line_reader.predict", return_value=values) as fn:
                self.assertEqual(
                    read_crop(image, third=True, auto=True)[:2], ("", reason)
                )
                self.assertTrue(fn.call_args.kwargs["compact"])

    def test_no_tiles_on_blank(self):
        for level in (0, 114, 255):
            self.assertEqual(
                locate_lines(np.full((720, 1280, 3), level, np.uint8), enhance=True), []
            )

    def test_tiles_coordinates_and_nms(self):
        def det(x, y):
            return dict(
                quad=[[x, y], [x + 100, y], [x + 100, y + 36], [x, y + 36]],
                bbox=[x, y, x + 100, y + 36],
                score=0.9,
                ori=0,
            )

        # 1000x600 frame, 560x360 tiles, centered on row y=300.
        with patch(
            "locator.decode_heatmap",
            side_effect=[
                [det(450, 282)],
                [det(450, 162), det(80, 162)],
                [det(360, 162)],
            ],
        ):
            result = locate_lines(np.zeros((600, 1000, 3), np.uint8), enhance=True)
        self.assertEqual(
            [d["bbox"][:2] for d in result], [[80, 282], [450, 282], [800, 282]]
        )

    def test_filtered_worklist(self):
        jobs = json.loads((ROOT / "out/phase5/inputs.json").read_text())
        self.assertEqual(set(jobs), {"videos", "stills"})
        self.assertEqual(len(jobs["stills"]), 668)
        self.assertTrue(
            all(type(i) is int for ids in jobs["videos"].values() for i in ids)
        )
        self.assertTrue(all(isinstance(s, str) for s in jobs["stills"]))
        self.assertEqual(
            select(np.zeros((480, 640, 3), np.uint8), "sample", 3)[0],
            dict.fromkeys(["sampleL", "sampleM", "sampleR"]),
        )

    def test_relock_cannot_claim_peer(self):
        from tracker import QuadLineReader, snapshot_peers

        im = np.zeros((180, 280, 3), np.uint8)
        q = np.float32([[50, 35], [210, 35], [210, 75], [50, 75]])
        readers = [
            QuadLineReader(dict(quad=q + [0, y], track=True), im) for y in (0, 60)
        ]
        snapshot_peers(readers)
        t = readers[1].tracker
        t.lost_patience = 1
        with (
            patch("tracker.locate_lines", return_value=[dict(quad=q)]),
            patch("tracker.read_crop", return_value=("123", "ok", 1.0)) as read,
        ):
            self.assertFalse(t.feedback(im, "uncertain"))
            read.assert_not_called()
            snapshot_peers([readers[1]])
            self.assertTrue(t.feedback(im, "uncertain"))

    def test_gui_gen3(self):
        w = tk.Tk()
        w.withdraw()
        a = App(w)
        try:
            a.open(ROOT / "samples/test.mov", [])
            a.neural.set(True)
            a.third.set(True)
            a.tgate.set(True)
            a.auto_locate()
            self.assertTrue(a.channels)
            for q in a.channels:
                self.assertEqual(q["generation"], 3)
                self.assertEqual(q["temporal"], "transient_gate")
                reader = make_reader(q, a.frame)
                self.assertTrue(reader.third)
                self.assertEqual(len(reader.read(a.frame)), 3)
        finally:
            a.cap.release()
            w.destroy()


if __name__ == "__main__":
    unittest.main()

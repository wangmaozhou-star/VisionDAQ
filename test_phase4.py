"""Phase 4 regression tests: rotation, multi-row, empty/non-7seg frames, fast changes, tracking recovery, and UI integration."""

import csv
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np

from app import App, filedialog, tk
from line_reader import SECOND, decide, predict
from locator import LOCATOR_ONNX, locate_lines, quad_iou, warp_line_quad
from read_meter import ROOT, scan
from synth import render as synth_render
from tracker import QuadLineReader, QuadTracker, _roi_norm_gray, apply_temporal_policy


@unittest.skipUnless(
    LOCATOR_ONNX.exists() and SECOND.exists(),
    "Phase 4 locator.onnx and gen2 reader.onnx required",
)
class TestPhase4(unittest.TestCase):
    def test_empty_and_non_7seg_frames(self):
        # Blank frame and synthetic sans-serif text frame must produce zero valid readings
        blank = np.full((360, 640, 3), 120, dtype=np.uint8)
        dets_blank = locate_lines(blank, score_thresh=0.35)
        self.assertEqual(len(dets_blank), 0)

        text_im = np.full((360, 640, 3), 230, dtype=np.uint8)
        cv.rectangle(text_im, (120, 80), (520, 260), (20, 20, 25), 4)
        cv.putText(text_im, "100.0 C", (165, 195), cv.FONT_HERSHEY_SIMPLEX, 2.2, (20, 20, 20), 4, cv.LINE_AA)
        dets_text = locate_lines(text_im, score_thresh=0.35)
        ok_reads = 0
        for d in dets_text:
            crop = warp_line_quad(text_im, d["quad"])
            if crop is not None:
                val, st, _ = decide(predict(crop, second=True))
                if st == "ok":
                    ok_reads += 1
        self.assertEqual(ok_reads, 0)

    def test_temporal_fast_step_vs_transition_and_flicker(self):
        # Construct crisp patches A and B, plus half-faded transition patch M = 0.5*(A+B)
        pA = np.zeros((40, 160), np.float32)
        pA[8:32, 30:55] = 1.0
        pB = np.zeros((40, 160), np.float32)
        pB[8:32, 95:125] = 1.0
        pM = 0.5 * (pA + pB)

        # 1) Crisp step change A, A, B, B must keep ALL 4 readings intact!
        step_seq = [
            dict(value="1.23", status="ok", score=0.99, patch=pA),
            dict(value="1.23", status="ok", score=0.99, patch=pA),
            dict(value="4.56", status="ok", score=0.99, patch=pB),
            dict(value="4.56", status="ok", score=0.99, patch=pB),
        ]
        res_step = apply_temporal_policy(step_seq, policy="transient_gate", trans_thresh=0.16)
        self.assertEqual([r[0] for r in res_step], ["1.23", "1.23", "4.56", "4.56"])

        # 2) Half-faded LCD transition frame (A, M_read_as_A, B) must reject ONLY the middle frame as transient!
        trans_seq = [
            dict(value="1.23", status="ok", score=0.99, patch=pA),
            dict(value="1.23", status="ok", score=0.99, patch=pM),
            dict(value="4.56", status="ok", score=0.99, patch=pB),
        ]
        res_trans = apply_temporal_policy(trans_seq, policy="transient_gate", trans_thresh=0.16)
        self.assertEqual([r[0] for r in res_trans], ["1.23", "", "4.56"])
        self.assertEqual(res_trans[1][1], "transient")

        # 3) Single-frame isolated flicker (A, X, A) must reject ONLY the middle frame as transient!
        flicker_seq = [
            dict(value="1.23", status="ok", score=0.99, patch=pA),
            dict(value="9.99", status="ok", score=0.99, patch=pA),
            dict(value="1.23", status="ok", score=0.99, patch=pA),
        ]
        res_flick = apply_temporal_policy(flicker_seq, policy="transient_gate", trans_thresh=0.16)
        self.assertEqual([r[0] for r in res_flick], ["1.23", "", "1.23"])
        self.assertEqual(res_flick[1][1], "transient")

    def test_rotation_90_and_tracking_recovery(self):
        # Synthetic high-contrast meter with minus sign, leading zero, and decimal ("-0.018")
        im, meta = synth_render(1, seed=123, panel=True)
        canvas = np.full((360, 480, 3), 50, np.uint8)
        ph, pw = im.shape[:2]
        small = cv.resize(im, (240, max(48, round(ph * 240.0 / pw))))
        sh, sw = small.shape[:2]
        canvas[110 : 110 + sh, 120 : 120 + sw] = small

        # Rotate 90° CW (same orientation as rec.avi!)
        rot_canvas = cv.rotate(canvas, cv.ROTATE_90_CLOCKWISE)
        dets_rot = locate_lines(rot_canvas, score_thresh=0.30)
        self.assertGreaterEqual(len(dets_rot), 1)
        self.assertEqual(dets_rot[0]["ori"], 1)
        self.assertTrue(75.0 <= dets_rot[0]["angle_deg"] <= 105.0)
        crop = warp_line_quad(rot_canvas, dets_rot[0]["quad"])
        self.assertIsNotNone(crop)
        val, st, _ = decide(predict(crop, second=True))
        self.assertEqual(val, meta["target"])

        # Test tracking across camera translation + occlusion + sudden jump recovery
        dets0 = locate_lines(canvas, score_thresh=0.30)
        self.assertGreaterEqual(len(dets0), 1)
        reader = QuadLineReader(
            dict(quad=dets0[0]["quad"], second=True, track=True, relocate=True),
            canvas,
        )
        v0, st0, _ = reader.read(canvas)
        self.assertEqual(v0, meta["target"])

        # Translate frame by (+18, +14) px smoothly in 3 steps
        for dx, dy in [(6, 5), (12, 10), (18, 14)]:
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            shifted = cv.warpAffine(canvas, M, (canvas.shape[1], canvas.shape[0]), borderValue=(50, 50, 50))
            v_s, st_s, _ = reader.read(shifted)
        self.assertEqual(v_s, meta["target"])

        # Simulate complete occlusion for 12 frames followed by sudden jump (+55, -30) -> loss re-detection
        black = np.zeros_like(canvas)
        for _ in range(12):
            reader.read(black)
        M_jump = np.float32([[1, 0, 55], [0, 1, -30]])
        jumped = cv.warpAffine(canvas, M_jump, (canvas.shape[1], canvas.shape[0]), borderValue=(50, 50, 50))
        v_j = ""
        for _ in range(13):
            v_j, _, _ = reader.read(jumped)
            if v_j == meta["target"]:
                break
        self.assertEqual(v_j, meta["target"])

    @unittest.skipUnless((ROOT / "samples/test.mov").exists(), "test.mov required")
    def test_multirow_auto_locate_and_app_workflow(self):
        w = tk.Tk()
        w.withdraw()
        errors = []
        w.report_callback_exception = lambda kind, e, t: errors.append(str(e))
        a = App(w)
        try:
            a.open(ROOT / "samples/test.mov", [])
            a.tgate.set(True)
            a.track.set(True)
            a.auto_locate()
            self.assertGreaterEqual(len(a.channels), 1)
            self.assertTrue(all("quad" in q for q in a.channels))
            self.assertEqual(a.channels[0]["temporal"], "transient_gate")
            with patch("app.messagebox.showerror", side_effect=AssertionError):
                a.process()
                deadline = time.monotonic() + 90
                while a.busy and time.monotonic() < deadline:
                    w.update()
                    time.sleep(0.01)
                self.assertFalse(a.busy)
                self.assertEqual(len(a.rows), 751)
            # Verify strictly monotonic timestamps and substantial valid readings on auto-located dual channels
            times = [r[1] for r in a.rows]
            self.assertTrue(all(times[i] < times[i + 1] for i in range(len(times) - 1)))
            self.assertGreater(sum(bool(r[2]) for r in a.rows), 300)
            if len(a.channels) >= 2:
                self.assertGreater(sum(bool(r[5]) for r in a.rows), 300)
            with tempfile.TemporaryDirectory() as d:
                out_csv = str(Path(d) / "auto_test.csv")
                with patch.object(filedialog, "asksaveasfilename", return_value=out_csv):
                    a.export()
                with open(out_csv, encoding="utf8") as f:
                    csv_rows = list(csv.DictReader(f))
                self.assertEqual(len(csv_rows), 751)
                self.assertIn("CH1", csv_rows[0])
                self.assertIn("CH1_status", csv_rows[0])
        finally:
            a.cap.release()
            w.destroy()
            self.assertEqual(errors, [])


if __name__ == "__main__":
    unittest.main()

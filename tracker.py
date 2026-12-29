"""Video local quad tracking, loss re-detection, and physics-based transient frame rejection."""

from collections import Counter, deque
import cv2 as cv
import numpy as np

from line_reader import luminance, predict, read_crop
from locator import canonicalize_quad, locate_lines, quad_iou, warp_line_quad


def _suffix_risk(frame, quad, text, pad_x, pad_y):
    """Veto only. Extra digits outside the detection may belong to another display."""
    prefix = text.replace(".", "")
    digits = len(prefix.lstrip("-"))

    def probe(width, threshold=0.5):
        q = canonicalize_quad(quad).copy()
        q[1:3] += (q[1:3] - q[[0, 3]]) * (width / digits)
        crop = warp_line_quad(frame, q, pad_x, pad_y)
        if crop is None:
            return []
        return [s for s, confidence in predict(crop, True, third=True, compact=True)
                if confidence >= threshold]

    # Different views can agree on the next digit but miss its decimal point.
    def extra(s):
        stripped = s.replace(".", "")
        if s.count(".") <= 1 and stripped.startswith(prefix):
            tail = stripped[len(prefix):]
            if tail.isdigit():
                return tail[0]
        return None

    votes = Counter(d for s in probe(1.0) if (d := extra(s)) is not None)
    if votes and max(votes.values()) >= 2:
        digit = votes.most_common(1)[0][0]
        # At a shorter distance a decimal point may be visible before the digit.
        if sum(extra(s) == digit or ("." not in text and s == text + ".")
               for s in probe(2 / 3)) >= 2:
            return True

    # A deeply clipped digit can look like a different final digit. Demand
    # a stable alternative across two wider crops, never emit that alternative.
    wide = probe(1.5, 0.8)
    if len(wide) != 3 or len(set(wide)) != 1:
        return False
    candidate = wide[0]
    alt = candidate.replace(".", "")
    if (candidate.count(".") > 1 or candidate.endswith(".")
            or alt == prefix or not alt.startswith(prefix[:-1])):
        return False
    tail = alt[len(prefix) - 1:]
    if not tail.isdigit() or len(tail) > 2:
        return False
    return probe(1.25, 0.8).count(candidate) >= 2



def read_quad_crop(frame, quad, crop, second=True, third=False, pad_x=0.04, pad_y=0.01):
    value, status, score = read_crop(crop, second, third=third, auto=True)
    if third and value and _suffix_risk(frame, quad, value, pad_x, pad_y):
        return "", "truncated", score
    return value, status, score


def _roi_norm_gray(crop):
    """Compact 40x160 contrast-normalized gray patch for pixel-level transition measurement."""
    g = luminance(crop, second=True)
    im = cv.resize(g, (160, 40), interpolation=cv.INTER_AREA).astype(np.float32)
    lo, hi = np.percentile(im, [5, 95])
    span = max(float(hi - lo), 15.0)
    im = (im - lo) / span
    return cv.GaussianBlur(im, (5, 5), 1.0)


def transition_score(prev_patch, curr_patch, next_patch):
    """Measure whether curr_patch is mid-transition between prev_patch and next_patch.

    On a steady frame or crisp step transition, curr matches at least one neighbor
    so min(diff_prev, diff_next) is small. On a half-lit LCD/LED refresh transition,
    curr differs locally from BOTH prev and next, so min(diff_prev, diff_next) spikes.
    """
    if prev_patch is None or next_patch is None or curr_patch is None:
        return 0.0
    dp = float(np.percentile(np.abs(curr_patch - prev_patch), 99))
    dn = float(np.percentile(np.abs(curr_patch - next_patch), 99))
    return min(dp, dn)


def apply_temporal_policy(records, policy="none", trans_thresh=0.14):
    """Apply temporal reliability policy to a sequence of per-frame dicts.

    Each record has keys: value, status, score, patch (optional 40x160 float32 smoothed patch).
    Never substitutes a neighbor's value or timestamp; only accepts or rejects with reason.
    Returns list of (value, status, score).
    """
    n = len(records)
    out = []
    for i, rec in enumerate(records):
        val, status, score = rec["value"], rec["status"], rec["score"]
        if not val or policy == "none":
            out.append((val, status, score))
            continue

        prev_val = records[i - 1]["value"] if i > 0 else ""
        next_val = records[i + 1]["value"] if i + 1 < n else ""

        if policy == "confirm_next":
            if i + 1 >= n or next_val != val:
                out.append(("", "unconfirmed", score))
            else:
                out.append((val, status, score))
        elif policy == "confirm_both":
            if i == 0 or i + 1 >= n or prev_val != val or next_val != val:
                out.append(("", "unconfirmed", score))
            else:
                out.append((val, status, score))
        elif policy == "transient_gate":
            # 1) Single-frame isolated flicker: A -> B -> A
            if prev_val and next_val and prev_val == next_val and val != prev_val:
                out.append(("", "transient", score))
                continue
            # 2) Boundary half-lit refresh frame: value changes across (i-1, i, i+1) AND pixels sit mid-fade
            at_boundary = (i > 0 and prev_val != val) or (i + 1 < n and next_val != val)
            if at_boundary and i > 0 and i + 1 < n:
                ts = transition_score(
                    records[i - 1].get("patch"),
                    rec.get("patch"),
                    records[i + 1].get("patch"),
                )
                if ts >= trans_thresh:
                    out.append(("", "transient", score))
                    continue
            out.append((val, status, score))
        else:
            raise ValueError(f"Unknown temporal policy: {policy}")
    return out


class QuadTracker:
    """Lightweight bezel-assisted local translation tracker with automatic re-lock on drift/loss."""

    def __init__(
        self,
        quad,
        frame,
        relocate_enabled=True,
        max_shift_ratio=0.35,
        lost_patience=12,
    ):
        self.quad = canonicalize_quad(quad).astype(np.float32)
        self.init_w = 0.5 * (
            float(np.linalg.norm(self.quad[1] - self.quad[0]))
            + float(np.linalg.norm(self.quad[2] - self.quad[3]))
        )
        self.init_h = 0.5 * (
            float(np.linalg.norm(self.quad[3] - self.quad[0]))
            + float(np.linalg.norm(self.quad[2] - self.quad[1]))
        )
        self.relocate_enabled = relocate_enabled
        self.max_shift_ratio = max_shift_ratio
        self.lost_patience = lost_patience
        self.bad_streak = 0
        self.relocations = 0
        self.peer_centers = ()
        self.frame_shape = frame.shape[:2]
        self._init_template(frame)

    def _window_box(self, q, shape, scale_x=0.35, scale_y=0.65, min_pad=14):
        H, W = shape[:2]
        x0, y0 = float(q[:, 0].min()), float(q[:, 1].min())
        x1, y1 = float(q[:, 0].max()), float(q[:, 1].max())
        bw, bh = max(20.0, x1 - x0), max(12.0, y1 - y0)
        mx = max(min_pad, round(scale_x * bw))
        my = max(min_pad, round(scale_y * bh))
        rx0 = max(0, int(round(x0)) - mx)
        ry0 = max(0, int(round(y0)) - my)
        rx1 = min(W, int(round(x1)) + mx)
        ry1 = min(H, int(round(y1)) + my)
        return rx0, ry0, rx1, ry1

    def _init_template(self, frame):
        H, W = frame.shape[:2]
        self.ref_quad = self.quad.copy()
        self.tpl_box = self._window_box(self.ref_quad, frame.shape, 0.32, 0.60, 14)
        tx0, ty0, tx1, ty1 = self.tpl_box
        tw, th = tx1 - tx0, ty1 - ty0
        if tw < 16 or th < 12:
            self.ref_tpl = None
            return
        # Work at compact scale (~100px wide) for <0.4ms CPU tracking
        self.work_scale = min(1.0, 96.0 / max(tw, 1))
        wt = max(12, round(tw * self.work_scale))
        ht = max(10, round(th * self.work_scale))
        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        self.ref_tpl = cv.resize(gray[ty0:ty1, tx0:tx1], (wt, ht), interpolation=cv.INTER_AREA)

        # Mask = 255 on bezel ring, 0 inside the digit reading quad so changing digits never pull tracking!
        mask = np.full((ht, wt), 255, dtype=np.uint8)
        sx = wt / max(tw, 1)
        sy = ht / max(th, 1)
        pts = np.stack(
            [(self.ref_quad[:, 0] - tx0) * sx, (self.ref_quad[:, 1] - ty0) * sy],
            axis=1,
        )
        cv.fillConvexPoly(mask, np.rint(pts).astype(np.int32), 0)
        # Fallback to full patch if bezel ring is too thin
        self.ref_mask = mask if (mask > 0).mean() >= 0.25 else None
        self.search_pad_x = max(18, round(self.max_shift_ratio * tw))
        self.search_pad_y = max(18, round(self.max_shift_ratio * th))

    def update(self, frame):
        """Track bezel translation via digit-masked normalized cross-correlation."""
        H, W = frame.shape[:2]
        if getattr(self, "ref_tpl", None) is None:
            self._init_template(frame)
            return self.quad.copy()

        tx0, ty0, tx1, ty1 = self.tpl_box
        sx0 = max(0, tx0 - self.search_pad_x)
        sy0 = max(0, ty0 - self.search_pad_y)
        sx1 = min(W, tx1 + self.search_pad_x)
        sy1 = min(H, ty1 + self.search_pad_y)

        gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        sw_orig, sh_orig = sx1 - sx0, sy1 - sy0
        ht, wt = self.ref_tpl.shape[:2]
        ws = max(wt, round(sw_orig * self.work_scale))
        hs = max(ht, round(sh_orig * self.work_scale))
        search = cv.resize(gray[sy0:sy1, sx0:sx1], (ws, hs), interpolation=cv.INTER_AREA)

        res = cv.matchTemplate(search, self.ref_tpl, cv.TM_CCOEFF_NORMED, mask=self.ref_mask)
        if not np.isfinite(res).any():
            return self.quad.copy()
        res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
        _, max_val, _, max_loc = cv.minMaxLoc(res)

        if max_val >= 0.55:
            pred_tx0 = sx0 + max_loc[0] / self.work_scale
            pred_ty0 = sy0 + max_loc[1] / self.work_scale
            dx = float(pred_tx0 - tx0)
            dy = float(pred_ty0 - ty0)
            if abs(dx) >= 1.2 or abs(dy) >= 1.2:
                new_q = self.ref_quad + np.array([dx, dy], np.float32)
                if (
                    (new_q[:, 0] >= 0).all()
                    and (new_q[:, 0] < W).all()
                    and (new_q[:, 1] >= 0).all()
                    and (new_q[:, 1] < H).all()
                ):
                    self.quad = new_q
                    # Re-anchor only when shift approaches search boundary
                    if abs(dx) >= 0.55 * self.search_pad_x or abs(dy) >= 0.55 * self.search_pad_y:
                        self._init_template(frame)
            else:
                self.quad = self.ref_quad.copy()
        return self.quad.copy()

    def feedback(self, frame, status, pad_x=0.04, pad_y=0.01, second=True, third=False):
        """Record recognition status; trigger full-frame re-detection if lost for lost_patience frames."""
        if status in ("ok", "truncated"):
            self.bad_streak = 0
            return False
        self.bad_streak += 1
        if not self.relocate_enabled or self.bad_streak < self.lost_patience:
            return False
        # Attempt full-frame re-lock onto nearest scale-compatible, self-verified detection
        dets = locate_lines(frame, score_thresh=0.35, enhance=third)
        self.bad_streak = 0
        if not dets:
            return False

        cur_c = self.quad.mean(0)
        max_jump = max(self.init_w, self.init_h) * 1.45
        best = None
        best_cost = 1e9
        for d in dets:
            dq = np.asarray(d["quad"], np.float32)
            dw = 0.5 * (float(np.linalg.norm(dq[1] - dq[0])) + float(np.linalg.norm(dq[2] - dq[3])))
            dh = 0.5 * (float(np.linalg.norm(dq[3] - dq[0])) + float(np.linalg.norm(dq[2] - dq[1])))
            if not (0.60 <= dw / max(self.init_w, 1.0) <= 1.65 and 0.60 <= dh / max(self.init_h, 1.0) <= 1.65):
                continue
            dist = float(np.linalg.norm(dq.mean(0) - cur_c))
            if dist > max_jump or dist >= best_cost:
                continue
            # A candidate owned by another row cannot relock this channel.
            # Ties are ambiguous. Peer positions are frozen at frame start.
            if any(np.linalg.norm(dq.mean(0) - peer) <= dist for peer in self.peer_centers):
                continue
            # Self-verify candidate quad actually decodes cleanly so we never jump onto clutter/adjacent meter
            crop_chk = warp_line_quad(frame, dq, pad_x=pad_x, pad_y=pad_y)
            if crop_chk is None:
                continue
            _, st_chk, _ = read_quad_crop(frame, dq, crop_chk, second, third, pad_x, pad_y)
            if st_chk == "ok":
                best_cost = dist
                best = dq

        if best is not None:
            self.quad = canonicalize_quad(best)
            self._init_template(frame)
            self.relocations += 1
            return True
        return False


class QuadLineReader:
    """LineReader variant operating on an oriented quad with optional local tracking + re-lock."""

    def __init__(self, q, frame_or_shape):
        self.quad = canonicalize_quad(q["quad"])
        self.second = q.get("second", True)
        self.third = q.get("generation") == 3
        self.track = q.get("track", False)
        self.relocate = q.get("relocate", self.track)
        self.pad_x = q.get("pad_x", 0.04)
        self.pad_y = q.get("pad_y", 0.01)
        self.tracker = None
        self.last_patch = None
        self.last_quad = self.quad.copy()
        if isinstance(frame_or_shape, np.ndarray) and frame_or_shape.ndim >= 2:
            if self.track:
                self.tracker = QuadTracker(
                    self.quad, frame_or_shape, relocate_enabled=self.relocate
                )

    def read_with_patch(self, frame):
        prev_q = self.last_quad.copy()
        if self.track:
            if self.tracker is None:
                self.tracker = QuadTracker(
                    self.quad, frame, relocate_enabled=self.relocate
                )
            cur_q = self.tracker.update(frame)
        else:
            cur_q = self.quad

        crop = warp_line_quad(frame, cur_q, pad_x=self.pad_x, pad_y=self.pad_y)
        if crop is None:
            val, status, score, patch = "", "format", 0.0, None
        else:
            val, status, score = read_quad_crop(
                frame, cur_q, crop, self.second, self.third, self.pad_x, self.pad_y
            )
            patch = _roi_norm_gray(crop)

        # Guard against foreground clutter (e.g. moving cables on bezel) pulling tracker off a valid reading
        if (
            self.tracker is not None
            and status not in ("ok", "truncated")
            and float(np.max(np.abs(cur_q - prev_q))) >= 1.0
        ):
            crop_prev = warp_line_quad(frame, prev_q, pad_x=self.pad_x, pad_y=self.pad_y)
            if crop_prev is not None:
                v_p, st_p, sc_p = read_quad_crop(
                    frame, prev_q, crop_prev, self.second, self.third, self.pad_x, self.pad_y
                )
                if st_p == "ok":
                    cur_q = prev_q
                    self.tracker.quad = prev_q.copy()
                    self.tracker._init_template(frame)
                    val, status, score, patch = v_p, st_p, sc_p, _roi_norm_gray(crop_prev)

        if self.tracker is not None:
            relocked = self.tracker.feedback(
                frame, status, pad_x=self.pad_x, pad_y=self.pad_y, second=self.second, third=self.third
            )
            if relocked:
                cur_q = self.tracker.quad.copy()
                crop2 = warp_line_quad(frame, cur_q, pad_x=self.pad_x, pad_y=self.pad_y)
                if crop2 is not None:
                    val, status, score = read_quad_crop(
                        frame, cur_q, crop2, self.second, self.third, self.pad_x, self.pad_y
                    )
                    patch = _roi_norm_gray(crop2)

        self.last_quad = cur_q.copy()
        self.last_patch = patch
        return val, status, score, patch

    def read(self, frame):
        val, status, score, _ = self.read_with_patch(frame)
        return val, status, score


def snapshot_peers(readers):
    """Assign nearest-channel ownership without depending on scan order."""
    centers = [(r, r.last_quad.mean(0)) for r in readers if isinstance(r, QuadLineReader)]
    for reader, _ in centers:
        if reader.tracker is not None:
            reader.tracker.peer_centers = tuple(c for other, c in centers if other is not reader)

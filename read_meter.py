"""Calibrated seven-segment reader. No training or interpolation."""

import csv
from pathlib import Path
import cv2 as cv
import numpy as np
import json

ROOT = Path(__file__).resolve().parent

codes = [
    "1111110",
    "0110000",
    "1101101",
    "1111001",
    "0110011",
    "1011011",
    "1011111",
    "1110000",
    "1111111",
    "1111011",
]
points = [(0.5, 0), (1, 0.25), (1, 0.75), (0.5, 1), (0, 0.75), (0, 0.25), (0.5, 0.5)]


def centers(q):
    return [
        (
            q["left"]
            + round(
                -q["left"]
                + q["x"]
                + i * q["pitch"]
                + u * q["width"]
                + (0.5 - v) * q["slant"]
            ),
            q["y"] + round(q["height"] * v + i * q.get("rise", 0)),
        )
        for i in range(q["digits"])
        for u, v in points
    ] + ([tuple(q["dot"])] if q["places"] else [])


class Reader:
    def __init__(self, q, shape):
        self.unit = q["unit"]
        self.led = q["led"]
        self.bar = q["bar"]
        self.places = q["places"]
        self.radius = r = max(1, round(q["height"] * 0.034))
        self.left, self.right = q["left"], q["right"]
        drift = round((q["digits"] - 1) * q.get("rise", 0))
        self.top = max(0, q["y"] + min(0, drift) - max(6, r))
        self.bottom = min(
            shape[0], q["y"] + max(0, drift) + q["height"] + max(6, r) + 1
        )
        pts = centers(q)
        if not (
            0 <= self.left < self.right <= shape[1]
            and all(
                self.left + r <= x < self.right - r
                and self.top + r <= y < self.bottom - r
                for x, y in pts
            )
        ):
            raise ValueError("采样点超出范围，请调整数字或小数点位置")
        dy, dx = np.mgrid[-r : r + 1, -r : r + 1]
        x, y = np.array(pts).T
        self.ix = x[:, None] - self.left + dx.ravel()
        self.iy = y[:, None] - self.top + dy.ravel()

    def read(self, frame):
        crop = frame[self.top : self.bottom, self.left : self.right]
        # A saturated channel alone can make a faint LED afterimage look lit.
        if self.led:
            z = 0.5 * (crop.max(axis=2) + crop.mean(axis=2))
        else:
            z = 255 - cv.cvtColor(crop, cv.COLOR_BGR2GRAY)
        lo, hi = np.percentile(z, [42, 94])
        vals = (np.percentile(z[self.iy, self.ix], 80, axis=1) - lo) / max(hi - lo, 1)
        margin = round(float(np.clip(np.min(np.abs(vals - 0.5)) * 2, 0, 1)), 3)
        if hi - lo < 20:
            return "", "contrast", margin
        if self.places and vals[-1] < 0.5:
            return "", "dot", margin
        bits = "".join(
            "1" if v > 0.5 else "0" for v in (vals[:-1] if self.places else vals)
        )
        digits = ""
        for i in range(0, len(bits), 7):
            k = bits[i : i + 7]
            if self.bar and k == "1110010":
                k = "1110000"
            if k not in codes:
                return "", "pattern", margin
            digits += str(codes.index(k))
        if margin < 0.24:
            return "", "transition", margin
        if self.places:
            digits = digits[: -self.places] + "." + digits[-self.places :]
        return digits, "ok", margin


def make_reader(q, shape):
    if "generation" in q and ("line" in q or "quad" in q):
        if q["generation"] not in (1, 2, 3):
            raise ValueError("Unsupported reader generation")
        q = dict(q, second=q["generation"] >= 2)
    if "quad" in q:
        from tracker import QuadLineReader

        return QuadLineReader(q, shape)
    if "line" in q:
        from line_reader import LineReader

        return LineReader(q, shape)
    return Reader(q, shape)


def confirm_next(row, following, channels):
    """Mark changes without substituting a neighbor's value or timestamp."""
    result = row.copy()
    for j, q in enumerate(channels):
        k = 2 + 3 * j
        if (
            q.get("confirm")
            and row[k]
            and (following is None or following[k] != row[k])
        ):
            result[k : k + 2] = ["", "unconfirmed"]
    return result


def _apply_window(prev_item, curr_item, next_item, channels):
    """Apply per-channel temporal rules (confirm_next / confirm_both / transient_gate) without value substitution."""
    from tracker import transition_score

    row, patches = curr_item
    result = row.copy()
    prev_row, prev_patches = prev_item if prev_item is not None else (None, None)
    next_row, next_patches = next_item if next_item is not None else (None, None)

    for j, q in enumerate(channels):
        k = 2 + 3 * j
        val = row[k]
        if not val:
            continue
        policy = q.get("temporal") or ("confirm_next" if q.get("confirm") else "none")
        if policy == "none":
            continue
        prev_val = prev_row[k] if prev_row is not None else ""
        next_val = next_row[k] if next_row is not None else ""

        if policy == "confirm_next":
            if next_row is None or next_val != val:
                result[k : k + 2] = ["", "unconfirmed"]
        elif policy == "confirm_both":
            if prev_row is None or next_row is None or prev_val != val or next_val != val:
                result[k : k + 2] = ["", "unconfirmed"]
        elif policy == "transient_gate":
            tau = float(q.get("trans_thresh", 0.16))
            if prev_val and next_val and prev_val == next_val and val != prev_val:
                result[k : k + 2] = ["", "transient"]
                continue
            at_boundary = (prev_row is not None and prev_val != val) or (
                next_row is not None and next_val != val
            )
            if at_boundary and prev_patches is not None and next_patches is not None:
                ts = transition_score(prev_patches[j], patches[j], next_patches[j])
                if ts >= tau:
                    result[k : k + 2] = ["", "transient"]
    return result


def scan(path, channels):
    c = cv.VideoCapture(str(path))
    try:
        if not c.isOpened():
            raise ValueError("无法打开视频")
        n = int(c.get(cv.CAP_PROP_FRAME_COUNT))
        fps = c.get(cv.CAP_PROP_FPS)
        i = 0
        need_window = any(
            q.get("confirm") or (q.get("temporal") and q.get("temporal") != "none")
            for q in channels
        )
        need_patch = any(q.get("temporal") == "transient_gate" for q in channels)
        prev_item = None
        curr_item = None
        while True:
            ok, a = c.read()
            if not ok:
                if i == 0 or i < n:
                    raise ValueError(f"视频解码在第 {i} 帧中断")
                break
            raw = c.get(cv.CAP_PROP_POS_MSEC)
            if not i:
                t0 = raw
                readers = [
                    make_reader(q, a if "quad" in q else a.shape) for q in channels
                ]
                prev = -1
            t = round((raw - t0) / 1000, 5)
            if not np.isfinite(t) or t <= prev:
                if fps <= 0:
                    raise ValueError("无法确定帧时间")
                t = round(prev + 1 / fps, 5) if i else 0
            prev = t

            if len(readers) > 1 and any("quad" in q for q in channels):
                from tracker import snapshot_peers
                snapshot_peers(readers)
            vals = []
            patches = []
            for q, u in zip(channels, readers):
                if need_patch and hasattr(u, "read_with_patch"):
                    v, st, sc, patch = u.read_with_patch(a)
                    vals.extend((v, st, sc))
                    patches.append(patch)
                else:
                    v, st, sc = u.read(a)
                    vals.extend((v, st, sc))
                    if need_patch and "line" in q:
                        from tracker import _roi_norm_gray

                        x, y, r_x, b_y = q["line"]
                        crop = a[y:b_y, x:r_x]
                        if q.get("rotate"):
                            crop = cv.rotate(crop, cv.ROTATE_90_COUNTERCLOCKWISE)
                        patches.append(_roi_norm_gray(crop))
                    else:
                        patches.append(None)

            row = [i, t] + vals
            item = (row, patches)
            if need_window:
                if curr_item is not None:
                    yield _apply_window(prev_item, curr_item, item, channels)
                prev_item = curr_item
                curr_item = item
            else:
                yield row
            i += 1
        if need_window and curr_item is not None:
            yield _apply_window(prev_item, curr_item, None, channels)
    finally:
        c.release()


def hold_last(rows, count):
    """Forward-fill after temporal filtering. Never feed held values into recognition."""
    last = [None] * count
    for row in rows:
        result = list(row)
        for j in range(count):
            k = 2 + 3 * j
            value, status = row[k:k + 2]
            if status == "ok" and value != "":
                last[j] = (value, row[0])
            elif value == "" and last[j] is not None:
                result[k:k + 3] = [last[j][0], "held:" + status, ""]
            result.append(last[j][1] if last[j] is not None else "")
        yield result


def save_csv(path, channels, rows, *, hold=False):
    with open(path, "w", newline="", encoding="utf8") as f:
        out = csv.writer(f)
        out.writerow(
            ["frame", "time_s"]
            + [q["unit"] + t for q in channels for t in ("", "_status", "_margin")]
            + ([q["unit"] + "_source_frame" for q in channels] if hold else [])
        )
        out.writerows(hold_last(rows, len(channels)) if hold else rows)


if __name__ == "__main__":
    (ROOT / "out").mkdir(exist_ok=True)
    for name, channels in json.loads((ROOT / "profiles.json").read_text()).items():
        path = ROOT / "samples" / (name + (".mov" if name == "test" else ".mp4"))
        save_csv(ROOT / "out" / (name + ".csv"), channels, scan(path, channels), hold=True)

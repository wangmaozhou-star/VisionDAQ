"""Infer seven-segment geometry from one cropped frame. No video metadata."""

import cv2 as cv
import numpy as np
from read_meter import Reader


def runs(row):
    return np.flatnonzero(np.diff(np.r_[0, row, 0])).reshape(-1, 2)


def bands(mask):
    H, W = mask.shape
    # Join narrow gaps between segments, keeping separate display rows apart.
    k = max(2, round(min(H, W) * 0.035))
    joined = cv.morphologyEx(
        mask, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_RECT, (1, k | 1))
    )
    stats = cv.connectedComponentsWithStats(joined)[2][1:]
    boxes = [
        (y, h, x, w)
        for x, y, w, h, a in stats
        if h >= max(14, H * 0.16)
        and 0.08 * h < w < min(W * 0.95, h * 2)
        and a > 0.07 * h * h
        and a < 0.87 * h * w
        and x > 0
        and x + w < W
    ]
    while boxes:
        y, h, x, w = max(boxes, key=lambda b: b[1])
        group = [q for q in boxes if abs(q[0] - y) < 0.13 * h and q[1] > 0.8 * h]
        boxes = [q for q in boxes if q not in group]
        yield round(np.median([q[0] for q in group])), round(
            np.median([q[1] for q in group])
        )


def strokes(mask, top, h):
    # Trace vertical strokes in two strips and estimate their common slope.
    tracks = []
    for v in (0.30, 0.70):
        y = top + round((h - 1) * v)
        for a, b in runs(mask[y]):
            if not (0.045 * h <= b - a <= 0.29 * h and a and b < mask.shape[1]):
                continue
            samples = []
            for j in range(y - round(0.08 * h), y + round(0.08 * h) + 1):
                for l, r in runs(mask[j]):
                    if abs(l + r - a - b) < 0.12 * h and 0.55 * (
                        b - a
                    ) <= r - l <= 1.5 * (b - a):
                        samples.append((j, (l + r - 1) / 2, r - l))
                        break
            if len(samples) >= 0.12 * h:
                tracks.append(np.array(samples))
    if len(tracks) < 2:
        return None
    s = -h * np.median([np.polyfit(t[:, 0], t[:, 1], 1)[0] for t in tracks])
    s = round(np.clip(s, -0.3 * h, 0.3 * h))
    size = np.median(np.concatenate(tracks)[:, 2])
    xs = sorted(
        np.median(t[:, 1] + s * ((t[:, 0] - top) / (h - 1) - 0.5))
        for t in tracks
        if 0.55 * size <= np.median(t[:, 2]) <= 1.55 * size
    )
    groups = []
    for x in xs:
        if not groups or x - groups[-1][0] > 0.09 * h:
            groups.append([])
        groups[-1].append(x)
    return np.array([np.mean(g) for g in groups]), s, size


def lattice(xs, h):
    # Every decimal digit lights at least one right-hand stroke.
    best = None
    for start in xs:
        for second in xs:
            p = second - start
            if not 0.38 * h < p < 1.45 * h:
                continue
            rights = [start, second]
            for i in range(2, 8):
                target = start + p * i
                match = xs[np.argmin(abs(xs - target))]
                if abs(match - target) > 0.105 * h:
                    break
                rights.append(match)
            p, r = np.polyfit(np.arange(len(rights)), rights, 1)
            gaps = [
                right - x
                for right in rights
                for x in xs
                if 0.32 * p < right - x < 0.8 * p and 0.19 * h < right - x < 0.85 * h
            ]
            if not gaps:
                continue
            w = np.median(gaps)
            residual = abs(xs[:, None] - np.r_[rights, np.array(rights) - w])
            err = residual.min(axis=1)
            count = sum(err < 0.08 * h)
            score = count - 0.32 * len(rights) - np.minimum(err / h, 0.08).sum()
            if count >= len(xs) * 0.78 and (best is None or score > best[0]):
                best = score, (round(r - w), round(p), round(w), len(rights))
    return best and best[1]


def decimal(m, mask, q, size):
    h = q["height"]
    bottom = q["y"] + h
    for i in range(q["digits"] - 1):
        right = q["x"] + i * q["pitch"] + q["width"] - q["slant"] / 2
        gap = q["pitch"] - q["width"]
        l = max(0, round(right + 0.55 * size))
        r = min(m.shape[1], round(right + gap - 0.45 * size))
        t = max(0, round(bottom - 0.55 * size))
        b = min(m.shape[0], round(bottom + 0.85 * size) + 1)
        patch = mask[t:b, l:r]
        if patch.size and patch.sum() / 255 >= max(2, 0.19 * size**2):
            yy, xx = np.where(patch)
            return [l + round(xx.mean()), t + round(yy.mean())], q["digits"] - i - 1
    return [q["x"] + q["width"], bottom], 0


def row_tilt(mask, q, size):
    # Estimate the baseline using lit horizontal bars, excluding the bezel.
    h = q["height"]
    n = q["digits"]
    span = round(h * 0.2)
    samples = []
    for i in range(n):
        for end in (0, 1):
            x = round(
                q["x"] + i * q["pitch"] + q["width"] / 2 + (0.5 - end) * q["slant"]
            )
            y = q["y"] + end * h
            radius = max(1, round(q["width"] * 0.15))
            top = max(0, y - span)
            patch = mask[top : y + span + 1, max(0, x - radius) : x + radius + 1]
            if not patch.size:
                continue
            bars = [
                (a + b - 1) / 2 + top - y
                for a, b in runs(patch.mean(1) > 127)
                if 0.5 * size <= b - a <= 1.6 * size and a and b < len(patch)
            ]
            if len(bars) == 1:
                samples.append((i, end, bars[0]))
    if len({i for i, _, _ in samples}) < 3 or len(samples) < 5:
        return
    # Jointly estimate inter-digit drift and top/bottom inset error.
    i, end, delta = np.array(samples).T
    design = np.column_stack((i, end, np.ones_like(i)))
    fit, _, rank, _ = np.linalg.lstsq(design, delta, rcond=None)
    slope, stretch, offset = fit
    if rank < 3 or max(abs(design @ fit - delta)) > 0.3 * size:
        return
    if 3 <= abs(slope) * (n - 1) <= 0.25 * h and abs(stretch) <= size:
        q["y"] += round(offset)
        q["height"] += round(stretch)
        q["rise"] = round(float(slope), 3)


def calibrate(frame, box):
    x, y, r, b = box
    # Retry inside the bezel if the original crop includes a dark border.
    candidates = []
    for f in (0, 0.06):
        dx, dy = round((r - x) * f), round((b - y) * f)
        rows = _detect(frame, (x + dx, y + dy, r - dx, b - dy), candidates)
        if rows:
            return rows
    raise ValueError("未找到稳定数字，请换清晰帧或缩小框选范围")


def _detect(frame, box, candidates):
    left, top, right, bottom = box
    a = frame[top:bottom, left:right]
    if min(a.shape[:2]) < 15:
        raise ValueError("请框住完整屏幕")
    result = []
    for led in (False, True):
        m = a.max(2) if led else 255 - cv.cvtColor(a, cv.COLOR_BGR2GRAY)
        _, mask = cv.threshold(m, 0, 255, cv.THRESH_OTSU)
        if mask.mean() > 128:
            continue
        for y, h in bands(mask):
            lines = strokes(mask, y, h)
            if not lines:
                continue
            xs, s, size = lines
            grid = lattice(xs, h)
            if not grid:
                continue
            x, p, w, n = grid
            inset = round((size - 1) * 0.45)
            q = dict(
                x=x,
                y=y + inset,
                height=h - 1 - 2 * inset,
                width=w,
                pitch=p,
                digits=n,
                slant=s,
                led=led,
                bar=True,
                unit="",
            )
            dot, q["places"] = decimal(m, mask, q, size)
            row_tilt(mask, q, size)
            q["dot"] = [left + dot[0], top + dot[1]]
            q["x"] += left
            q["y"] += top
            # Keep the bezel outside the reader's contrast histogram.
            q["left"] = max(left, q["x"] - round(0.55 * p))
            q["right"] = min(right, q["x"] + (n - 1) * p + w + round(0.55 * p))
            # A failed wider grid can expose a digit lost by bezel cropping.
            if any(
                other["digits"] > n
                and other["led"] == led
                and abs(other["y"] - q["y"]) < h * 0.25
                and abs(other["pitch"] - p) < p * 0.15
                for other in candidates
            ):
                continue
            candidates.append(q)
            try:
                value, status, _ = Reader(q, frame.shape).read(frame)
            except ValueError:
                continue
            if status in ("ok", "transition"):
                result.append(q)
    # Tilted digits may create two bands for one row. Prefer a fitted
    # baseline to a flat grid at the same position.
    result = [
        q
        for q in result
        if "rise" in q
        or not any(
            "rise" in other
            and abs(other["y"] - q["y"]) < q["height"] * 0.3
            and abs(other["x"] - q["x"]) < q["pitch"] * 0.25
            for other in result
        )
    ]
    result.sort(key=lambda q: q["y"])
    for i, q in enumerate(result):
        q["unit"] = f"CH{i+1}"
    return result

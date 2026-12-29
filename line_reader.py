"""CPU-only runtime for the exported VisionDAQ line network."""

from functools import lru_cache
from pathlib import Path
import re
import cv2 as cv
import numpy as np

ALPHABET = "_0123456789.-"
H, W = 40, 160
MODEL = Path(__file__).resolve().parent / "out/neural/reader.onnx"
SECOND = MODEL.parents[1] / "gen2/reader.onnx"


THIRD = MODEL.parents[1] / "phase5/reader.onnx"


def preprocess(crop):
    gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    im = cv.resize(gray, (W, H), interpolation=cv.INTER_AREA).astype(np.float32)
    return (im - im.mean()) / max(im.std(), 3.0)


@lru_cache(maxsize=4)
def session(second=False, third=False):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    return ort.InferenceSession(
        str(THIRD if third else SECOND if second else MODEL), opts, providers=["CPUExecutionProvider"]
    )


def decode_line(z):
    p = np.exp(z - z.max(0))
    p /= p.sum(0)
    chars = []
    scores = []
    last = 0
    for i, k in enumerate(p.argmax(0)):
        if k and k != last:
            chars.append(ALPHABET[k])
            scores.append(p[k, i])
        elif k:
            scores[-1] = max(scores[-1], p[k, i])
        last = k
    return "".join(chars), float(min(scores, default=0.0))


def luminance(crop, second=False):
    if crop.ndim == 2:
        return crop
    gray = cv.cvtColor(crop, cv.COLOR_BGR2GRAY)
    if second:
        peak = crop.max(2)
        # Highly saturated emitters can be dim in a weighted gray image.
        bright = (peak >= np.median(peak) + 50) & (peak - gray >= 75)
        if bright.mean() > 0.10 and np.percentile(gray, 90) - np.median(gray) < 0.5 * (
            np.percentile(peak, 90) - np.median(peak)
        ):
            return peak
    return gray


def views(crop, second=False, compact=False):
    gray = luminance(crop, second)
    h, w = gray.shape
    bg = float(np.median(gray))
    pads = [(0, 0), (0.05, 0.08), (0.12, 0.14)]
    if compact:
        pads = [(0, 0), (0.025, 0.04), (0.06, 0.09)]
    for x, y in pads:
        dx, dy = round(w * x), round(h * y)
        yield preprocess(
            cv.copyMakeBorder(gray, dy, dy, dx, dx, cv.BORDER_CONSTANT, value=bg)
        )


def decide(preds, threshold=0.95):
    text, score = preds[0]
    if (
        not re.fullmatch(r"-?(?:[0-9]*\.)?[0-9]+", text)
        or not 3 <= sum(c.isdigit() for c in text) <= 6
    ):
        return "", "format", score
    if any(s != text for s, _ in preds):
        return "", "disagree", score
    score = min(p for _, p in preds)
    if score < threshold:
        return "", "uncertain", score
    return text, "ok", score


def predict(crop, second=False, *, third=False, compact=False):
    x = np.stack(list(views(crop, second or third, compact)))[:, None]
    z = session(second, third).run(None, {"line": x})[0]
    return [decode_line(a) for a in z]


def read_crop(crop, second=True, *, third=False, auto=False):
    preds = predict(crop, second, third=third, compact=third and auto)
    return decide(preds, threshold=0.99 if third else 0.95)


class LineReader:
    def __init__(self, q, shape):
        self.box = x, y, r, b = q["line"]
        self.rotate = q.get("rotate", False)
        if not (0 <= x < r <= shape[1] and 0 <= y < b <= shape[0]):
            raise ValueError("Invalid line")
        self.second = q.get("second", False)
        self.third = q.get("generation") == 3
        session(self.second, self.third)

    def read(self, frame):
        x, y, r, b = self.box
        crop = frame[y:b, x:r]
        if self.rotate:
            crop = cv.rotate(crop, cv.ROTATE_90_COUNTERCLOCKWISE)
        return read_crop(crop, self.second, third=self.third)

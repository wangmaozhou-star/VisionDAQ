"""One hand-drawn screen box per clip. Only the first frame enters calibration."""

import json
from pathlib import Path
import cv2 as cv
import numpy as np
from calibrate import calibrate
from read_meter import scan, save_csv, centers, Reader
from sampling import extra, testframes
from evaluate import report

regions = {
    "coin.mp4": (75, 94, 189, 162),
    "rgb.mp4": (157, 288, 310, 380),
    "test.mov": (210, 205, 630, 510),
}
out = Path("out/auto")


def measure(path, box):
    name = path.stem
    cap = cv.VideoCapture(str(path))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError(path)
    channels = calibrate(frame, box)
    print(name, channels, flush=True)
    # Unit names only for matching existing reference columns.
    if len(channels) != (2 if name == "test" else 1):
        raise ValueError("unexpected channel count")
    x, y, r, b = box
    overlay = cv.resize(frame[y:b, x:r], None, fx=3, fy=3)
    for q, unit in zip(channels, "VA"):
        q["unit"] = unit
        for i, (u, v) in enumerate(centers(q)):
            cv.circle(
                overlay,
                ((u - x) * 3 + 1, (v - y) * 3 + 1),
                3,
                (0, 190, 255) if i == 7 * q["digits"] else (150, 255, 30),
                2,
            )
    cv.imwrite(str(out / (name + "_points.png")), overlay)
    save_csv(out / (name + ".csv"), channels, scan(path, channels))
    return dict(box=box, channels=channels)


def gallery(path, box):
    cap = cv.VideoCapture(str(path))
    n = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
    x, y, r, b = box
    for indices in [testframes(n), extra(n)]:
        pics = []
        for i in indices:
            cap.set(cv.CAP_PROP_POS_FRAMES, i)
            ok, a = cap.read()
            if not ok:
                raise ValueError(i)
            pics.append(
                cv.resize(a[y:b, x:r], (150, 115 if path.stem == "test" else 80))
            )
        cv.imwrite(
            str(out / f"{path.stem}{len(pics)}.png"),
            np.vstack([np.hstack(pics[j : j + 8]) for j in range(0, len(pics), 8)]),
        )
    cap.release()


if __name__ == "__main__":
    out.mkdir(parents=True, exist_ok=True)
    data = {f: measure(Path("samples") / f, box) for f, box in regions.items()}
    (out / "inferred.json").write_text(json.dumps(data, indent=2))
    for f, box in regions.items():
        gallery(Path("samples") / f, box)
    report(out, auto=True)

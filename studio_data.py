"""Import SevenSegLab 3D-02 folders or exported ZIP archives."""

from pathlib import Path
from contextlib import nullcontext
import json, re, zipfile
import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out/gen2"


def line(im, row, margin):
    text = row["target"]
    chars = row["chars"]
    if (
        not re.fullmatch(r"-?(?:[0-9]*\.)?[0-9]+", text)
        or not 3 <= sum(c.isdigit() for c in text) <= 6
    ):
        return
    if "".join(c["char"] for c in chars) != text.replace(".", "") or (
        row["dot"] is None
    ) != ("." not in text):
        raise ValueError("inconsistent annotation")
    quads = np.asarray([c["quad"] for c in chars], np.float32)
    pts = quads.reshape(-1, 2)
    if row["dot"] is not None:
        pts = np.vstack([pts, row["dot"]])
    if not np.isfinite(pts).all() or (pts < 0).any() or (pts >= im.shape[::-1]).any():
        raise ValueError("out of bounds")
    low = pts.min(0)
    high = pts.max(0)
    pad = (high - low) * margin
    x, y = np.maximum(0, np.floor(low - pad).astype(int))
    r, b = np.minimum(im.shape[::-1], np.ceil(high + pad).astype(int))
    if b - y < 10 or r - x < 20:
        return
    # Normalized x coordinates for auxiliary supervision, -1 for absent.
    dot = (row["dot"][0] - x) / (r - x) if row["dot"] else -1
    sign = (quads[0, :, 0].mean() - x) / (r - x) if text.startswith("-") else -1
    return cv.resize(im[y:b, x:r], (160, 40), interpolation=cv.INTER_AREA), [dot, sign]


def load(source):
    source = Path(source)
    with zipfile.ZipFile(source) if source.is_file() else nullcontext(None) as archive:

        def read(name):
            if archive is not None:
                return archive.read(name)
            path = (source / name).resolve()
            if not path.is_relative_to(source.resolve()):
                raise ValueError(name)
            return path.read_bytes()

        for entry in read("labels.jsonl").decode("utf-8-sig").splitlines():
            row = json.loads(entry)
            if row["status"] != "synthetic" or row["expected"] != row["target"]:
                continue
            im = cv.imdecode(
                np.frombuffer(read(row["file"]), np.uint8), cv.IMREAD_GRAYSCALE
            )
            if im is None or im.shape != (row["height"], row["width"]):
                raise ValueError(row["file"])
            yield row, im


def prepare(sources):
    rng = np.random.default_rng(413)
    groups = {"train": [], "scale": []}
    for folder in sources:
        for row, im in load(folder):
            dev = row["settings"]["device"]
            test = dev == "scale"
            for _ in range(1 if test else 3):
                m = (0.075, 0.11) if test else rng.uniform([0.035, 0.055], [0.15, 0.23])
                pair = line(im, row, m)
                if pair:
                    groups["scale" if test else "train"].append(
                        (*pair, row["target"], dev, row["seed"])
                    )
    if not all(groups.values()):
        raise ValueError(
            "Supply labeled training devices and a separate scale export for validation"
        )
    OUT.mkdir(exist_ok=True, parents=True)
    for key, items in groups.items():
        if not items:
            continue
        images, coords, labels, devices, seeds = map(np.asarray, zip(*items))
        np.savez_compressed(
            OUT / (key + ".npz"),
            images=images,
            coords=coords.astype(np.float32),
            labels=labels,
            devices=devices,
            seeds=seeds,
        )
        print(
            key,
            len(items),
            np.unique(devices, return_counts=True),
            np.sum(coords >= 0, axis=0),
        )
        if len(items) >= 24:
            grid = []
            for im, xy, label, dev, _ in items[:: max(1, len(items) // 24)][:24]:
                a = cv.cvtColor(
                    cv.copyMakeBorder(im, 19, 4, 0, 0, cv.BORDER_CONSTANT),
                    cv.COLOR_GRAY2BGR,
                )
                cv.putText(
                    a,
                    dev + " " + label,
                    (4, 13),
                    0,
                    0.4,
                    (220, 240, 255),
                    1,
                    cv.LINE_AA,
                )
                for x, color in zip(xy, [(0, 140, 255), (0, 255, 80)]):
                    if x >= 0:
                        cv.circle(a, (round(x * 160), 60), 2, color, -1)
                grid.append(a)
            cv.imwrite(
                str(OUT / (key + ".png")),
                np.vstack([np.hstack(grid[i : i + 4]) for i in range(0, 24, 4)]),
            )


if __name__ == "__main__":
    import sys

    prepare(sys.argv[1:] or [ROOT / "data/studio3"])

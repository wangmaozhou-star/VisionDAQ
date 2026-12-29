"""Recheck Gen 3 on fixed phase 5 boxes and synthetic right-edge cuts."""
import csv
import json
import random
from collections import Counter

import cv2 as cv

from line_reader import read_crop
from locator import canonicalize_quad, warp_line_quad
from phase5_auto import OUT, video
from tracker import read_quad_crop


def frame(key):
    if key.startswith("data/"):
        return cv.imread(key)
    name, index = key.rsplit("_", 1)
    cap = cv.VideoCapture(str(video(name)))
    try:
        cap.set(cv.CAP_PROP_POS_FRAMES, int(index))
        return cap.read()[1]
    finally:
        cap.release()


def audit():
    predictions = json.loads((OUT / "predictions.json").read_text())
    sources = {
        entry["image"]: (key, entry["quad"])
        for key, generations in predictions.items()
        for entry in generations["3"]["channels"].values()
        if entry["image"]
    }
    rng = random.Random(7331)
    stats = Counter()
    with (OUT / "details.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["mode"] != "auto" or row["g"] != "3":
                continue
            if not row["image"]:
                assert not row["safe"]
                stats["baseline", "no crop"] += 1
                continue
            key, quad = sources[row["image"]]
            image = frame(key)
            cases = [("baseline", 0)]
            if row["group"] == "scale":
                cases.extend(("cut", f) for f in (0.15, 0.25, 0.35))
                cases.extend(("random", rng.uniform(0.01, 0.40)) for _ in range(4))
            for group, cut in cases:
                q = canonicalize_quad(quad).copy()
                q[1:3] -= cut * (q[1:3] - q[[0, 3]])
                crop = warp_line_quad(image, q)
                old = read_crop(crop, third=True, auto=True)[0]
                if not cut and old != row["safe"]:
                    raise ValueError(f"Baseline mismatch for {key}")
                if not old:
                    stats[group, "already rejected"] += 1
                    continue
                new, status, _ = read_quad_crop(image, q, crop, third=True)
                assert new == old or (not new and status == "truncated")
                stats[group, "correct" if old == row["ref"] else "wrong", status] += 1
    for key, count in sorted(stats.items()):
        print(*key, count)


if __name__ == "__main__":
    cv.setNumThreads(2)
    audit()

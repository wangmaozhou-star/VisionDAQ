"""Replay local labeled frames without touching the original audits."""

import csv
import json
from collections import Counter, defaultdict
import cv2 as cv
import numpy as np
from calibrate import calibrate
from read_meter import ROOT, Reader, centers

OUT = ROOT / "out/diagnostics"
BLIND = ROOT / "out/blind"


def overlay(frame, box, q, title):
    x, y, r, b = box
    x -= 8
    y -= 8
    r += 8
    b += 8
    img = cv.resize(frame[y:b, x:r], None, fx=2, fy=2)

    def pt(u, v):
        return (2 * (u - x) + 1, 2 * (v - y) + 1)

    cv.rectangle(img, pt(*box[:2]), pt(*box[2:]), (255, 180, 40), 2)
    reader = Reader(q, frame.shape)
    cv.rectangle(
        img,
        pt(reader.left, reader.top),
        pt(reader.right, reader.bottom),
        (50, 220, 55),
        1,
    )
    for j, p in enumerate(centers(q)):
        color = (0, 120, 255) if j == 7 * q["digits"] else (230, 255, 30)
        cv.circle(img, pt(*p), reader.radius * 2, color, 1)
    img = cv.copyMakeBorder(img, 30, 0, 0, 0, cv.BORDER_CONSTANT)
    cv.putText(
        img,
        title,
        (10, 21),
        cv.FONT_HERSHEY_SIMPLEX,
        0.55,
        (245, 245, 245),
        1,
        cv.LINE_AA,
    )
    return img


def frame_at(cap, index):
    cap.set(cv.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(index)
    return frame


def main():
    OUT.mkdir(exist_ok=True)
    auto = json.loads((ROOT / "out/auto/inferred.json").read_text("utf8"))
    clips = {p.split(".")[0]: (ROOT / "samples" / p, d) for p, d in auto.items()}
    for k, d in json.loads((BLIND / "summary.json").read_text("utf8")).items():
        stem = "sample" if k.startswith("sample") else k
        clips[k] = (
            next(
                p
                for p in BLIND.glob(stem + ".*")
                if p.suffix in (".mov", ".mp4", ".avi")
            ),
            d,
        )
    with (ROOT / "out/anshin/comparison.csv").open() as f:
        rows = [r for r in csv.DictReader(f) if r["reference"] != "?"]
    counts = defaultdict(Counter)
    geometry = {}
    pics = defaultdict(list)
    for k, (path, d) in clips.items():
        cap = cv.VideoCapture(str(path))
        frame = frame_at(cap, d.get("start", 0))
        box = d["box"]
        try:
            qs = calibrate(frame, box)
        except ValueError:
            qs = []
        geometry[k] = qs
        print(k, len(qs), [q.get("rise") for q in qs], flush=True)
        expected = len(d.get("channels", [None]))
        for row in rows:
            if row["clip"] != k:
                continue
            i = int(row["frame"])
            frame = frame_at(cap, i)
            unit = row["unit"]
            j = "VA".index(unit) if unit else 0
            old = row["opencv"]
            ref = row["reference"]
            value, why, margin = "", "calibration", None
            if len(qs) == expected:
                value, why, margin = Reader(qs[j], frame.shape).read(frame)
            row.update(after=value, reason=why, margin=margin, manual="")
            group = row["group"]
            for label in (group, group + "/" + k + unit):
                counts[label][
                    "match" if value == ref else "wrong" if value else "missing"
                ] += 1
                if old == ref and value != ref:
                    counts[label]["lost"] += 1
                if old and old != ref and value == ref:
                    counts[label]["fixed"] += 1
            if (value and value != ref) or (old == ref and value != ref):
                print("check", group, k, i, ref, old, value, why)
            if old and old != ref:
                variants = {"before": d["geometry"][j]}
                if k == "sampleL":
                    variants["manual"] = dict(
                        variants["before"],
                        x=386,
                        y=475,
                        height=63,
                        pitch=66,
                        digits=3,
                        places=1,
                        dot=[497, 545],
                        rise=4.5,
                        right=567,
                    )
                if len(qs) == expected:
                    variants["after"] = qs[j]
                tiles = []
                for name, q in variants.items():
                    v, s, _ = Reader(q, frame.shape).read(frame)
                    if name == "before" and v != old:
                        raise AssertionError((k, i, v, old))
                    if name == "manual":
                        row["manual"] = v
                    tiles.append(overlay(frame, box, q, f"{i}  {name}   {v or s}"))
                pics[k].append(np.hstack(tiles))
        cap.release()
    for k, images in pics.items():
        if not cv.imwrite(str(OUT / (k + ".png")), np.vstack(images)):
            raise IOError(k)
    with (OUT / "replay.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames="group clip frame unit reference opencv manual after reason margin".split(),
            extrasaction="ignore",
        )
        w.writeheader()
        w.writerows(rows)
    (OUT / "phase1.json").write_text(
        json.dumps(dict(counts=counts, geometry=geometry), indent=2), "utf8"
    )
    for k, v in counts.items():
        print(k, dict(v))
    if any(v["lost"] or v["wrong"] for v in counts.values()):
        raise SystemExit("Review regressions in out/diagnostics/replay.csv")


if __name__ == "__main__":
    main()

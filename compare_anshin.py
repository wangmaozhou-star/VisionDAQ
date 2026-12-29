"""Replay VisionDAQ reference frames and full video streams using unmodified Anshin FP32 models."""

import csv, json, time, hashlib, sys
from pathlib import Path
import cv2 as cv
from PIL import Image
import numpy as np
import onnxruntime as ort

out = Path("out/anshin")
blind = Path("out/blind")
auto = Path("out/auto")
models = ("crnn", "svtr")
charset = "0123456789/. -\n"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


clips = {}
for name, d in json.loads((auto / "inferred.json").read_text()).items():
    p = Path("samples") / name
    clips[p.stem] = (p, {p.stem: d["box"]})
for k, d in json.loads((blind / "summary.json").read_text(encoding="utf8")).items():
    name = "sample" if k.startswith("sample") else k
    p = next(p for p in blind.glob(name + ".*") if p.suffix in (".mov", ".avi", ".mp4"))
    clips.setdefault(name, (p, {}))[1][k] = d["box"]


class Net:
    def __init__(self, k):
        p = out / f"{k}_seven_seg.onnx"
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.net = ort.InferenceSession(
            str(p), opts, providers=["CPUExecutionProvider"]
        )
        inp = self.net.get_inputs()[0]
        self.key = inp.name
        self.h = inp.shape[2]
        self.hash = hashlib.sha256(p.read_bytes()).hexdigest()

    def __call__(self, crop):
        im = Image.fromarray(cv.cvtColor(crop, cv.COLOR_BGR2RGB)).convert("L")
        width = min(256, max(1, round(im.width * self.h / im.height)))
        im = im.resize((width, self.h), Image.Resampling.LANCZOS)
        arr = np.zeros((1, 1, self.h, 256), np.float32)
        arr[0, 0, :, :width] = np.asarray(im, dtype=np.float32) / 255
        z = self.net.run(None, {self.key: arr})[0][:, 0, :]
        ids = z.argmax(1)
        return "".join(
            charset[v - 1]
            for i, v in enumerate(ids)
            if v and (not i or ids[i - 1] != v)
        ).strip()


def sources():
    for row in read(auto / "audit.csv"):
        k = row["video"]
        yield "original", k, int(row["frame"]), row["unit"], row["reference"], row[
            "output"
        ]
    for row in read(blind / "audit.csv"):
        k = row["clip"]
        yield "tablet" if k == "temp" else "blind", k, int(row["frame"]), "", row[
            "reference"
        ], row["output"]
    for row in read(blind / "accepted.csv"):
        yield "accepted", "volt", int(row["frame"]), "", row["reference"], row["output"]


def run(full, only=None):
    nets = {k: Net(k) for k in models}
    stats = {k: dict(sha256=n.hash, height=n.h, ms=[]) for k, n in nets.items()}
    for name, (p, boxes) in clips.items():
        if only and name != only:
            continue
        cap = cv.VideoCapture(str(p))
        assert cap.isOpened(), p
        indices = {i for _, k, i, *rest in sources() if k in boxes}
        count = int(cap.get(7))
        allframes = full and name != "temp"
        rows = []
        for i in range(count) if allframes else sorted(indices):
            if not allframes:
                cap.set(1, i)
            ok, frame = cap.read()
            assert ok, (p, i)
            for k, (x, y, r, b) in boxes.items():
                a = frame[y:b, x:r]
                rec = dict(clip=k, frame=i)
                for m, net in nets.items():
                    t = time.perf_counter()
                    rec[m] = net(a)
                    stats[m]["ms"].append((time.perf_counter() - t) * 1000)
                rows.append(rec)
        cap.release()
        write(out / (name + (".csv" if allframes else "_sample.csv")), rows)
        print(name, len(rows), flush=True)
    for d in stats.values():
        ms = d.pop("ms")
        d.update(
            median=float(np.median(ms)), p95=float(np.percentile(ms, 95)), calls=len(ms)
        )
    print(stats)
    return stats


def score(full):
    lookup = {}
    for name in clips:
        path = out / (name + (".csv" if full and name != "temp" else "_sample.csv"))
        for r in read(path):
            lookup[r["clip"], int(r["frame"])] = r
    rows = []
    for group, k, i, unit, ref, base in sources():
        d = dict(group=group, clip=k, frame=i, unit=unit, reference=ref, opencv=base)
        for m in models:
            pred = lookup[k, i][m]
            if k == "test":
                # Do not assign a single string to either channel without row evidence.
                lines = pred.splitlines()
                pred = lines[int(unit == "A")] if len(lines) == 2 else ""
            d[m] = pred.replace(" ", "")
        rows.append(d)
    write(out / ("audit.csv" if full else "sample-audit.csv"), rows)
    for group in [
        "original",
        "blind",
        "tablet",
        "accepted",
        *dict.fromkeys(d["clip"] for d in rows),
    ]:
        sub = [
            d
            for d in rows
            if (
                d["group"] == group or (d["clip"] == group and d["group"] != "accepted")
            )
            and d["reference"] != "?"
        ]
        print(
            group,
            len(sub),
            [
                (
                    m,
                    sum(d[m] == d["reference"] for d in sub),
                    sum(bool(d[m]) and d[m] != d["reference"] for d in sub),
                )
                for m in ("opencv", *models)
            ],
        )


if __name__ == "__main__":
    full = "--full" in sys.argv
    if "--score" not in sys.argv:
        if full:
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(4) as pool:
                jobs = {k: pool.submit(run, True, k) for k in clips}
                stats = {k: v.result() for k, v in jobs.items()}
            (out / "runtime.json").write_text(json.dumps(stats, indent=2))
        else:
            run(False)
    score(full)

"""Compare all three line networks on identical local, manually selected crops."""

import csv, json, time
import numpy as np
import cv2 as cv
import torch
from neural import ROOT, WEIGHTS, model, preprocess, decode
from compare_anshin import clips, Net
from phase1 import frame_at
from line_reader import predict, decide

OUT = ROOT / "out/neural"
# Margins relative to the historical user box in upright orientation.
# Positive numbers expand it. Each video uses one fixed box per channel.
MARGINS = {
    "coin": (-14, 0, -4, -5),
    "rgb": (-18, 0, -4, -7),
    "testV": (-33, -15, -28, -155),
    "testA": (-33, -149, -28, -16),
    "dmm": (-33, -21, 0, 15),
    "volt": (-4, -14, -10, -16),
    "temp": (-4, -4, -4, -7),
    "rec": (-37, -17, 25, -67),
    "cool": (-17, 0, 1, 0),
    "sampleL": (-26, 3, 5, 6),
    "sampleR": (-25, 3, 6, 5),
    "sampleM": (3, -40, -8, -10),
}


def crop_line(frame, k, unit):
    name = "sample" if k.startswith("sample") else k
    x, y, r, b = clips[name][1][k]
    l, t, right, bottom = MARGINS[k + unit if k == "test" else k]
    if k == "rec":
        return cv.rotate(
            frame[y - l : b + right, x - bottom : r + t], cv.ROTATE_90_COUNTERCLOCKWISE
        )
    return frame[y - t : b + bottom, x - l : r + right]


def prepare():
    nets = {name: Net(name) for name in ("crnn", "svtr")}
    with (ROOT / "out/diagnostics/replay.csv").open() as f:
        rows = list(csv.DictReader(f))
    crops = []
    following = []
    for name, (path, boxes) in clips.items():
        cap = cv.VideoCapture(str(path))
        try:
            for row in rows:
                if row["clip"] not in boxes:
                    continue
                line = crop_line(
                    frame_at(cap, int(row["frame"])), row["clip"], row["unit"]
                )
                row["index"] = len(crops)
                crops.append(line)
                ok, next_frame = cap.read()
                following.append(
                    crop_line(next_frame, row["clip"], row["unit"])
                    if ok
                    else np.empty(0)
                )
                for key, net in nets.items():
                    row[key] = net(line)
        finally:
            cap.release()
    np.savez_compressed(OUT / "crops.npz", *crops)
    np.savez_compressed(OUT / "following.npz", *following)
    (OUT / "lines.json").write_text(json.dumps(rows), "utf8")


@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    net = model()
    net.load_state_dict(state["weights"])
    net.eval()
    rows = json.loads((OUT / "lines.json").read_text("utf8"))
    with np.load(OUT / "crops.npz") as data:
        crops = [data["arr_" + str(row["index"])] for row in rows]
    t = time.perf_counter()
    for row, img in zip(rows, crops):
        x = torch.from_numpy(preprocess(img))[None, None]
        v, s = decode(net(x))[0]
        row.update(neural=v, score=round(s, 5))
    print(
        "step",
        state["step"],
        "ms",
        round((time.perf_counter() - t) * 1000 / len(rows), 3),
    )
    t = time.perf_counter()
    for row, img in zip(rows, crops):
        preds = predict(img)
        assert preds[0][0] == row["neural"]
        v, reason, s = decide(preds)
        row.update(guarded=v, decision=reason, min_score=round(s, 5))
    print(
        "step",
        state["step"],
        "ms",
        round((time.perf_counter() - t) * 1000 / len(rows), 3),
    )
    with np.load(OUT / "following.npz") as data:
        for row in rows:
            nxt = data["arr_" + str(row["index"])]
            v = row["guarded"]
            row["confirmed"] = (
                v if v and nxt.size and decide(predict(nxt))[0] == v else ""
            )
    with (OUT / "results.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for group in dict.fromkeys(
        [r["group"] for r in rows]
        + [r["clip"] + r["unit"] for r in rows if r["group"] != "accepted"]
    ):
        sub = [
            r
            for r in rows
            if r["group"] == group
            or (r["clip"] + r["unit"] == group and r["group"] != "accepted")
        ]
        report = summary[group] = {}
        for k in ("after", "crnn", "svtr", "neural", "guarded", "confirmed"):
            match = sum(r[k] == r["reference"] for r in sub)
            reject = sum(not r[k] for r in sub)
            report[k] = dict(
                match=match,
                wrong=len(sub) - reject - match,
                reject=reject,
                dot_errors=sum(
                    bool(r[k])
                    and r[k].partition(".")[1:] != ("", "")
                    and (
                        r[k].count(".") != r["reference"].count(".")
                        or len(r[k].split(".")[-1])
                        != len(r["reference"].split(".")[-1])
                    )
                    or (bool(r[k]) and "." not in r[k] and "." in r["reference"])
                    for r in sub
                ),
                sign_errors=sum(
                    bool(r[k])
                    and r[k].startswith("-") != r["reference"].startswith("-")
                    for r in sub
                ),
            )
        print(
            group,
            len(sub),
            *[v["match"] for v in report.values()],
            report["guarded"]["wrong"]
        )
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2), "utf8")


if __name__ == "__main__":
    import sys

    if "--prepare" in sys.argv:
        prepare()
    run()

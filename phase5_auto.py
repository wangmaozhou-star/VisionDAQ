"""Inference only. Input contains file names and frame indices, no labels or boxes."""

import csv, json, time
from pathlib import Path
import numpy as np
import cv2 as cv
from line_reader import predict, decide
from locator import locate_lines, warp_line_quad
from tracker import _roi_norm_gray, apply_temporal_policy, QuadLineReader

OUT = Path("out/phase5")
CROPS = OUT / "crops"
CROPS.mkdir(exist_ok=True)
clock = time.perf_counter


def video(name):
    return next(
        p
        for folder in ("samples", "out/blind")
        for p in Path(folder).glob(name + ".*")
        if p.suffix.lower() in (".mov", ".avi", ".mp4")
    )


def infer(crop, g, compact=True):
    if crop is None:
        return dict(raw="", value="", status="no_det", score=0.0)
    preds = predict(crop, True, third=g == 3, compact=g == 3 and compact)
    v, s, p = decide(preds, 0.99 if g == 3 else 0.95)
    return dict(raw=preds[0][0], value=v, status=s, score=p)


def select(im, name, g):
    start = clock()
    ds = locate_lines(im, 0.30, enhance=g == 3)
    loc = (clock() - start) * 1000
    for d in ds:
        d["read"] = infer(warp_line_quad(im, d["quad"]), g)
    valid = [d for d in ds if d["read"]["status"] != "format" or d["score"] >= 0.7]

    def best(pool):
        return max(pool, key=lambda d: d["score"], default=None)

    def center(d, axis):
        return np.mean(d["quad"], axis=0)[axis]

    if name == "test":
        ok = [d for d in valid if d["read"]["value"]]
        pool = sorted(ok if len(ok) >= 2 else valid, key=lambda d: center(d, 1))
        chosen = {"testV": None, "testA": None}
        if len(pool) >= 2:
            chosen = dict(testV=pool[0], testA=pool[1])
        elif pool:
            y = center(pool[0], 1) / im.shape[0]
            if y < 0.45:
                chosen["testV"] = pool[0]
            if y >= 0.35:
                chosen["testA"] = pool[0]
    elif name == "sample":
        chosen = {
            "sample" + ch: best(
                [d for d in ds if int(3 * center(d, 0) / im.shape[1]) == j]
            )
            for j, ch in enumerate("LMR")
        }
    else:
        chosen = {name: best(ds if name == "still" else valid or ds)}
    return chosen, ds, loc, (clock() - start) * 1000


def run(im, name, key, g, neighbors=None):
    chosen, ds, loc, ms = select(im, name, g)
    result = dict(loc_ms=loc, ms=ms, quads=[d["quad"] for d in ds], channels={})
    for ch, d in chosen.items():
        r = d["read"].copy() if d else infer(None, g)
        r.update(
            quad=d["quad"] if d else None,
            tile=bool(d and d.get("tile")),
            gate=r["value"],
            wide=r["value"],
            image="",
        )
        if d:
            crop = warp_line_quad(im, d["quad"])
            if crop is not None:
                r["image"] = f"{key}_{ch}_{g}.png"
                cv.imwrite(str(CROPS / r["image"]), crop)
                if g == 3:
                    r["wide"] = infer(crop, g, False)["value"]
                if neighbors:
                    records = []
                    for j, frame in enumerate([neighbors[0], im, neighbors[1]]):
                        a = (
                            warp_line_quad(frame, d["quad"])
                            if frame is not None
                            else None
                        )
                        rec = r.copy() if j == 1 else infer(a, g)
                        rec["patch"] = _roi_norm_gray(a) if a is not None else None
                        records.append(rec)
                    r["gate"] = apply_temporal_policy(records, "transient_gate", 0.16)[
                        1
                    ][0]
        result["channels"][ch] = r
    return result


def auto():
    jobs = json.loads((OUT / "inputs.json").read_text())
    output = {}
    for g in (2, 3):
        select(np.zeros((360, 640, 3), np.uint8), "still", g)
        infer(np.zeros((40, 160), np.uint8), g)
    for i, path in enumerate(jobs["stills"]):
        im = cv.imread(path)
        output[path] = {str(g): run(im, "still", i, g) for g in (2, 3)}
    print("stills", len(output), flush=True)
    for name, ids in jobs["videos"].items():
        cap = cv.VideoCapture(str(video(name)))
        for i in ids:
            cap.set(1, max(0, i - 1))
            prev = cap.read()[1] if i else None
            im = cap.read()[1]
            after = cap.read()[1]
            key = f"{name}_{i}"
            output[key] = {str(g): run(im, name, key, g, (prev, after)) for g in (2, 3)}
        cap.release()
        print(name, len(ids), flush=True)
    (OUT / "predictions.json").write_text(json.dumps(output))


def track(guard=True):
    from tracker import snapshot_peers
    destination = OUT if guard else OUT / "pre_guard"
    destination.mkdir(exist_ok=True)
    summary = {}
    for name, n in [("sample", 1165), ("test", 751)]:
        cap = cv.VideoCapture(str(video(name)))
        readers = {}
        records = {}
        for i in range(n):
            ok, im = cap.read()
            assert ok
            if not i:
                for g in (2, 3):
                    chosen, ds, *_ = select(im, name, g)
                    for ch, d in chosen.items():
                        if name == "sample" and ch != "sampleL":
                            continue
                        k = f"{ch}_g{g}"
                        readers[k] = (
                            QuadLineReader(
                                dict(quad=d["quad"], generation=g, track=True), im
                            )
                            if d
                            else None
                        )
                        records[k] = []
            if guard:
                for g in (2, 3):
                    snapshot_peers([r for k, r in readers.items() if k.endswith(f"_g{g}")])
            for k, reader in readers.items():
                start = clock()
                v, s, p, patch = (
                    reader.read_with_patch(im) if reader else ("", "no_init", 0.0, None)
                )
                ms = (clock() - start) * 1000
                records[k].append(
                    dict(
                        frame=i,
                        value=v,
                        status=s,
                        score=p,
                        patch=patch,
                        ms=ms,
                        quad=reader.last_quad.tolist() if reader else [],
                    )
                )
        assert not cap.read()[0]
        cap.release()
        for k, rows in records.items():
            gated = apply_temporal_policy(rows, "transient_gate", 0.16)
            for row, (v, s, _) in zip(rows, gated):
                del row["patch"]
                row.update(gate=v, gate_status=s)
            with (destination / (k + ".csv")).open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            reader = readers[k]
            summary[k] = dict(
                n=n,
                init=reader is not None,
                relocations=reader.tracker.relocations if reader else None,
                ms=np.percentile([r["ms"] for r in rows], [50, 95]).tolist()
                if reader
                else None,
                **{
                    field: [sum(bool(r[field]) for r in rows[j:]) for j in (0, 628)]
                    for field in ("value", "gate")
                },
            )
            print(k, summary[k], flush=True)
    (destination / "tracks.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    cv.setNumThreads(2)
    auto()
    track()

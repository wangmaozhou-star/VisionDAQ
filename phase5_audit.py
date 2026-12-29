"""Offline quality checks. Reads saved predictions only, never selects a detection."""

import csv, hashlib, json
from pathlib import Path
import numpy as np
import cv2 as cv
from phase5_auto import OUT, video


def read(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def audit():
    refs = read(OUT / "details.csv")
    results = {}
    for sub in ("pre_guard", "."):
        folder = OUT / sub
        for p in sorted(folder.glob("*_g?.csv")):
            ch = p.stem.split("_")[0]
            data = read(p)
            assert len(data) == (1165 if ch == "sampleL" else 751)
            assert all(int(r["frame"]) == i for i, r in enumerate(data))
            pairs = [
                (r["ref"], data[int(r["id"])])
                for r in refs
                if r["ch"] == ch and r["mode"] == "auto" and r["g"] == "2"
            ]

            def count(k):
                ok = sum(v[k] == t for t, v in pairs)
                err = sum(bool(v[k]) and v[k] != t for t, v in pairs)
                return [ok, err, len(pairs) - ok - err]

            results[sub + "/" + p.stem] = {k: count(k) for k in ("value", "gate")}
    (OUT / "track_scores.json").write_text(json.dumps(results, indent=2))
    print(results)
    cap = cv.VideoCapture(str(video("test")))
    panels = []
    for i in (0, 200, 550):
        cap.set(1, i)
        im = cap.read()[1]
        for sub in ("pre_guard", "."):
            view = im.copy()
            for ch, color in [("V", (35, 220, 30)), ("A", (20, 100, 255))]:
                r = read(OUT / sub / f"test{ch}_g2.csv")[i]
                q = np.rint(json.loads(r["quad"])).astype(np.int32)
                cv.polylines(view, [q], True, color, 3)
                cv.putText(
                    view,
                    ch + " " + (r["value"] or r["status"]),
                    (12, 80 if ch == "A" else 48),
                    0,
                    0.8,
                    color,
                    2,
                )
            cv.putText(
                view,
                ("old" if sub == "pre_guard" else "guard") + f" #{i}",
                (10, 22),
                0,
                0.7,
                (255, 255, 255),
                2,
            )
            panels.append(cv.resize(view, (480, 320)))
    cap.release()
    cv.imwrite(
        str(OUT / "channel_guard.png"),
        np.vstack([np.hstack(panels[i : i + 2]) for i in (0, 2, 4)]),
    )
    old = {Path(r["Path"]): r["Hash"] for r in read(OUT / "before.csv")}
    current = {
        p.resolve(): hashlib.sha256(p.read_bytes()).hexdigest().upper()
        for d in ("neural", "gen2", "phase4")
        for p in Path("out", d).rglob("*")
        if p.is_file()
    }
    assert current == old
    print(len(old), "protected files verified")


if __name__ == "__main__":
    audit()

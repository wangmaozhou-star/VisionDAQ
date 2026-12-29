"""Manual initialization benchmark only. Redetection is disabled to isolate manual boxes."""

import csv, json, time
import cv2 as cv
import numpy as np
from phase4_video_eval import load_phase2_margins, clips
from phase5_auto import OUT, video
from tracker import QuadLineReader, apply_temporal_policy


def main():
    cv.setNumThreads(2)
    margins = load_phase2_margins()
    summary = {}
    for name, n, channels in [
        ("sample", 1165, ["sampleL"]),
        ("test", 751, ["testV", "testA"]),
    ]:
        cap = cv.VideoCapture(str(video(name)))
        readers = {}
        rows = {}
        for i in range(n):
            ok, im = cap.read()
            assert ok
            if i == 0:
                for ch in channels:
                    a, b, c, d = clips[name][1][ch if name == "sample" else name]
                    l, t, r, s = margins[ch]
                    x, y, u, v = a - l, b - t, c + r, d + s
                    for g in (2, 3):
                        k = f"{ch}_manual_g{g}"
                        readers[k] = QuadLineReader(
                            dict(
                                quad=[[x, y], [u, y], [u, v], [x, v]],
                                generation=g,
                                track=True,
                                relocate=False,
                                pad_x=0,
                                pad_y=0,
                            ),
                            im,
                        )
                        rows[k] = []
            for k, reader in readers.items():
                t = time.perf_counter()
                val, st, sc, p = reader.read_with_patch(im)
                ms = (time.perf_counter() - t) * 1000
                rows[k].append(
                    dict(
                        frame=i,
                        value=val,
                        status=st,
                        score=sc,
                        patch=p,
                        ms=ms,
                        quad=reader.last_quad.tolist(),
                    )
                )
        cap.release()
        for k, rr in rows.items():
            for row, (v, s, _) in zip(
                rr, apply_temporal_policy(rr, "transient_gate", 0.16)
            ):
                del row["patch"]
                row.update(gate=v, gate_status=s)
            with (OUT / (k + ".csv")).open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rr[0]))
                w.writeheader()
                w.writerows(rr)
            summary[k] = dict(
                n=n,
                ms=np.percentile([r["ms"] for r in rr], [50, 95]).tolist(),
                **{
                    field: [sum(bool(r[field]) for r in rr[j:]) for j in (0, 628)]
                    for field in ("value", "gate")
                },
            )
            print(k, summary[k], flush=True)
    (OUT / "manual_tracks.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

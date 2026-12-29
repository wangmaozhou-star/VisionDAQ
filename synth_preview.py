"""Contact sheets for the default synthetic sample set."""

from pathlib import Path
import cv2 as cv
import json, numpy as np


def sheet(root, name, ids, rows, overlay=False):
    W, H = 372, 194
    board = np.full((H * ((len(ids) + 2) // 3), 3 * W, 3), (34, 26, 19), np.uint8)
    for j, i in enumerate(ids):
        d = rows[i]
        tile = board[j // 3 * H : (j // 3 + 1) * H, j % 3 * W : (j % 3 + 1) * W]
        cv.rectangle(tile, (4, 4), (W - 5, H - 6), (54, 43, 33), -1)
        a = cv.imread(str(root / d["file"]))
        h, w = a.shape[:2]
        scale = min((W - 30) / w, (H - 54) / h)
        w, h = round(w * scale), round(h * scale)
        a = cv.resize(a, (w, h), interpolation=cv.INTER_CUBIC)
        if overlay:
            for p in d["polygons"]:
                cv.polylines(
                    a,
                    [np.int32(np.array(p) * scale)],
                    True,
                    (115, 245, 20),
                    1,
                    cv.LINE_AA,
                )
            if d["dot"]:
                cv.circle(
                    a,
                    tuple(np.int32(np.array(d["dot"]) * scale)),
                    6,
                    (191, 25, 255),
                    2,
                    cv.LINE_AA,
                )
        x, y = (W - w) // 2, (H - 32 - h) // 2
        tile[y : y + h, x : x + w] = a
        tag = (d["previous"] + " > " + d["target"]) if d["reject"] else d["expected"]
        cv.putText(
            tile,
            f"#{i:03}  " + d["effect"].upper(),
            (15, H - 18),
            cv.FONT_HERSHEY_SIMPLEX,
            0.48,
            (190, 175, 159),
            1,
            cv.LINE_AA,
        )
        cv.putText(
            tile,
            tag,
            (W - 20 - 12 * len(tag), H - 17),
            cv.FONT_HERSHEY_SIMPLEX,
            0.54,
            (105, 169, 255) if d["reject"] else (190, 242, 116),
            1,
            cv.LINE_AA,
        )
    cv.imwrite(str(root / (name + ".png")), board)


if __name__ == "__main__":
    root = Path("out/synthetic")
    rows = [json.loads(s) for s in (root / "labels.jsonl").read_text().splitlines()]
    sheet(root, "clear", range(12), rows)
    sheet(root, "stress", [12, 19, 24, 29, 36, 41, 48, 53, 60, 67, 72, 75], rows)
    sheet(root, "labels", [0, 3, 10, 12, 24, 37], rows, True)

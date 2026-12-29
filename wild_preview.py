from pathlib import Path
import cv2 as cv
import numpy as np
import json

root = Path("out/wild")


def sheet(rows, ids, name):
    w, h = 378, 250
    board = np.full((h * (len(ids) // 3), 3 * w, 3), (29, 22, 16), np.uint8)
    for j, i in enumerate(ids):
        d = rows[i]
        tile = board[j // 3 * h : (j // 3 + 1) * h, j % 3 * w : (j % 3 + 1) * w]
        tile[4:-4, 4:-4] = (47, 36, 25)
        im = cv.imread(str(root / d["file"]))
        f = min((w - 20) / im.shape[1], (h - 44) / im.shape[0])
        im = cv.resize(im, None, fx=f, fy=f, interpolation=cv.INTER_AREA)
        x, y = (w - im.shape[1]) // 2, (h - 30 - im.shape[0]) // 2
        tile[y : y + im.shape[0], x : x + im.shape[1]] = im
        cv.putText(
            tile,
            f"#{i:03}",
            (14, h - 14),
            cv.FONT_HERSHEY_SIMPLEX,
            0.46,
            (94, 161, 255),
            1,
            cv.LINE_AA,
        )
        cv.putText(
            tile,
            " + ".join(d["layers"]).upper(),
            (68, h - 14),
            cv.FONT_HERSHEY_SIMPLEX,
            0.46,
            (231, 221, 209),
            1,
            cv.LINE_AA,
        )
    cv.imwrite(str(root / name), board, [cv.IMWRITE_JPEG_QUALITY, 94])


if __name__ == "__main__":
    rows = [json.loads(s) for s in (root / "labels.jsonl").read_text().splitlines()]
    sheet(rows, range(12), "effects.jpg")
    sheet(rows, [27, 28, 31, 32, 33, 34, 36, 51, 52, 72, 77, 80], "mix.jpg")

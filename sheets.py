import cv2 as cv, numpy as np
from pathlib import Path

boxes = {
    "coin": (87, 94, 187, 160),
    "rgb": (175, 289, 305, 377),
    "test": (248, 228, 580, 496),
}


from sampling import testframes, extra

if __name__ == "__main__":
    Path("out").mkdir(exist_ok=True)
    for path in sorted(Path("samples").glob("*")):
        c = cv.VideoCapture(str(path))
        n = int(c.get(7))
        id = path.stem
        x, y, r, b = boxes[id]
        frames = []
        for j, i in enumerate(testframes(n) + extra(n)):
            c.set(1, i)
            ok, a = c.read()
            clip = a[y:b, x:r]
            h = 115 if id == "test" else 80
            frames.append(
                cv.resize(
                    clip,
                    (150, h),
                    interpolation=cv.INTER_AREA if id == "test" else cv.INTER_CUBIC,
                )
            )
        cv.imwrite(
            "out/" + id + "40.png",
            np.vstack([np.hstack(frames[k : k + 8]) for k in range(0, 40, 8)]),
        )
        cv.imwrite(
            "out/" + id + "24.png",
            np.vstack([np.hstack(frames[k : k + 8]) for k in range(40, 64, 8)]),
        )
        c.release()

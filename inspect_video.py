import cv2 as cv, numpy as np
from pathlib import Path

for f in sorted(Path("samples").glob("*")):
    c = cv.VideoCapture(str(f))
    fps = c.get(5)
    n = int(c.get(7))
    print(f, c.get(3), c.get(4), fps, n, n / fps)
    frames = []
    for i in (0.01, 0.5, 0.95):
        c.set(1, int(i * n))
        ok, a = c.read()
        if ok:
            if i == 0.5:
                cv.imwrite("out/" + f.stem + ".png", a)
            frames.append(cv.resize(a, (420, int(a.shape[0] * 420 / a.shape[1]))))
    if frames:
        cv.imwrite("out/" + f.stem + ".jpg", np.hstack(frames))
    c.release()

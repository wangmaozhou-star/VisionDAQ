"""Extreme camera views and glass defects. All image arrays use RGB."""

import argparse, json, random, hashlib
from pathlib import Path
import numpy as np
import cv2 as cv
from synth import render

MODES = [
    "oblique",
    "window",
    "crack",
    "wet",
    "wire",
    "flare",
    "rolling",
    "bleed",
    "curve",
    "shake",
    "sideways",
    "blackout",
]


def smooth(x, sigma):
    return cv.GaussianBlur(x, (0, 0), sigma)


def damage(a, mode, r, rng):
    h, w = a.shape[:2]
    y, x = np.mgrid[:h, :w].astype(np.float32)
    X = x / w
    Y = y / h
    u = r.uniform
    if mode == "window":
        # Window reflected in the front pane. Mullions break up the sky.
        dx = X + u(-0.22, 0.22) * (Y - 0.5) - u(0.25, 0.77)
        dy = Y + u(-0.4, 0.4) * X - u(0.3, 0.8)
        grid = (
            (abs(dx) < 0.42) & (abs(dy) < 0.72) & (abs(dx) > 0.02) & (abs(dy) > 0.045)
        )
        glare = smooth(grid.astype(np.float32), u(2, 6)) * (0.37 + 0.53 * (1 - Y))
        a = a * (1 - glare[:, :, None]) + glare[:, :, None] * [192, 224, 255]
        a += np.exp(-(dx**2 + dy**2) * 2)[:, :, None] * 29
    if mode in ("flare", "blackout"):
        cx, cy = u(0.32, 0.66), u(0.25, 0.75)
        rad = np.hypot((X - cx) * w / h, Y - cy)
        gain = u(1.2, 2.0) if mode == "flare" else 3.5
        flare = gain * np.exp(-((rad / (0.49 if mode == "flare" else 1.35)) ** 2))
        flare += 0.36 * np.exp(-rad / 0.95) + 0.28 * np.exp(
            -abs(y - h * cy + 0.19 * (x - w * cx)) / 6
        )
        a += flare[..., None] * [255, 241, 211]
        for j in range(4):
            d = np.hypot(
                (X - (0.5 + (j + 1) * (0.5 - cx))) * w / h,
                Y - (0.5 + (j + 1) * (0.5 - cy)),
            )
            a += np.exp(-(((d - 0.05 * j) / 0.024) ** 2))[..., None] * [12, 26, 30]
    if mode in ("bleed", "crack"):
        cx = r.randint(w // 4, 3 * w // 4)
        cy = r.randint(h // 5, 4 * h // 5)
        if mode == "bleed":
            noise = cv.resize(
                rng.normal(size=(13, 24)).astype("f"),
                (w, h),
                interpolation=cv.INTER_CUBIC,
            )
            val = np.hypot((x - cx) / u(60, 128), (y - cy) / u(45, 90)) + 0.18 * noise
            ink = np.clip((1.02 - val) * 35, 0, 1)[..., None]
            a = a * (1 - ink) + ink * [14, 9, 22]
            a += (np.exp(-(((val - 1.05) / 0.04) ** 2)) * 40)[..., None] * [
                0.6,
                0.1,
                1.0,
            ]
        lines = np.zeros((h, w), np.uint8)
        for angle in np.arange(0, 6.28, u(0.34, 0.68)):
            p = np.array([cx, cy], float)
            ang = angle + u(-0.15, 0.15)
            for j in range(r.randint(8, 29)):
                q = p + u(6, 23) * np.array([np.cos(ang), np.sin(ang)])
                cv.line(
                    lines,
                    tuple(p.astype(int)),
                    tuple(q.astype(int)),
                    r.randint(90, 244),
                    1,
                    cv.LINE_AA,
                )
                if r.random() < 0.28:
                    v = ang + r.choice([-1, 1]) * u(0.3, 1.2)
                    end = q + u(8, 45) * np.array([np.cos(v), np.sin(v)])
                    cv.line(
                        lines,
                        tuple(q.astype(int)),
                        tuple(end.astype(int)),
                        110,
                        1,
                        cv.LINE_AA,
                    )
                p = q
                ang += u(-0.23, 0.23)
        a *= 1 - 0.75 * np.roll(lines, 2, axis=0)[..., None] / 255
        a += lines[..., None] * 0.67
    if mode == "wet":
        # Refract the underlying segments through spherical caps.
        base = a.copy()
        for j in range(125):
            radius = int(2 + u(0, 1) ** 4 * 22)
            cx = r.randrange(w)
            cy = r.randrange(h)
            area = np.s_[
                max(0, cy - radius - 2) : cy + radius + 3,
                max(0, cx - radius - 2) : cx + radius + 3,
            ]
            dx = (x[area] - cx) / radius
            dy = (y[area] - cy) / radius
            d = np.hypot(dx, dy)
            k = 0.58 + 0.84 * d**4
            drop = cv.remap(
                base,
                cx + radius * dx * k,
                cy + radius * dy * k,
                cv.INTER_LINEAR,
                borderMode=cv.BORDER_REFLECT,
            )
            drop *= 1 - 0.42 * np.exp(-(((d - 0.86) / 0.14) ** 2))[..., None]
            drop += (
                255 * np.exp(-((dx + 0.32) ** 2 + (dy + 0.52) ** 2) / 0.045)[..., None]
            )
            drop += (
                90
                * np.exp(-(((d - 0.82) / 0.12) ** 2))[..., None]
                * np.clip(dy, 0, 1)[..., None]
            )
            a[area] = np.where(d[..., None] < 1, drop, a[area])
    if mode == "rolling":
        v = Y + X * u(-0.28, 0.28)
        band = np.sin(u(12, 23) * v + u(0, 6))
        a *= 0.09 + 0.91 * np.clip(band[..., None] * 5 + 1, 0, 1)
        a *= 0.86 + 0.14 * np.cos(1.7 * y[..., None])
    if mode == "wire":
        for j, tint in enumerate(([20, 20, 22], [167, 23, 17])):
            center = (
                w * u(0.34, 0.66)
                + u(-0.9, 0.9) * (y - h / 2)
                + u(-0.002, 0.002) * (y - h / 2) ** 2
            )
            radius = u(11, 21)
            d = (x - center) / radius
            a *= 1 - 0.52 * np.exp(-(((d - 0.85) / 1.44) ** 2))[..., None]
            cable = (
                np.asarray(tint) * np.clip(1 - 0.8 * d**2, 0.2, 1)[..., None]
                + np.exp(-(((d + 0.4) / 0.23) ** 2))[..., None] * 64
            )
            alpha = np.clip((1 - np.abs(d)) * radius, 0, 1)[..., None]
            a = a * (1 - alpha) + alpha * cable
    return np.clip(a, 0, 255).astype("f")


def encode(rgb):
    return cv.imencode(
        ".jpg",
        cv.cvtColor(np.uint8(np.clip(rgb, 0, 255)), cv.COLOR_RGB2BGR),
        [cv.IMWRITE_JPEG_QUALITY, 92],
    )[1].tobytes()


def wild(index, seed=42, mode=None):
    mode = mode or MODES[index % len(MODES)]
    key = (seed << 32) + index
    r = random.Random(key + 181)
    u = r.uniform
    rng = np.random.default_rng(key + 730)
    src, d = render(
        index
        + 12 * ((index // 12) % 3)
        + 1000
        + 72 * (index // 36)
        + (index // 12) % 2,
        seed,
        panel=True,
    )
    h, w = src.shape[:2]
    a = src.astype("f")
    layers = [mode]
    if index >= 24 and mode not in ("blackout", "window") and r.random() < 0.5:
        layers.append(
            r.choice(
                [v for v in ("wet", "window", "crack", "wire", "rolling") if v != mode]
            )
        )
    for fx in layers:
        a = damage(a, fx, r, rng)
    if mode == "blackout":
        a[:] = [255, 255, 254]
    # Recessed lip and a textured plastic case extending beyond the camera crop.
    y, x = np.mgrid[:h, :w].astype("f")
    edge = np.minimum.reduce([x, y, w - 1 - x, h - 1 - y])
    a *= np.clip(0.57 + edge[..., None] / 34, 0.6, 1)
    # Pinhole projection with pitch, yaw and sensor roll.
    yaw = r.choice([-1, 1]) * u(50, 72) if mode == "oblique" else u(-36, 36)
    pitch = u(-38, 38) if mode != "oblique" else u(20, 43)
    roll = r.choice([-1, 1]) * u(68, 114) if mode == "sideways" else u(-21, 21)

    def rot(axis, degrees):
        return cv.Rodrigues(np.array(axis, float) * np.deg2rad(degrees))[0]

    R = rot([0, 0, 1], roll) @ rot([1, 0, 0], pitch) @ rot([0, 1, 0], yaw)
    f = w * u(1.06, 1.8)
    P = R.copy()
    P[:, 2] = [0, 0, f]
    T = np.diag([f, f, 1]) @ P @ np.array([[1, 0, -w / 2], [0, 1, -h / 2], [0, 0, 1.0]])

    def project(q):
        return cv.perspectiveTransform(np.asarray(q, float).reshape(1, -1, 2), T)[0]

    box = project([[0, 0], [w, 0], [w, h], [0, h]])
    size = np.ptp(box, axis=0)
    scale = r.randint(375, 550) / max(size)
    ow, oh = np.ceil(size * scale + 54).astype(int)
    T = (
        np.array(
            [
                [scale, 0, 27 - scale * box[:, 0].min()],
                [0, scale, 27 - scale * box[:, 1].min()],
                [0, 0, 1],
            ]
        )
        @ T
    )
    # Inverse camera map supports a curved, wavy plastic cover as well.
    Y, X = np.mgrid[:oh, :ow].astype("f")
    amp = u(11, 31) if mode == "curve" else 0
    freq = u(5, 9)
    inv = np.stack([X, Y - amp * np.sin(X / ow * freq)], axis=-1)
    coords = cv.perspectiveTransform(inv, np.linalg.inv(T))
    sx, sy = coords.transpose(2, 0, 1)
    view = cv.remap(a, coords, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    edge = np.minimum.reduce([sx, sy, w - 1 - sx, h - 1 - sy])
    case = np.array(
        r.choice(
            [[48, 51, 56], [202, 152, 28], [157, 39, 32], [172, 170, 162], [34, 37, 41]]
        )
    )
    shell = (case * (0.65 + 0.32 * (1 - Y / oh))[..., None]) + rng.normal(
        0, 4, (oh, ow, 1)
    )
    shell[edge > -20] = [31, 32, 34]
    shell[(edge > -17) & (edge < -14)] += [60, 60, 62]
    shell[(edge > -12) & (edge < -6)] *= [0.37, 0.4, 0.43]
    view = np.where(edge[..., None] >= 0, view, shell)
    if mode == "shake":
        kernel = np.zeros((25, 25), np.float32)
        cv.line(kernel, (1, 4), (23, 20), 1, 2)
        view = 0.72 * cv.filter2D(view, -1, kernel / kernel.sum()) + 0.28 * np.roll(
            view, 6, 1
        )
    view = smooth(view, u(0.46, 1.05)) + rng.normal(0, 2.4, (oh, ow, 1))

    def locate(q):
        p = project(q)
        p[:, 1] += amp * np.sin(p[:, 0] / ow * freq)
        return p.round(2)

    d["polygons"] = locate(d["polygons"]).reshape(-1, 4, 2).tolist()
    if d["dot"]:
        d["dot"] = locate(d["dot"])[0].tolist()
    raw = encode(view)
    d.update(
        id=index,
        seed=seed,
        width=int(ow),
        height=int(oh),
        effect=mode,
        layers=layers,
        camera=dict(yaw=round(yaw, 2), pitch=round(pitch, 2), roll=round(roll, 2)),
        file=f"images/{index:05}.jpg",
        clean=f"clean/{index:05}.jpg",
        expected=None,
        reject=True if mode == "blackout" else None,
        status="reject" if mode == "blackout" else "review",
        sha256=hashlib.sha256(raw).hexdigest(),
    )
    return raw, encode(src), d


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=120)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("out/wild"))
    parser.add_argument("--mode", choices=MODES)
    args = parser.parse_args()
    if args.count < 1 or args.seed < 0:
        parser.error("invalid count or seed")
    root = args.out
    for k in ["images", "clean"]:
        (root / k).mkdir(exist_ok=True, parents=True)
    rows = []
    with (root / "labels.jsonl").open("w", encoding="utf8") as f:
        for i in range(args.count):
            img, ref, d = wild(i, args.seed, args.mode)
            (root / d["file"]).write_bytes(img)
            (root / d["clean"]).write_bytes(ref)
            rows.append(d)
            f.write(json.dumps(d) + "\n")
    template = (
        Path(__file__).with_name("wild_gallery.html").read_text(encoding="utf-8-sig")
    )
    (root / "index.html").write_text(
        template.replace("/*SAMPLES*/", json.dumps(rows)), encoding="utf8"
    )
    print(len(rows), "pairs", root)


if __name__ == "__main__":
    main()

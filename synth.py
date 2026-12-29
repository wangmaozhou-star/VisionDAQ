"""Procedural seven-segment instrument crops. No fonts, weights or source photos needed."""

import argparse, csv, json, random, hashlib
from pathlib import Path
import cv2 as cv
import numpy as np

# Physical order: top, upper right, lower right, bottom, lower left, upper left, middle
SEG = dict(
    zip(
        "0123456789-",
        [
            "abcdef",
            "bc",
            "abdeg",
            "abcdg",
            "bcfg",
            "acdfg",
            "acdefg",
            "abc",
            "abcdefg",
            "abcdfg",
            "g",
        ],
    )
)
LCD = [
    ("olive", "adb48c", "232820"),
    ("silver", "c0beb3", "21242b"),
    ("amber", "efbb54", "38220f"),
    ("ice", "b2ddee", "1b2537"),
    ("gray", "aaa89d", "262123"),
    ("mint", "a1c4b4", "1a2723"),
]
LED = [
    ("red", "170f13", "ff3722"),
    ("cyan", "071821", "21e6ff"),
    ("green", "101a13", "42ff65"),
    ("orange", "211511", "ff9224"),
    ("blue", "0c1021", "4386ff"),
    ("white", "16191c", "edf9ff"),
]
EFFECTS = [
    "clear",
    "tilt",
    "glare",
    "soft",
    "shadow",
    "ghost",
    "refresh",
    "clear",
    "clear",
    "tilt",
    "soft",
    "glare",
]
EXAMPLES = [
    "2.75",
    "-0.018",
    "220.4",
    "0.0017",
    "12.00",
    "-18.6",
    "00.2",
    "39.3",
    "1.161",
    "0038",
    "-.057",
    "8.888",
]


def color(s):
    return np.array(list(bytes.fromhex(s)), np.float32)


def reading(r):
    n = r.choice([3, 3, 4, 4, 5, 5, 6])
    p = r.choice([0, 1, 1, 2, 2, 3, 4, n])
    p = min(n, p)
    s = "".join(r.choices("0123456789", k=n))
    if r.random() < 0.33:
        s = "0" * (n - 1) + s[-1] if r.random() < 0.2 else "0" + s[1:]
    if p:
        s = s[:-p] + "." + s[-p:]
    return ("-" if r.random() < 0.24 else "") + s


def polygon(a, points, value):
    cv.fillConvexPoly(
        a, np.rint(points).astype(np.int32), float(value), lineType=cv.LINE_AA
    )


def segment(a, start, end, t, gap, bevel, value):
    v = np.subtract(end, start, dtype=float)
    length = np.linalg.norm(v)
    v /= length
    normal = np.array([-v[1], v[0]])
    B = t * bevel
    inset = gap + t * 0.35
    pts = [
        (inset, 0),
        (inset + B, -t / 2),
        (length - inset - B, -t / 2),
        (length - inset, 0),
        (length - inset - B, t / 2),
        (inset + B, t / 2),
    ]
    polygon(a, [start + v * x + normal * y for x, y in pts], value)


def render(index, seed=42, *, panel=False):
    # Stable per-index RNG, so an individual file can be reproduced independently.
    key = (seed << 32) + index
    r = random.Random(key)
    rng = np.random.default_rng(key)
    u = r.uniform
    effect = "clear" if panel else EFFECTS[(index // 12) % len(EFFECTS)]
    led = bool(index % 2)
    variant = (index // 2 + index // 12) % 6
    style, bg, fg = (LED if led else LCD)[variant]
    text = EXAMPLES[index] if index < 12 else reading(r)
    chars = text.replace(".", "")
    previous = None
    reject = effect == "refresh"
    if reject:
        # Cross-fade between two substantially different readings at one position.
        j = r.randrange(int("-" in chars), len(chars))
        alt = r.choice(
            [c for c in "0123456789" if len(set(SEG[c]) ^ set(SEG[chars[j]])) >= 3]
        )
        previous = list(text)
        previous[j + int("." in text and text.index(".") <= j)] = alt
        previous = "".join(previous)
    unit = r.choice(["V", "mV", "A", "mA", "C", "Hz", "V", "C", "kHz"])
    h = 140
    w = r.randint(51, 89)
    thick = u(0.095, 0.175) * min(h, w * 1.65)
    gap = u(0.6, 3.1)
    bevel = u(0.22, 0.51)
    pitch = round(w + thick + u(19, 40))
    lean = u(-0.015, 0.18)
    y = 46
    x0 = r.randint(70, 90) if text.startswith(".") else r.randint(52, 90)
    H = 228
    W = x0 + (len(chars) - 1) * pitch + w + r.randint(65, 105)
    bg, fg = color(bg), color(fg)
    outer = color(
        r.choice(["212328", "303336", "403b35", "18181c", "343233", "302d2a"])
    )
    mask = np.zeros((H, W), np.uint8)
    info = mask.copy()
    ghost = u(0.014, 0.068) if effect != "ghost" else u(0.16, 0.32)
    # Thin inactive LCD electrodes and slightly illuminated LED housings.

    dot = None
    points = []
    for j, ch in enumerate(chars):
        x = x0 + j * pitch
        nodes = np.array(
            [
                (x, y),
                (x + w, y),
                (x + w, y + h / 2),
                (x + w, y + h),
                (x, y + h),
                (x, y + h / 2),
            ],
            float,
        )
        prev = previous.replace(".", "")[j] if reject else ch
        for code, (a, b) in zip(
            "abcdefg", [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (5, 2)]
        ):
            strength = 1 if code in SEG[ch] else ghost
            if ch == "-" and code != "g":
                strength = 0
            if (code in SEG[ch]) != (code in SEG[prev]):
                strength = u(0.31, 0.67)
            segment(mask, nodes[a], nodes[b], thick, gap, bevel, 255 * strength)
        points.append(
            [
                [x - thick / 2, y - thick / 2],
                [x + w + thick / 2, y - thick / 2],
                [x + w + thick / 2, y + h + thick / 2],
                [x - thick / 2, y + h + thick / 2],
            ]
        )
        if j < len(chars) - 1:
            xy = (round(x + (pitch + w) / 2), round(y + h + thick * 0.12))
            on = text.find(".") == j + 1
            if on:
                dot = xy
            cv.circle(
                mask,
                xy,
                round(thick * u(0.33, 0.52)),
                255 if on else round(255 * ghost),
                -1,
                cv.LINE_AA,
            )
    if text.startswith("."):
        dot = (x0 - round((pitch - w) / 2), y + h)
        cv.circle(mask, dot, round(thick * 0.42), 255, -1, cv.LINE_AA)
    # Shear the glass mask, leaving legends upright.
    shear = np.float32([[1, -lean, (y + h / 2) * lean], [0, 1, 0]])
    mask = cv.warpAffine(mask, shear, (W, H))

    def label(s, x, y, scale):
        cv.putText(info, s, (x, y), cv.FONT_HERSHEY_SIMPLEX, scale, 255, 2, cv.LINE_AA)

    show_unit = not led or r.random() < 0.4
    if show_unit:
        label(unit, W - 36 - len(unit) * 9, r.choice([69, 179]), 0.70)
        if unit == "C":
            cv.circle(info, (W - 52, info.nonzero()[0].min().item() + 2), 3, 255, 2)
    if not led:
        if unit in ["V", "A", "mV", "mA"]:
            label(r.choice(["DC", "AC"]), 19, 72, 0.53)
        if r.random() < 0.55:
            label(r.choice(["AUTO", "REL", "MAX", "MIN", "HOLD"]), 33, 30, 0.47)
        if r.random() < 0.38:
            cv.rectangle(info, (W - 70, 18), (W - 42, 30), 255, 2)
            cv.rectangle(info, (W - 41, 21), (W - 38, 27), 255, -1)
            cv.rectangle(info, (W - 67, 21), (W - 53, 27), 255, -1)
        if r.random() < 0.35:
            for i in range(41):
                x = int(22 + i * (W - 44) / 40)
                cv.line(info, (x, 211), (x, 211 - (9 if i % 5 == 0 else 4)), 200, 1)
    m = mask.astype(np.float32) / 255
    yy, xx = np.mgrid[:H, :W].astype(np.float32)
    X = xx / W
    Y = yy / H
    dist = np.minimum.reduce([xx, yy, W - 1 - xx, H - 1 - yy])
    light = (
        1
        + u(-0.24, 0.24) * (X - 0.5)
        + u(-0.18, 0.18) * (Y - 0.5)
        - 0.13 * ((X - 0.5) ** 2 + (Y - 0.5) ** 2)
    )
    light -= 0.22 * np.exp(-np.maximum(0, dist - 10) / 7)
    if effect == "shadow":
        light *= 1 - 0.56 / (
            1
            + np.exp(
                np.clip((X + u(-0.5, 0.5) * (Y - 0.5) - u(0.35, 0.7)) * 25, -40, 40)
            )
        )
    if led:
        bloom = (
            cv.GaussianBlur(m, (0, 0), thick * 0.65) * 0.44
            + cv.GaussianBlur(m, (0, 0), thick * 1.8) * 0.34
        )
        a = bg + (m[..., None] + bloom[..., None]) * fg
        a += np.maximum(m - 0.74, 0)[..., None] * u(40, 300)
        a += info[..., None] * 0.52
    else:
        back = bg * (1 + u(-0.05, 0.05) * np.sin(X * 3)[..., None])
        shadow = cv.warpAffine(m, np.float32([[1, 0, 2], [0, 1, 3]]), (W, H))
        a = back + (fg - back) * np.maximum(m, info / 278.0)[..., None]
        a -= cv.GaussianBlur(shadow, (0, 0), 2)[..., None] * 12
    a *= light[..., None]
    a[dist < 10] = color("151617")
    a[dist < 6] = outer
    a[(dist == 5) | (dist == 10)] += 24
    # Broad reflection of a pane of glass with a narrow edge.
    pos = X + u(-0.42, 0.42) * (Y - 0.5) - u(0.18, 0.84)
    if effect == "glare":
        amount = u(0.31, 0.61) * np.exp(-((pos / 0.21) ** 4)) + 0.14 * np.exp(
            -(((pos - 0.18) / 0.018) ** 2)
        )
    else:
        amount = u(0.008, 0.09) * np.exp(-((pos / 0.36) ** 2))
    a = a * (1 - amount[..., None]) + np.array([251, 251, 255]) * amount[..., None]
    a += rng.normal(0, u(1, 4), (H, W, 1))
    if panel:

        def shear_xy(p):
            return cv.transform(np.asarray(p, np.float64).reshape(1, -1, 2), shear)[0]

        return np.clip(a, 0, 255).astype(np.uint8), dict(
            target=text,
            style=style,
            display="LED" if led else "LCD",
            unit=unit if show_unit else None,
            polygons=shear_xy(points).reshape(-1, 4, 2).tolist(),
            dot=shear_xy(dot)[0].tolist() if dot else None,
        )
    # Camera geometry. Keep labels in the final JPEG coordinate system.
    tilt = effect == "tilt"
    angle = u(-2.1, 2.1) if not tilt else r.choice([-1, 1]) * u(4, 10)
    mat = cv.getRotationMatrix2D((W / 2, H / 2), angle, 1)
    corners = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    dst = cv.transform(corners[None], mat)[0]
    dst += rng.uniform(-1, 1, (4, 2)) * ([17, 12] if tilt else [4, 3])
    pad = r.randint(-4, 8)
    dst -= dst.min(axis=0) - pad
    size = np.ceil(dst.max(axis=0) + pad).astype(int)
    T = cv.getPerspectiveTransform(corners, dst)
    oh = r.randint(37, 67) if effect == "soft" else r.randint(78, 162)
    ow = round(oh * size[0] / size[1])
    T = np.diag([ow / size[0], oh / size[1], 1]) @ T
    a = cv.warpPerspective(
        np.clip(a, 0, 255).astype(np.uint8),
        T,
        (ow, oh),
        flags=cv.INTER_LINEAR,
        borderValue=tuple(map(float, outer)),
    )
    blur = u(0.66, 1.14) if effect == "soft" else u(0.3, 0.72)
    a = cv.GaussianBlur(a, (0, 0), blur)
    a = np.clip(
        a.astype(float) + rng.normal(0, u(0.5, 3.3), (oh, ow, 1)), 0, 255
    ).astype(np.uint8)
    quality = r.randint(52, 77) if effect == "soft" else r.randint(79, 97)
    raw = cv.imencode(
        ".jpg", cv.cvtColor(a, cv.COLOR_RGB2BGR), [cv.IMWRITE_JPEG_QUALITY, quality]
    )[1].tobytes()

    def project(arr):
        p = np.asarray(arr, dtype=np.float64)
        out = cv.perspectiveTransform(
            p.reshape(1, -1, 2), T @ np.vstack([shear, [0, 0, 1]])
        )
        return out.reshape(p.shape).round(2).tolist()

    record = dict(
        id=index,
        seed=seed,
        file=f"images/{index:05}.jpg",
        style=style,
        display="LED" if led else "LCD",
        effect=effect,
        expected=None if reject else text,
        previous=previous,
        target=text,
        reject=reject,
        unit=unit if show_unit else None,
        dot=project(dot) if dot else None,
        polygons=project(points),
        angle=round(angle, 2),
        width=ow,
        height=oh,
        sha256=hashlib.sha256(raw).hexdigest(),
    )
    return raw, record


def generate(root, count, seed):
    root = Path(root)
    (root / "images").mkdir(exist_ok=True, parents=True)
    records = []
    with (root / "labels.jsonl").open("w", encoding="utf8") as f:
        for i in range(count):
            raw, d = render(i, seed)
            (root / d["file"]).write_bytes(raw)
            f.write(json.dumps(d) + "\n")
            records.append(d)
    with (root / "labels.csv").open("w", encoding="utf8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "file",
                "display",
                "style",
                "effect",
                "expected",
                "reject",
                "dot_x",
                "dot_y",
            ]
        )
        for d in records:
            w.writerow(
                [
                    d[k]
                    for k in (
                        "file",
                        "display",
                        "style",
                        "effect",
                        "expected",
                        "reject",
                    )
                ]
                + (d["dot"] or ["", ""])
            )
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=288)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("out/synthetic"))
    args = parser.parse_args()
    if not 0 < args.count or args.seed < 0:
        parser.error("positive count and non-negative seed required")
    records = generate(args.out, args.count, args.seed)
    template = (
        Path(__file__).with_name("synth_gallery.html").read_text(encoding="utf-8-sig")
    )
    (args.out / "index.html").write_text(
        template.replace("/*SAMPLES*/", json.dumps(records)), encoding="utf8"
    )
    print(
        args.out,
        len(records),
        "samples,",
        sum(q["reject"] for q in records),
        "refresh frames",
    )


if __name__ == "__main__":
    main()

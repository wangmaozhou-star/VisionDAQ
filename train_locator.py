"""Synthetic full-frame generator, GPU trainer, and ONNX exporter for the 3-orientation QuadLocator."""

import argparse
import json
import math
import random
import time
from pathlib import Path

import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset

from locator import LOC_H, LOC_W, NUM_ORI, STRIDE, build_torch_locator, decode_heatmap, quad_iou
from synth import LCD, LED, SEG, color as hex_color, reading, segment

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out/phase4"
STUDIO_DIR = ROOT / "data/studio3"

EXTRA_LCD = [
    ("green_bl", "1ee03a", "0b3211"),
    ("lime_bl", "34c642", "133416"),
    ("amber_bl", "f29b1d", "3f2208"),
    ("orange_bl", "e8741a", "3c1b09"),
    ("cyan_bl", "38d6d0", "0c3035"),
    ("pale_blue", "a7c7e7", "1e2c42"),
    ("light_gray", "cfd3cf", "252826"),
    ("dim_gray", "878c86", "282c2b"),
]
EXTRA_LED = [
    ("deep_red", "080405", "ff2818"),
    ("royal_blue", "040814", "2a8cff"),
    ("warm_amber", "120a04", "ff8c1a"),
    ("emerald", "051008", "22ff66"),
]
UNITS = ["V", "A", "mV", "mA", "kWh", "Hz", "C", "W", "kW", "rpm", "bar", "g"]
DISTRACTORS = [
    "kWh", "EM101+", "CUM", "OK", "DC 5V", "20A MAX", "45184362", "11/13",
    "1200 imp", "TEMP", "HOLD", "AUTO", "CH1", "CH2", "MAX", "MIN",
    "24.5", "36.8", "1024", "88.4", "12:30", "0042", "3.30V", "50.0Hz",
    "DIGITAL THERMOMETER", "OUTPUT I", "OUTPUT II", "PROSKIT",
]


def quad_orientation_bin(q):
    """Map ordered quad [TL, TR, BR, BL] to 3 orientation bins: 0=upright, 1=CW90, 2=CCW90."""
    u = q[1] - q[0]
    ang = math.degrees(math.atan2(float(u[1]), float(u[0])))
    if -45.0 <= ang <= 45.0:
        return 0
    if 45.0 < ang <= 135.0:
        return 1
    if -135.0 <= ang < -45.0:
        return 2
    return -1  # Ignore 180° inverted quads (ambiguous on symmetric digits like 0000/2.75)


def studio3_line_quad(row):
    """Extract ordered [TL, TR, BR, BL] reading-line quad from studio3 chars + dot."""
    chars = row["chars"]
    digits = [np.asarray(c["quad"], np.float32) for c in chars if c["char"] != "-"]
    all_pts = [np.asarray(c["quad"], np.float32) for c in chars]
    if not digits:
        return None
    u_vecs, v_vecs = [], []
    for q in digits:
        u_vecs.append(q[1] - q[0])
        u_vecs.append(q[2] - q[3])
        v_vecs.append(q[3] - q[0])
        v_vecs.append(q[2] - q[1])
    u = np.mean(u_vecs, axis=0)
    v = np.mean(v_vecs, axis=0)
    un, vn = float(np.linalg.norm(u)), float(np.linalg.norm(v))
    if un < 1e-3 or vn < 1e-3:
        return None
    u /= un
    v /= vn
    B = np.stack([u, v], axis=1)
    if abs(np.linalg.det(B)) < 0.2:
        return None
    Binv = np.linalg.inv(B)
    origin = np.mean(np.concatenate(digits, axis=0), axis=0)

    pts = np.concatenate(all_pts, axis=0)
    if row.get("dot") is not None:
        pts = np.vstack([pts, np.asarray(row["dot"], np.float32)[None]])
    ab = (pts - origin) @ Binv.T
    a0, a1 = float(ab[:, 0].min()), float(ab[:, 0].max())
    dab = (np.concatenate(digits, axis=0) - origin) @ Binv.T
    b0 = float(min(dab[:, 1].min(), ab[:, 1].min()))
    b1 = float(max(dab[:, 1].max(), ab[:, 1].max()))

    # Slight 3.5% horizontal / 4% vertical pad so thin edge '1' and '-' are never clipped
    da = (a1 - a0) * 0.035
    db = (b1 - b0) * 0.04
    a0, a1 = a0 - da, a1 + da
    b0, b1 = b0 - db, b1 + db

    return np.array(
        [
            origin + a0 * u + b0 * v,
            origin + a1 * u + b0 * v,
            origin + a1 * u + b1 * v,
            origin + a0 * u + b1 * v,
        ],
        np.float32,
    )


def load_studio3_train():
    items = []
    labels_path = STUDIO_DIR / "labels.jsonl"
    if not labels_path.exists():
        return items
    for line in labels_path.read_text("utf8").splitlines():
        row = json.loads(line)
        if row.get("status") != "synthetic" or row["settings"]["device"] == "scale":
            continue
        quad = studio3_line_quad(row)
        if quad is None:
            continue
        im = cv.imread(str(STUDIO_DIR / row["file"]))
        if im is not None:
            items.append((im, quad))
    return items


def draw_hard_distractors(bg, r):
    """Draw realistic non-7-seg false-positive traps: subtitles, barcodes, breadboard dot grids."""
    h, w = bg.shape[:2]
    # 1) Breadboard dot grid (trap from USB power test setups)
    if r.random() < 0.25:
        gx0 = r.randint(0, w // 3)
        gy0 = r.randint(h // 2, max(h // 2 + 1, h - 45))
        gw = r.randint(120, min(w - gx0, 320))
        gh = r.randint(35, min(h - gy0, 90))
        cv.rectangle(bg, (gx0, gy0), (gx0 + gw, gy0 + gh), (225, 225, 220), -1)
        step = r.randint(7, 11)
        for yy in range(gy0 + 6, gy0 + gh - 4, step):
            for xx in range(gx0 + 6, gx0 + gw - 4, step):
                cv.rectangle(bg, (xx, yy), (xx + 3, yy + 3), (45, 45, 45), -1)
    # 2) Subtitle overlay banner (trap from YouTube demo clips)
    if r.random() < 0.22:
        sy = r.randint(int(h * 0.55), h - 32)
        sx = r.randint(10, 60)
        sw = r.randint(180, w - sx - 10)
        cv.rectangle(bg, (sx, sy), (sx + sw, sy + 24), (15, 15, 15), -1)
        cv.putText(
            bg,
            "Sample reading voltage test 12.34V",
            (sx + 6, sy + 17),
            cv.FONT_HERSHEY_SIMPLEX,
            0.46,
            (235, 235, 235),
            1,
            cv.LINE_AA,
        )
    # 3) Barcode + serial number plate (trap from energy meters)
    if r.random() < 0.25:
        bx = r.randint(20, max(21, w - 150))
        by = r.randint(20, max(21, h - 45))
        cv.rectangle(bg, (bx, by), (bx + 120, by + 32), (210, 210, 205), -1)
        cv.putText(bg, "45180024", (bx + 8, by + 13), cv.FONT_HERSHEY_SIMPLEX, 0.42, (25, 25, 25), 1, cv.LINE_AA)
        for xx in range(bx + 6, bx + 114, 4):
            if r.random() < 0.65:
                cv.line(bg, (xx, by + 16), (xx, by + 29), (20, 20, 20), r.choice([1, 2]))


def make_background(r, rng, w=LOC_W, h=LOC_H, bg_patches=None):
    mode = r.randrange(5)
    if mode == 0 and bg_patches:
        patch = r.choice(bg_patches)
        bg = cv.resize(patch, (w, h), interpolation=cv.INTER_LINEAR).astype(np.float32)
        bg *= r.uniform(0.55, 1.35)
    elif mode == 1:
        c1 = np.array([r.randint(20, 220) for _ in range(3)], np.float32)
        if r.random() < 0.65:
            c1 = c1.mean() + (c1 - c1.mean()) * r.uniform(0.05, 0.35)
        c2 = np.clip(c1 + np.array([r.randint(-55, 55) for _ in range(3)], np.float32), 5, 245)
        gx = np.linspace(0, 1, w, dtype=np.float32)[None, :, None]
        gy = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
        a = r.uniform(-1, 1)
        t = np.clip(0.5 + a * (gx - 0.5) + (1 - abs(a)) * (gy - 0.5), 0, 1)
        bg = c1 * (1 - t) + c2 * t
    elif mode == 2:
        base = np.array([r.randint(25, 165) for _ in range(3)], np.float32)
        bg = np.full((h, w, 3), base, np.float32)
        step = r.randint(18, 44)
        lc = tuple(int(np.clip(c + r.randint(-30, 50), 0, 255)) for c in base)
        for x in range(0, w, step):
            cv.line(bg, (x, 0), (x, h), lc, 1)
        for y in range(0, h, step):
            cv.line(bg, (0, y), (w, y), lc, 1)
    else:
        base = np.array([r.randint(25, 200) for _ in range(3)], np.float32)
        if r.random() < 0.75:
            gray = base.mean()
            base = gray + (base - gray) * r.uniform(0.05, 0.35)
        small = base + rng.normal(0, r.uniform(8, 25), (h // 16, w // 16, 3)).astype(np.float32)
        bg = cv.resize(small, (w, h), interpolation=cv.INTER_CUBIC)

    for _ in range(r.randint(2, 7)):
        g = r.randint(20, 210)
        col = tuple(int(np.clip(g + r.randint(-28, 28), 0, 255)) for _ in range(3))
        if r.random() < 0.65:
            x0, y0 = r.randint(-20, w - 10), r.randint(-20, h - 10)
            x1, y1 = x0 + r.randint(20, w // 2), y0 + r.randint(15, h // 2)
            cv.rectangle(bg, (x0, y0), (x1, y1), col, -1 if r.random() < 0.7 else r.randint(1, 3))
        else:
            cv.line(bg, (r.randint(0, w), r.randint(0, h)), (r.randint(0, w), r.randint(0, h)), col, r.randint(1, 4), cv.LINE_AA)

    for _ in range(r.randint(1, 5)):
        txt = r.choice(DISTRACTORS)
        font = r.choice([cv.FONT_HERSHEY_SIMPLEX, cv.FONT_HERSHEY_DUPLEX, cv.FONT_HERSHEY_COMPLEX_SMALL])
        scale = r.uniform(0.32, 0.85)
        col = tuple(r.randint(15, 235) for _ in range(3))
        org = (r.randint(5, max(6, w - 70)), r.randint(15, h - 5))
        cv.putText(bg, txt, org, font, scale, col, r.randint(1, 2), cv.LINE_AA)

    bg = np.clip(bg, 0, 255).astype(np.uint8)
    draw_hard_distractors(bg, r)
    return bg


def draw_tablet_negative(bg, r):
    h, w = bg.shape[:2]
    bw = r.randint(95, 230)
    bh = r.randint(60, 140)
    x0 = r.randint(10, max(11, w - bw - 10))
    y0 = r.randint(10, max(11, h - bh - 10))
    scr = tuple(r.randint(185, 250) for _ in range(3)) if r.random() < 0.65 else tuple(r.randint(10, 40) for _ in range(3))
    fg = tuple(r.randint(10, 60) for _ in range(3)) if scr[0] > 128 else tuple(r.randint(185, 255) for _ in range(3))
    cv.rectangle(bg, (x0 - 8, y0 - 8), (x0 + bw + 8, y0 + bh + 8), (28, 28, 32), -1)
    cv.rectangle(bg, (x0, y0), (x0 + bw, y0 + bh), scr, -1)
    val = f"{r.uniform(0, 999):.1f}"
    cv.putText(
        bg,
        val,
        (x0 + 12, y0 + int(bh * 0.70)),
        r.choice([cv.FONT_HERSHEY_SIMPLEX, cv.FONT_HERSHEY_DUPLEX]),
        bh / 56.0,
        fg,
        r.randint(2, 4),
        cv.LINE_AA,
    )


def render_2d_panel(r, rng, multi_row=False, force_led=None, prefer_short=False):
    """Render a realistic 1-row or 2-row 7-segment display panel with bezel and exact row quads."""
    u = r.uniform
    n_rows = 2 if multi_row else 1
    led = (r.random() < 0.45) if force_led is None else force_led
    same_color = r.random() < (0.25 if (multi_row and led) else 0.50)

    def pick_palette(is_led):
        pool = (LED + EXTRA_LED) if is_led else (LCD + EXTRA_LCD)
        _, bg_h, fg_h = r.choice(pool)
        bg_c = hex_color(bg_h)[::-1] + rng.uniform(-16, 16, 3)
        fg_c = hex_color(fg_h)[::-1] + rng.uniform(-16, 16, 3)
        return np.clip(bg_c, 0, 255).astype(np.float32), np.clip(fg_c, 0, 255).astype(np.float32)

    palettes = [pick_palette(led)]
    if n_rows == 2:
        if same_color:
            palettes.append(palettes[0])
        else:
            p2 = pick_palette(led)
            if led:
                # Dual LED displays share the same dark black panel background
                p2 = (palettes[0][0], p2[1])
            palettes.append(p2)

    h_char = 64
    w_char = r.randint(26, 48) if led else r.randint(24, 42)
    thick = u(0.10, 0.18) * min(h_char, w_char * 1.65)
    gap = u(0.4, 2.0)
    bevel = u(0.22, 0.50)
    pitch = round(w_char + thick + u(8, 22))
    lean = u(-0.02, 0.18)
    no_bar9 = r.random() < 0.25
    hook7 = r.random() < 0.20

    texts = []
    for _ in range(n_rows):
        if prefer_short and r.random() < 0.70:
            n_d = r.choice([3, 3, 4])
            d = "".join(r.choices("0123456789", k=n_d))
            p = r.choice([0, 1, 2])
            t = (d[:-p] + "." + d[-p:]) if p else d
            if r.random() < 0.15:
                t = "-" + t
        else:
            t = reading(r)
            if r.random() < 0.14:
                d = "".join(r.choices("0123456789", k=r.choice([5, 6])))
                t = d[:-1] + "." + d[-1]
        texts.append(t)

    max_chars = max(len(t.replace(".", "")) for t in texts)
    pad_l = r.randint(18, 54)
    pad_r = r.randint(34, 72)
    pad_t = r.randint(14, 42)
    pad_b = r.randint(14, 42)
    row_gap = r.randint(10, 36) if n_rows == 2 else 0

    screen_w = pad_l + (max_chars - 1) * pitch + w_char + pad_r
    screen_h = pad_t + n_rows * h_char + (n_rows - 1) * row_gap + pad_b

    bz_l, bz_r = r.randint(10, 44), r.randint(10, 44)
    bz_t, bz_b = r.randint(12, 48), r.randint(12, 58)
    W = screen_w + bz_l + bz_r
    H = screen_h + bz_t + bz_b

    # Realistic instrument casing colors (black, dark gray, teal, red, blue, yellow)
    case_palette = [
        (30, 32, 36), (55, 58, 62), (120, 122, 126), (95, 115, 55),
        (135, 65, 38), (45, 42, 165), (42, 145, 180),
    ]
    base_case = np.array(r.choice(case_palette), np.float32) + rng.uniform(-18, 18, 3)
    bezel_c = np.clip(base_case, 10, 230).astype(np.float32)
    panel = np.full((H, W, 3), bezel_c, np.float32)
    panel[bz_t : bz_t + screen_h, bz_l : bz_l + screen_w] = palettes[0][0]

    cv.rectangle(
        panel,
        (bz_l, bz_t),
        (bz_l + screen_w, bz_t + screen_h),
        tuple(float(np.clip(c * 0.55, 0, 255)) for c in bezel_c),
        r.randint(1, 3),
    )
    if r.random() < 0.55:
        cv.putText(
            panel,
            r.choice(["METER", "DIGITAL", "AC/DC", "kWh", "C", "POWER"]),
            (bz_l + 6, max(12, bz_t - 4)),
            cv.FONT_HERSHEY_SIMPLEX,
            0.38,
            tuple(float(np.clip(255 - c, 30, 235)) for c in bezel_c),
            1,
            cv.LINE_AA,
        )

    quads = []
    for ri, text in enumerate(texts):
        bg_c, fg_c = palettes[ri]
        chars = text.replace(".", "")
        y0 = bz_t + pad_t + ri * (h_char + row_gap)
        x0 = bz_l + pad_l + r.randint(0, max(0, (max_chars - len(chars)) * pitch))
        mask = np.zeros((H, W), np.float32)
        ghost = u(0.01, 0.07) if r.random() < 0.8 else u(0.10, 0.22)

        xs_min, xs_max = 1e9, -1e9
        ys_min, ys_max = 1e9, -1e9

        for j, ch in enumerate(chars):
            x = x0 + j * pitch
            nodes = np.array(
                [
                    (x + lean * h_char, y0),
                    (x + w_char + lean * h_char, y0),
                    (x + w_char + 0.5 * lean * h_char, y0 + h_char / 2),
                    (x + w_char, y0 + h_char),
                    (x, y0 + h_char),
                    (x + 0.5 * lean * h_char, y0 + h_char / 2),
                ],
                float,
            )
            seg_str = SEG[ch]
            if ch == "9" and no_bar9:
                seg_str = "abcfg"
            elif ch == "7" and hook7:
                seg_str = "abcf"
            for code, (a, b) in zip(
                "abcdefg", [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (5, 2)]
            ):
                val = 1.0 if code in seg_str else (0.0 if ch == "-" else ghost)
                if val > 0:
                    segment(mask, nodes[a], nodes[b], thick, gap, bevel, val)
            xs_min = min(xs_min, float(nodes[:, 0].min()) - thick * 0.6)
            xs_max = max(xs_max, float(nodes[:, 0].max()) + thick * 0.6)
            ys_min = min(ys_min, float(nodes[:, 1].min()) - thick * 0.6)
            ys_max = max(ys_max, float(nodes[:, 1].max()) + thick * 0.6)

        if "." in text:
            dot_idx = text.index(".")
            if dot_idx == 0 or (text.startswith("-") and dot_idx == 1):
                dx = x0 + (pitch if text.startswith("-") else 0) - 0.25 * (pitch - w_char)
            else:
                dx = x0 + (dot_idx - 1) * pitch + w_char + 0.5 * (pitch - w_char)
            dy = y0 + h_char - 0.1 * thick
            dr = max(2, round(thick * u(0.55, 0.95)))
            cv.circle(mask, (round(dx), round(dy)), dr, 1.0, -1, cv.LINE_AA)
            xs_min = min(xs_min, dx - dr)
            xs_max = max(xs_max, dx + dr)
            ys_max = max(ys_max, dy + dr)

        if led and r.random() < 0.75:
            glow = cv.GaussianBlur(mask, (0, 0), u(1.2, 3.6))
            mask = np.clip(mask + u(0.30, 0.80) * glow, 0, 1)

        m3 = mask[:, :, None]
        if n_rows == 2 and not same_color and not led:
            panel[y0 - 4 : y0 + h_char + 4, bz_l : bz_l + screen_w] = bg_c
        panel = panel * (1 - m3) + fg_c * m3

        if r.random() < 0.65:
            ux = int(min(bz_l + screen_w - 28, xs_max + r.randint(8, 22)))
            uy = int(y0 + h_char * r.uniform(0.55, 0.95))
            ucol = tuple(float(c) for c in fg_c)
            cv.putText(panel, r.choice(UNITS), (ux, uy), cv.FONT_HERSHEY_SIMPLEX, r.uniform(0.4, 0.68), ucol, 1, cv.LINE_AA)

        # Include clean 3.5% horizontal / 4% vertical margin so thin boundary '1' is never clipped
        bw_q, bh_q = xs_max - xs_min, ys_max - ys_min
        px, py = 0.035 * bw_q, 0.04 * bh_q
        quads.append(
            np.array(
                [
                    [xs_min - px, ys_min - py],
                    [xs_max + px, ys_min - py],
                    [xs_max + px, ys_max + py],
                    [xs_min - px, ys_max + py],
                ],
                np.float32,
            )
        )

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    grad = 1.0 + u(-0.22, 0.22) * (xx / max(W, 1) - 0.5) + u(-0.22, 0.22) * (yy / max(H, 1) - 0.5)
    panel = np.clip(panel * grad[:, :, None], 0, 255)
    if r.random() < 0.25:
        gx, gy = u(0, W), u(0, H)
        rad = u(0.15, 0.5) * max(W, H)
        glare = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2 * rad * rad))
        panel = np.clip(panel + u(25, 100) * glare[:, :, None], 0, 255)

    return panel.astype(np.uint8), quads


def planar_homography(pw, ph, target_w, center_xy, angle_deg, r, tilt_deg=14.0):
    """True 3D planar pitch/yaw + in-plane rotation homography (no arbitrary non-rectangular kite jitter)."""
    scale = target_w / max(pw, 1)
    tw = max(12.0, target_w)
    th = max(8.0, ph * scale)
    src = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], np.float32)
    corners3 = np.array(
        [[-tw / 2, -th / 2, 0.0], [tw / 2, -th / 2, 0.0], [tw / 2, th / 2, 0.0], [-tw / 2, th / 2, 0.0]],
        np.float32,
    )
    rx = math.radians(r.uniform(-tilt_deg, tilt_deg))
    ry = math.radians(r.uniform(-tilt_deg, tilt_deg))
    rz = math.radians(angle_deg)
    Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]], np.float32)
    Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]], np.float32)
    Rz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]], np.float32)
    R = Rz @ Ry @ Rx
    rot = corners3 @ R.T
    f = max(LOC_W, LOC_H) * r.uniform(1.5, 2.8)
    z = f + rot[:, 2]
    proj = np.stack([rot[:, 0] * (f / z), rot[:, 1] * (f / z)], axis=1)
    dst = proj + np.asarray(center_xy, np.float32)
    return cv.getPerspectiveTransform(src, dst.astype(np.float32))


def warp_and_paste(canvas, panel, quads, r, target_w, center_xy, angle_deg, tilt_deg=14.0):
    ph, pw = panel.shape[:2]
    H, W = canvas.shape[:2]
    M = planar_homography(pw, ph, target_w, center_xy, angle_deg, r, tilt_deg=tilt_deg)

    out_quads = []
    for q in quads:
        pts = cv.perspectiveTransform(q[None, :, :], M)[0]
        in_x = (pts[:, 0] >= 2) & (pts[:, 0] <= W - 3)
        in_y = (pts[:, 1] >= 2) & (pts[:, 1] <= H - 3)
        w_len = 0.5 * (float(np.linalg.norm(pts[1] - pts[0])) + float(np.linalg.norm(pts[2] - pts[3])))
        h_len = 0.5 * (float(np.linalg.norm(pts[3] - pts[0])) + float(np.linalg.norm(pts[2] - pts[1])))
        if not (in_x.all() and in_y.all() and w_len >= 18 and h_len >= 7 and quad_orientation_bin(pts) >= 0):
            return canvas, []
        out_quads.append(pts)

    warped = cv.warpPerspective(panel, M, (W, H), flags=cv.INTER_LINEAR, borderValue=(0, 0, 0))
    mask = cv.warpPerspective(
        np.full((ph, pw), 255, np.uint8), M, (W, H), flags=cv.INTER_NEAREST, borderValue=0
    )
    mask_f = cv.GaussianBlur(mask, (3, 3), 0).astype(np.float32)[:, :, None] / 255.0
    out = (canvas.astype(np.float32) * (1 - mask_f) + warped.astype(np.float32) * mask_f).astype(np.uint8)
    return out, out_quads


def sample_angle(r):
    """78% upright (with strong near-level prior), 22% ±90° rotated; ZERO 180° ambiguity."""
    p = r.random()
    if p < 0.44:
        return r.uniform(-5.0, 5.0)
    if p < 0.78:
        return r.uniform(-28.0, 28.0)
    return r.choice([-90.0, 90.0]) + r.uniform(-12.0, 12.0)


def apply_photometric(img, r, rng):
    out = img.astype(np.float32)
    alpha = r.uniform(0.68, 1.32)
    beta = r.uniform(-22, 22)
    out = np.clip(out * alpha + beta, 0, 255)
    if r.random() < 0.30:
        tint = np.array([r.uniform(0.86, 1.14) for _ in range(3)], np.float32)
        out = np.clip(out * tint, 0, 255)
    if r.random() < 0.35:
        out = cv.GaussianBlur(out, (0, 0), r.uniform(0.4, 2.0))
    if r.random() < 0.50:
        out = np.clip(out + rng.normal(0, r.uniform(1.5, 8.5), out.shape), 0, 255)
    out = out.astype(np.uint8)
    if r.random() < 0.35:
        ok, enc = cv.imencode(".jpg", out, [cv.IMWRITE_JPEG_QUALITY, r.randint(45, 92)])
        if ok:
            out = cv.imdecode(enc, cv.IMREAD_COLOR)
    return out


def encode_targets(quads):
    """Build 3-orientation heatmap (3, gh, gw), offsets (24, gh, gw), and mask (3, gh, gw)."""
    gh, gw = LOC_H // STRIDE, LOC_W // STRIDE
    hm = np.zeros((NUM_ORI, gh, gw), np.float32)
    off = np.zeros((NUM_ORI * 8, gh, gw), np.float32)
    mask = np.zeros((NUM_ORI, gh, gw), np.float32)
    best_dist = np.full((NUM_ORI, gh, gw), 1e9, np.float32)

    gy_grid, gx_grid = np.mgrid[0:gh, 0:gw].astype(np.float32)
    for q in quads:
        ori = quad_orientation_bin(q)
        if ori < 0:
            continue
        cx, cy = float(q[:, 0].mean()), float(q[:, 1].mean())
        gx_f, gy_f = cx / STRIDE - 0.5, cy / STRIDE - 0.5
        gx_i = int(np.clip(round(gx_f), 0, gw - 1))
        gy_i = int(np.clip(round(gy_f), 0, gh - 1))

        bw = float(q[:, 0].max() - q[:, 0].min()) / STRIDE
        bh = float(q[:, 1].max() - q[:, 1].min()) / STRIDE
        sig_x = float(np.clip(bw * 0.14, 0.8, 2.5))
        sig_y = float(np.clip(bh * 0.14, 0.75, 2.2))
        g = np.exp(-0.5 * (((gx_grid - gx_f) / sig_x) ** 2 + ((gy_grid - gy_f) / sig_y) ** 2))
        hm[ori] = np.maximum(hm[ori], g)
        hm[ori, gy_i, gx_i] = 1.0

        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                ny, nx = gy_i + dy, gx_i + dx
                if 0 <= ny < gh and 0 <= nx < gw:
                    dist = (nx - gx_f) ** 2 + (ny - gy_f) ** 2
                    if dist < best_dist[ori, ny, nx]:
                        best_dist[ori, ny, nx] = dist
                        cell_cx = (nx + 0.5) * STRIDE
                        cell_cy = (ny + 0.5) * STRIDE
                        rel = np.stack(
                            [(q[:, 0] - cell_cx) / LOC_W, (q[:, 1] - cell_cy) / LOC_H],
                            axis=1,
                        ).reshape(8)
                        off[ori * 8 : (ori + 1) * 8, ny, nx] = rel
                        mask[ori, ny, nx] = 1.0
    return hm, off, mask


def generate_scene(seed, studio_items, bg_patches):
    r = random.Random(seed)
    rng = np.random.default_rng(seed)
    mode = r.random()

    # 14% pure negative / tablet / cluttered empty frame
    if mode < 0.14:
        canvas = make_background(r, rng, bg_patches=bg_patches)
        if r.random() < 0.55:
            draw_tablet_negative(canvas, r)
        return apply_photometric(canvas, r, rng), []

    # 30% 3D studio3 non-scale renders
    if mode < 0.44 and studio_items:
        canvas = make_background(r, rng, bg_patches=bg_patches)
        if r.random() < 0.50:
            im, q = r.choice(studio_items)
            ang = sample_angle(r)
            for _ in range(4):
                tw = r.uniform(140, 260) if abs(ang) > 45 else r.uniform(160, 420)
                cx = r.uniform(LOC_W * 0.28, LOC_W * 0.72)
                cy = r.uniform(LOC_H * 0.28, LOC_H * 0.72)
                c_try, out_q = warp_and_paste(canvas, im, [q], r, tw, (cx, cy), ang, tilt_deg=6.0)
                if out_q:
                    canvas = c_try
                    break
            else:
                out_q = []
            return apply_photometric(canvas, r, rng), out_q
        else:
            n_inst = r.choice([2, 2, 3])
            out_q = []
            base_ang = sample_angle(r)
            for k in range(n_inst):
                im, q = r.choice(studio_items)
                x0, y0 = q[:, 0].min(), q[:, 1].min()
                x1, y1 = q[:, 0].max(), q[:, 1].max()
                bw, bh = x1 - x0, y1 - y0
                cx0 = max(0, int(x0 - bw * r.uniform(0.25, 0.7)))
                cy0 = max(0, int(y0 - bh * r.uniform(0.45, 1.0)))
                cx1 = min(im.shape[1], int(x1 + bw * r.uniform(0.25, 0.7)))
                cy1 = min(im.shape[0], int(y1 + bh * r.uniform(0.45, 1.0)))
                sub = im[cy0:cy1, cx0:cx1]
                sub_q = q - np.array([cx0, cy0], np.float32)
                tw = r.uniform(80, 155)
                cx = LOC_W * ((k + 0.5) / n_inst) + r.uniform(-20, 20)
                cy = r.uniform(LOC_H * 0.30, LOC_H * 0.70)
                c_try, q_try = warp_and_paste(canvas, sub, [sub_q], r, tw, (cx, cy), base_ang + r.uniform(-6, 6), tilt_deg=8.0)
                if q_try and all(quad_iou(q_try[0], eq) < 0.05 for eq in out_q):
                    canvas = c_try
                    out_q.extend(q_try)
            return apply_photometric(canvas, r, rng), out_q

    # 56% Procedural 2D scenes: closeup, single, dual_row (heavy LED+LCD), triple_meter (small 3-digit LCD)
    layout = r.choice(["closeup", "closeup", "single", "dual_row", "dual_row", "dual_led", "multi_meter", "multi_meter"])
    if layout == "closeup":
        panel, qs = render_2d_panel(r, rng, multi_row=(r.random() < 0.25))
        ph, pw = panel.shape[:2]
        pad = max(ph, pw) // 2
        bezel_col = tuple(int(c) for c in np.median(panel[:4, :], axis=(0, 1)))
        big = cv.copyMakeBorder(panel, pad, pad, pad, pad, cv.BORDER_CONSTANT, value=bezel_col)
        qs_big = [q + np.array([pad, pad], np.float32) for q in qs]
        ang = r.uniform(-22, 22) if r.random() < 0.82 else r.choice([-90.0, 90.0]) + r.uniform(-10, 10)
        canvas = np.full((LOC_H, LOC_W, 3), bezel_col, np.uint8)
        out_q = []
        for _ in range(4):
            tw = LOC_W * (r.uniform(0.75, 1.2) if abs(ang) > 45 else r.uniform(0.95, 1.75))
            cx, cy = LOC_W * r.uniform(0.42, 0.58), LOC_H * r.uniform(0.42, 0.58)
            c_try, out_q = warp_and_paste(canvas, big, qs_big, r, tw, (cx, cy), ang, tilt_deg=11.0)
            if out_q:
                canvas = c_try
                break
        if not out_q:
            canvas, out_q = warp_and_paste(canvas, big, qs_big, r, LOC_W * 1.1, (LOC_W * 0.5, LOC_H * 0.5), r.uniform(-8, 8), tilt_deg=6.0)
        return apply_photometric(canvas, r, rng), out_q

    canvas = make_background(r, rng, bg_patches=bg_patches)
    if r.random() < 0.25:
        draw_tablet_negative(canvas, r)
    out_q = []
    base_ang = sample_angle(r)

    if layout == "single":
        panel, qs = render_2d_panel(r, rng, multi_row=False)
        for _ in range(4):
            tw = r.uniform(115, 235) if abs(base_ang) > 45 else r.uniform(125, 360)
            cx, cy = r.uniform(LOC_W * 0.28, LOC_W * 0.72), r.uniform(LOC_H * 0.28, LOC_H * 0.72)
            c_try, out_q = warp_and_paste(canvas, panel, qs, r, tw, (cx, cy), base_ang, tilt_deg=13.0)
            if out_q:
                canvas = c_try
                break
    elif layout in ("dual_row", "dual_led"):
        force_led = True if layout == "dual_led" else None
        panel, qs = render_2d_panel(r, rng, multi_row=True, force_led=force_led)
        for _ in range(4):
            tw = r.uniform(120, 220) if abs(base_ang) > 45 else r.uniform(155, 350)
            cx, cy = r.uniform(LOC_W * 0.34, LOC_W * 0.66), r.uniform(LOC_H * 0.34, LOC_H * 0.66)
            c_try, out_q = warp_and_paste(canvas, panel, qs, r, tw, (cx, cy), base_ang, tilt_deg=11.0)
            if out_q:
                canvas = c_try
                break
    else:
        # Side-by-side 2 or 3 small bench meters (including small 3-digit gray LCDs!)
        n_m = r.choice([2, 3, 3])
        ang_m = r.uniform(-8, 8) if r.random() < 0.8 else sample_angle(r)
        for k in range(n_m):
            panel, qs = render_2d_panel(r, rng, multi_row=False, force_led=(r.random() < 0.25), prefer_short=True)
            tw = r.uniform(76, 138)
            cx = LOC_W * ((k + 0.5) / n_m) + r.uniform(-18, 18)
            cy = r.uniform(LOC_H * 0.28, LOC_H * 0.72)
            c_try, q_try = warp_and_paste(canvas, panel, qs, r, tw, (cx, cy), ang_m + r.uniform(-5, 5), tilt_deg=9.0)
            if q_try and all(quad_iou(nq, eq) < 0.05 for nq in q_try for eq in out_q):
                canvas = c_try
                out_q.extend(q_try)

    return apply_photometric(canvas, r, rng), out_q


class SyntheticQuadDataset(IterableDataset):
    def __init__(self, studio_items, bg_patches, base_seed=200000):
        super().__init__()
        self.studio_items = studio_items
        self.bg_patches = bg_patches
        self.base_seed = base_seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info is not None else 0
        stride = info.num_workers if info is not None else 1
        idx = wid
        while True:
            img, quads = generate_scene(self.base_seed + idx, self.studio_items, self.bg_patches)
            hm, off, mask = encode_targets(quads)
            rgb = cv.cvtColor(img, cv.COLOR_BGR2RGB).astype(np.float32) / 255.0
            x = np.transpose(rgb, (2, 0, 1))
            yield torch.from_numpy(x), torch.from_numpy(hm), torch.from_numpy(off), torch.from_numpy(mask)
            idx += stride


def extract_bg_patches(studio_items):
    patches = []
    for im, _ in studio_items[:200]:
        patches.append(im[:, :70].copy())
        patches.append(im[:, -70:].copy())
    return patches


def centernet_focal_loss(pred_logits, target):
    pred = torch.sigmoid(pred_logits).clamp(1e-5, 1.0 - 1e-5)
    pos = target.eq(1.0).float()
    neg = target.lt(1.0).float()
    neg_w = torch.pow(1.0 - target, 4.0)
    pos_loss = -torch.log(pred) * torch.pow(1.0 - pred, 2.0) * pos
    neg_loss = -torch.log(1.0 - pred) * torch.pow(pred, 2.0) * neg_w * neg
    num_pos = pos.sum().clamp_min(1.0)
    return (pos_loss.sum() + neg_loss.sum()) / num_pos


def save_preview(studio_items, bg_patches):
    OUT.mkdir(parents=True, exist_ok=True)
    tiles = []
    for i in range(16):
        img, quads = generate_scene(66000 + i, studio_items, bg_patches)
        vis = img.copy()
        for j, q in enumerate(quads):
            pts = np.rint(q).astype(np.int32)
            cv.polylines(vis, [pts], True, (0, 255, 0), 2, cv.LINE_AA)
            cv.circle(vis, tuple(pts[0]), 4, (0, 0, 255), -1)
            cv.circle(vis, tuple(pts[1]), 4, (255, 255, 0), -1)
        vis = cv.resize(vis, (360, 230))
        cv.putText(vis, f"#{i} n={len(quads)}", (6, 18), cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv.putText(vis, f"#{i} n={len(quads)}", (6, 18), cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        tiles.append(vis)
    grid = np.vstack([np.hstack(tiles[k : k + 4]) for k in range(0, 16, 4)])
    p = OUT / "locator_train_samples.png"
    cv.imwrite(str(p), grid)
    print("Saved preview:", p, flush=True)


def evaluate_val(net, val_scenes):
    net.eval()
    tp = fp = fn = 0
    ious = []
    with torch.inference_mode():
        for img, gt_quads in val_scenes:
            rgb = cv.cvtColor(img, cv.COLOR_BGR2RGB).astype(np.float32) / 255.0
            x = torch.from_numpy(np.transpose(rgb, (2, 0, 1))[None]).cuda()
            hm, off = net(x)
            dets = decode_heatmap(
                hm.cpu().numpy(),
                off.cpu().numpy(),
                (1.0, 0, 0, LOC_W, LOC_H),
                score_thresh=0.35,
            )
            matched = set()
            for d in dets:
                best_iou, best_j = 0.0, -1
                for j, gq in enumerate(gt_quads):
                    if j in matched:
                        continue
                    v = quad_iou(d["quad"], gq)
                    if v > best_iou:
                        best_iou, best_j = v, j
                if best_iou >= 0.5 and best_j >= 0:
                    tp += 1
                    matched.add(best_j)
                    ious.append(best_iou)
                else:
                    fp += 1
            fn += len(gt_quads) - len(matched)
    net.train()
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    mean_iou = float(np.mean(ious)) if ious else 0.0
    return dict(tp=tp, fp=fp, fn=fn, precision=round(prec, 4), recall=round(rec, 4), mean_iou=round(mean_iou, 4))


def export_onnx(net):
    import onnxruntime as ort

    net_cpu = build_torch_locator()
    net_cpu.load_state_dict({k: v.cpu() for k, v in net.state_dict().items()})
    net_cpu.eval()
    onnx_path = OUT / "locator.onnx"
    dummy = torch.zeros(1, 3, LOC_H, LOC_W)
    torch.onnx.export(
        net_cpu,
        dummy,
        str(onnx_path),
        input_names=["image"],
        output_names=["heatmap", "quad_off"],
        dynamic_axes={"image": {0: "batch"}, "heatmap": {0: "batch"}, "quad_off": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(7)
    x_np = rng.random((1, 3, LOC_H, LOC_W), dtype=np.float32)
    with torch.inference_mode():
        t_hm, t_off = net_cpu(torch.from_numpy(x_np))
    o_hm, o_off = sess.run(None, {"image": x_np})
    err_hm = float(np.max(np.abs(t_hm.numpy() - o_hm)))
    err_off = float(np.max(np.abs(t_off.numpy() - o_off)))
    assert err_hm < 1e-4 and err_off < 1e-4, (err_hm, err_off)

    times = []
    for _ in range(60):
        t0 = time.perf_counter()
        sess.run(None, {"image": x_np})
        times.append((time.perf_counter() - t0) * 1000.0)
    print(
        f"Exported {onnx_path} ({onnx_path.stat().st_size} bytes) | "
        f"max_err=({err_hm:.2e}, {err_off:.2e}) | "
        f"CPU 2-thread median={np.median(times):.2f}ms p95={np.percentile(times, 95):.2f}ms",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=2600)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--preview-only", action="store_true")
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    if args.export_only:
        net = build_torch_locator()
        state = torch.load(OUT / "locator.pt", map_location="cpu", weights_only=True)
        net.load_state_dict(state["weights"])
        export_onnx(net)
        return

    print("Loading studio3 non-scale renders...", flush=True)
    studio_items = load_studio3_train()
    bg_patches = extract_bg_patches(studio_items)
    print(f"Loaded {len(studio_items)} studio3 training renders (scale excluded)", flush=True)
    save_preview(studio_items, bg_patches)
    if args.preview_only:
        return

    val_scenes = [generate_scene(950000 + i, studio_items, bg_patches) for i in range(240)]
    print(
        f"Prepared 240 synth val scenes ({sum(len(q) for _, q in val_scenes)} target lines, "
        f"{sum(len(q) == 0 for _, q in val_scenes)} empty negatives)",
        flush=True,
    )

    torch.manual_seed(408)
    net = build_torch_locator().cuda()
    n_params = sum(p.numel() for p in net.parameters())
    print(f"QuadLocator v2 params: {n_params} ({LOC_W}x{LOC_H}, {NUM_ORI} ori)", flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=2.0e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=3e-5)
    scaler = torch.amp.GradScaler("cuda")

    ds = SyntheticQuadDataset(studio_items, bg_patches, base_seed=200000)
    loader = DataLoader(ds, batch_size=args.batch, num_workers=args.workers, pin_memory=True)
    it = iter(loader)

    t0 = time.time()
    best_score = -1.0
    best_state = None
    history = []

    for step in range(1, args.steps + 1):
        x, hm_t, off_t, mask_t = next(it)
        x = x.cuda(non_blocking=True)
        hm_t = hm_t.cuda(non_blocking=True)
        off_t = off_t.cuda(non_blocking=True)
        mask_t = mask_t.cuda(non_blocking=True)  # (B, 3, gh, gw)
        mask_off = mask_t.repeat_interleave(8, dim=1)  # (B, 24, gh, gw)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            hm_p, off_p = net(x)
            l_hm = centernet_focal_loss(hm_p.float(), hm_t)
            denom = mask_off.sum().clamp_min(1.0)
            l_off = (F.smooth_l1_loss(off_p.float(), off_t, reduction="none", beta=0.02) * mask_off).sum() / denom
            loss = l_hm + 18.0 * l_off

        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        scaler.step(opt)
        scaler.update()
        sched.step()

        if step % 200 == 0 or step == args.steps:
            val = evaluate_val(net, val_scenes)
            f1 = 2 * val["precision"] * val["recall"] / max(val["precision"] + val["recall"], 1e-6)
            combo = f1 * 0.7 + val["mean_iou"] * 0.3
            rec = dict(step=step, loss=round(loss.item(), 4), l_hm=round(l_hm.item(), 4), l_off=round(l_off.item(), 4), f1=round(f1, 4), elapsed=round(time.time() - t0, 1), **val)
            history.append(rec)
            print(
                f"step {step:4d}/{args.steps} | loss={rec['loss']:.4f} (hm={rec['l_hm']:.3f} off={rec['l_off']:.4f}) | "
                f"val P={val['precision']:.3f} R={val['recall']:.3f} F1={f1:.3f} IoU={val['mean_iou']:.3f} "
                f"(tp={val['tp']} fp={val['fp']} fn={val['fn']}) | {rec['elapsed']}s",
                flush=True,
            )
            if combo >= best_score:
                best_score = combo
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    torch.save(
        dict(weights=best_state, params=n_params, steps=args.steps, best_score=best_score, history=history),
        OUT / "locator.pt",
    )
    print(f"Saved {OUT / 'locator.pt'} (best combo={best_score:.4f})", flush=True)


if __name__ == "__main__":
    main()

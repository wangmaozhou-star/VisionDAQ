"""Build frozen ground-truth geometry and transcription sheets for the Mendeley CC0 dataset (168 real energy meters)."""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/mendeley_cc0"
OUT = ROOT / "out/phase4"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def fit_oriented_quad(anns):
    """Fit an ordered [TL, TR, BR, BL] reading-line quad from COCO per-digit bboxes."""
    boxes = sorted(anns, key=lambda a: a["bbox"][0] + 0.5 * a["bbox"][2])
    centers = np.array(
        [[b["bbox"][0] + 0.5 * b["bbox"][2], b["bbox"][1] + 0.5 * b["bbox"][3]] for b in boxes],
        np.float32,
    )
    widths = np.array([b["bbox"][2] for b in boxes], np.float32)
    heights = np.array([b["bbox"][3] for b in boxes], np.float32)

    # Line direction from least-squares fit of digit centers (left to right)
    dx = centers[-1, 0] - centers[0, 0]
    if len(centers) >= 2 and abs(dx) > 1e-3:
        vx, vy = np.polyfit(centers[:, 0], centers[:, 1], 1)
        u = np.array([1.0, float(vx)], np.float32)
        u /= np.linalg.norm(u)
    else:
        u = np.array([1.0, 0.0], np.float32)
    # Downward normal perpendicular to u
    v = np.array([-u[1], u[0]], np.float32)
    if v[1] < 0:
        v = -v

    # Project all 4 corners of every digit box onto (u, v) frame around mean center
    origin = centers.mean(0)
    corners = []
    for b in boxes:
        x, y, bw, bh = b["bbox"]
        corners.extend([[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]])
    pts = np.array(corners, np.float32) - origin
    pu = pts @ u
    pv = pts @ v
    u0, u1 = float(pu.min()), float(pu.max())
    v0, v1 = float(pv.min()), float(pv.max())

    quad = np.array(
        [
            origin + u0 * u + v0 * v,  # TL
            origin + u1 * u + v0 * v,  # TR
            origin + u1 * u + v1 * v,  # BR
            origin + u0 * u + v1 * v,  # BL
        ],
        np.float32,
    )
    # Compute uniform height ratio (min/max digit height) to flag subscript decimal digits
    h_ratio = float(heights.min() / max(heights.max(), 1.0))
    angle_deg = float(np.degrees(np.arctan2(u[1], u[0])))
    return quad.tolist(), round(angle_deg, 2), round(h_ratio, 3)


def warp_quad(im, quad, pad_x=0.07, pad_y=0.10):
    """Perspective-rectify an ordered [TL, TR, BR, BL] quad with relative padding."""
    q = np.asarray(quad, np.float32)
    u = q[1] - q[0]
    v = q[3] - q[0]
    w_len = float(np.linalg.norm(u))
    h_len = float(np.linalg.norm(v))
    if w_len < 4 or h_len < 4:
        return None
    src = np.array(
        [
            q[0] - pad_x * u - pad_y * v,
            q[1] + pad_x * u - pad_y * v,
            q[2] + pad_x * u + pad_y * v,
            q[3] - pad_x * u + pad_y * v,
        ],
        np.float32,
    )
    out_w = max(40, round(w_len * (1 + 2 * pad_x)))
    out_h = max(16, round(h_len * (1 + 2 * pad_y)))
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], np.float32)
    M = cv.getPerspectiveTransform(src, dst)
    return cv.warpPerspective(im, M, (out_w, out_h), flags=cv.INTER_AREA, borderMode=cv.BORDER_REPLICATE)


def build_catalog():
    OUT.mkdir(parents=True, exist_ok=True)
    coco = json.loads(
        (DATA / "export-coco-2019-06-11T14_40_00.348423.json").read_text("utf8")
    )
    imgs = [p for p in (DATA / "images").rglob("*.*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    by_name = {p.name.lower(): p for p in imgs}
    cats = {c["id"]: c["name"].replace("Text ", "") for c in coco["categories"]}
    anns_by_img = defaultdict(list)
    for a in coco["annotations"]:
        anns_by_img[a["image_id"]].append(a)

    records = []
    for im in coco["images"]:
        tail = im["file_name"].split("-")[-1].lower()
        p = by_name[tail]
        anns = sorted(anns_by_img[im["id"]], key=lambda a: a["bbox"][0] + 0.5 * a["bbox"][2])
        if not anns:
            continue
        cond = p.parent.name
        quad, angle_deg, h_ratio = fit_oriented_quad(anns)
        coco_digits = "".join(cats[a["category_id"]] for a in anns)
        xs = [a["bbox"][0] for a in anns]
        ys = [a["bbox"][1] for a in anns]
        rs = [a["bbox"][0] + a["bbox"][2] for a in anns]
        bs = [a["bbox"][1] + a["bbox"][3] for a in anns]
        records.append(
            dict(
                id=p.stem,
                file=str(p.relative_to(ROOT)).replace("\\", "/"),
                condition=cond,
                width=im["width"],
                height=im["height"],
                sha256=sha256(p),
                n_digits=len(anns),
                coco_digits=coco_digits,
                bbox=[round(min(xs), 1), round(min(ys), 1), round(max(rs), 1), round(max(bs), 1)],
                quad=[[round(x, 1), round(y, 1)] for x, y in quad],
                angle_deg=angle_deg,
                height_ratio=h_ratio,
                license="CC0-1.0",
                source="https://data.mendeley.com/datasets/fnn44p4mj8/1",
            )
        )

    records.sort(key=lambda r: (r["condition"], int(r["id"]) if r["id"].isdigit() else 9999))
    (OUT / "mendeley_catalog.json").write_text(json.dumps(records, indent=2), "utf8")

    # Select stratified 40-image unseen transcription subset (4-6 digits, uniform height >= 0.65)
    by_cond = defaultdict(list)
    for r in records:
        if 4 <= r["n_digits"] <= 6 and r["height_ratio"] >= 0.65:
            by_cond[r["condition"]].append(r)

    print("Eligible 4-6 uniform-digit counts by condition:", {k: len(v) for k, v in by_cond.items()})
    quotas = {"1)Day Light": 12, "2)Night": 12, "3)Tilted": 10, "4)Blurred": 6}
    selected = []
    for cond, q in quotas.items():
        pool = by_cond[cond]
        step = max(1, len(pool) / q)
        chosen = [pool[min(len(pool) - 1, int(i * step))] for i in range(min(q, len(pool)))]
        selected.extend(chosen)

    print("Selected for independent blind transcription:", len(selected))
    # Render zoomed rectified crops WITHOUT any model predictions for human/agent visual transcription
    for page, start in enumerate(range(0, len(selected), 20), 1):
        batch = selected[start : start + 20]
        tiles = []
        for r in batch:
            im = cv.imread(str(ROOT / r["file"]))
            crop = warp_quad(im, r["quad"], pad_x=0.10, pad_y=0.16)
            vis = cv.resize(crop, (360, 100), interpolation=cv.INTER_CUBIC)
            vis = cv.copyMakeBorder(vis, 26, 4, 4, 4, cv.BORDER_CONSTANT, value=(25, 25, 25))
            cv.putText(
                vis,
                f"#{r['id']} [{r['condition'][:5]}] ang={r['angle_deg']}d coco={r['coco_digits']}",
                (8, 18),
                cv.FONT_HERSHEY_SIMPLEX,
                0.44,
                (255, 255, 255),
                1,
                cv.LINE_AA,
            )
            tiles.append(vis)
        while len(tiles) % 2 != 0:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[i : i + 2]) for i in range(0, len(tiles), 2)])
        out_p = OUT / f"mendeley_transcribe_p{page}.png"
        cv.imwrite(str(out_p), grid)
        print("Wrote", out_p)

    (OUT / "mendeley_selected_ids.json").write_text(
        json.dumps([r["id"] for r in selected], indent=2), "utf8"
    )


if __name__ == "__main__":
    build_catalog()

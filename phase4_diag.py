"""Phase 4 Step 1: Freeze baseline metadata, inventory local datasets, and diagnose residual misreads."""

import csv
import hashlib
import json
from pathlib import Path
import cv2 as cv
import numpy as np

from compare_anshin import clips, sources
from line_reader import MODEL, SECOND, decide, predict, views
from phase1 import frame_at
from phase2 import crop_line

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out/phase4"

VIDEO_META = {
    "coin": dict(
        device="dmm_battery_meter",
        source="https://github.com/prenone/MultimeterReader",
        license="unverified_local_only",
        notes="Same meter model as rgb.mp4",
    ),
    "rgb": dict(
        device="dmm_battery_meter",
        source="https://github.com/prenone/MultimeterReader",
        license="unverified_local_only",
        notes="Same meter model as coin.mp4",
    ),
    "test": dict(
        device="usb_dual_led",
        source="https://github.com/suyashkumar/seven-segment-ocr",
        license="unverified_local_only",
        notes="Dual-row red V / blue A display",
    ),
    "cool": dict(
        device="cooled_lcd_meter",
        source="https://raw.githubusercontent.com/2leander2/seven-segment-ocr/HEAD/videos/sample_cooled.mov",
        license="unverified_local_only",
        notes="Seven-segment LCD",
    ),
    "dmm": dict(
        device="arthur_dmm",
        source="https://raw.githubusercontent.com/arthurCormack/multimeter-ocr/HEAD/IMG_3052.mov",
        license="unverified_local_only",
        notes="Handheld multimeter",
    ),
    "rec": dict(
        device="streamer_dmm_rot90",
        source="https://raw.githubusercontent.com/streamer-AP/Multimeter_ocr/HEAD/data/input/record_A.avi",
        license="unverified_local_only",
        notes="Recorded rotated 90 deg CW; needs CCW 90 rotation",
    ),
    "sample": dict(
        device="triple_bench_meters",
        source="https://raw.githubusercontent.com/2leander2/seven-segment-ocr/HEAD/videos/sample1.mov",
        license="unverified_local_only",
        notes="Three displays in one video (sampleL/M/R); camera moves after frame 628",
    ),
    "temp": dict(
        device="tablet_non_7seg",
        source="https://raw.githubusercontent.com/belcaik/ocr_temp_extractor/HEAD/input.mp4",
        license="unverified_local_only",
        notes="Non-seven-segment tablet display; out-of-domain negative",
    ),
    "volt": dict(
        device="bench_voltmeter",
        source="https://raw.githubusercontent.com/2leander2/seven-segment-ocr/HEAD/videos/sample_voltmeter.mov",
        license="unverified_local_only",
        notes="Bench LED/VFD voltmeter; accepted is filtered subset of volt",
    ),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def video_info(path: Path) -> dict:
    cap = cv.VideoCapture(str(path))
    try:
        return dict(
            path=str(path.relative_to(ROOT)).replace("\\", "/"),
            bytes=path.stat().st_size,
            sha256=sha256(path),
            frames=int(cap.get(cv.CAP_PROP_FRAME_COUNT)),
            fps=round(float(cap.get(cv.CAP_PROP_FPS)), 4),
            width=int(cap.get(cv.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv.CAP_PROP_FRAME_HEIGHT)),
        )
    finally:
        cap.release()


def build_inventory():
    OUT.mkdir(parents=True, exist_ok=True)
    models = {}
    for key, path in [
        ("gen1_onnx", MODEL),
        ("gen2_onnx", SECOND),
        ("gen2_pt", ROOT / "out/gen2/padded.pt"),
    ]:
        models[key] = dict(
            path=str(path.relative_to(ROOT)).replace("\\", "/"),
            bytes=path.stat().st_size,
            sha256=sha256(path),
        )

    videos = {}
    for name, (path, boxes) in clips.items():
        info = video_info(ROOT / path)
        info.update(VIDEO_META.get(name, {}))
        info["channels"] = sorted(boxes.keys())
        videos[name] = info

    rows = []
    seen = set()
    for group, clip, frame, unit, ref, _ in sources():
        vid = "sample" if clip.startswith("sample") else clip
        ch = clip + unit if clip == "test" else clip
        key = (group, vid, ch, frame)
        if key in seen:
            continue
        seen.add(key)
        readability = "illegible" if ref == "?" else "readable"
        rows.append(
            dict(
                group=group,
                video=vid,
                device=VIDEO_META.get(vid, {}).get("device", vid),
                channel=ch,
                frame=frame,
                reference=ref,
                readability=readability,
                has_sign=int(ref.startswith("-")),
                has_dot=int("." in ref),
                leading_zero=int(ref.lstrip("-").startswith("0") and not ref.lstrip("-").startswith("0.")),
                video_sha256=videos[vid]["sha256"],
                license=VIDEO_META.get(vid, {}).get("license", "unknown"),
                independent_unseen=0,
            )
        )

    with (OUT / "local_manifest.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    baseline = dict(
        models=models,
        videos=videos,
        local_manifest_counts={
            g: sum(r["group"] == g for r in rows)
            for g in ("original", "blind", "accepted", "tablet")
        },
        unseen_real_gap=(
            "All 9 local videos (samples/ + out/blind/) were inspected during phases 0-3 "
            "and cannot claim independent unseen-device generalization."
        ),
    )
    (OUT / "baseline.json").write_text(json.dumps(baseline, indent=2), "utf8")
    return baseline


def diagnose_video_frame(clip: str, unit: str, center_frame: int, radius: int = 4):
    vid = "sample" if clip.startswith("sample") else clip
    path = ROOT / clips[vid][0]
    cap = cv.VideoCapture(str(path))
    crops = []
    frames_idx = list(range(max(0, center_frame - radius), center_frame + radius + 1))
    try:
        for f in frames_idx:
            crops.append(crop_line(frame_at(cap, f), clip, unit))
    finally:
        cap.release()

    grays = [cv.cvtColor(c, cv.COLOR_BGR2GRAY).astype(np.float32) for c in crops]
    records = []
    tiles = []
    for i, (f, crop, gray) in enumerate(zip(frames_idx, crops, grays)):
        preds = predict(crop, second=True)
        safe, reason, score = decide(preds)
        diff_prev = float(np.mean(np.abs(gray - grays[i - 1]))) if i > 0 else -1.0
        diff_next = (
            float(np.mean(np.abs(gray - grays[i + 1]))) if i + 1 < len(grays) else -1.0
        )
        max_prev = float(np.percentile(np.abs(gray - grays[i - 1]), 98)) if i > 0 else -1.0
        max_next = (
            float(np.percentile(np.abs(gray - grays[i + 1]), 98))
            if i + 1 < len(grays)
            else -1.0
        )
        rec = dict(
            frame=f,
            preds=[[t, round(s, 4)] for t, s in preds],
            safe=safe,
            reason=reason,
            score=round(score, 4),
            diff_prev_mean=round(diff_prev, 2),
            diff_next_mean=round(diff_next, 2),
            diff_prev_p98=round(max_prev, 2),
            diff_next_p98=round(max_next, 2),
        )
        records.append(rec)

        vis = cv.resize(crop, (320, 80), interpolation=cv.INTER_CUBIC)
        border = (0, 0, 255) if f == center_frame else (60, 60, 60)
        vis = cv.copyMakeBorder(vis, 42, 4, 4, 4, cv.BORDER_CONSTANT, value=border)
        cv.rectangle(vis, (4, 4), (323, 40), (20, 20, 20), -1)
        head = f"f={f}{'*' if f==center_frame else ''} raw={preds[0][0]} safe={safe or '-'}({reason}) {score:.3f}"
        sub = f"v1={preds[1][0]} v2={preds[2][0]} | dP={diff_prev:.1f}/{max_prev:.0f} dN={diff_next:.1f}/{max_next:.0f}"
        cv.putText(vis, head, (8, 18), cv.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv.LINE_AA)
        cv.putText(vis, sub, (8, 35), cv.FONT_HERSHEY_SIMPLEX, 0.38, (180, 230, 255), 1, cv.LINE_AA)
        tiles.append(vis)

    grid = np.vstack([np.hstack(tiles[k : k + 3]) for k in range(0, len(tiles), 3)])
    out_img = OUT / f"diag_{clip}_{center_frame}.png"
    cv.imwrite(str(out_img), grid)
    return dict(clip=clip, unit=unit, center_frame=center_frame, image=str(out_img), frames=records)


def diagnose_scale(idx: int = 392):
    with np.load(ROOT / "out/gen2/scale.npz") as d:
        crop = d["images"][idx]
        ref = str(d["labels"][idx])
        seed = int(d["seeds"][idx])
        coords = d["coords"][idx].tolist()

    preds = predict(crop, second=True)
    safe, reason, score = decide(preds)
    view_imgs = list(views(crop, second=True))

    # Locate original 3D full frame by seed
    full_im = None
    meta_row = None
    for line in (ROOT / "data/studio3/labels.jsonl").read_text("utf8").splitlines():
        row = json.loads(line)
        if row.get("seed") == seed:
            meta_row = row
            full_im = cv.imread(str(ROOT / "data/studio3" / row["file"]))
            break

    panels = []
    if full_im is not None:
        vis_full = full_im.copy()
        for ch in meta_row["chars"]:
            pts = np.asarray(ch["quad"], np.int32)
            cv.polylines(vis_full, [pts], True, (0, 255, 0), 1)
        if meta_row["dot"] is not None:
            cv.circle(vis_full, (round(meta_row["dot"][0]), round(meta_row["dot"][1])), 3, (0, 140, 255), -1)
        panels.append(cv.resize(vis_full, (480, 288)))

    crop_bgr = cv.cvtColor(crop, cv.COLOR_GRAY2BGR)
    crop_big = cv.resize(crop_bgr, (480, 120), interpolation=cv.INTER_NEAREST)
    for x, color in zip(coords, [(0, 140, 255), (0, 255, 80)]):
        if x >= 0:
            cv.line(crop_big, (round(x * 480), 0), (round(x * 480), 119), color, 1)
    header = np.full((46, 480, 3), 24, np.uint8)
    cv.putText(
        header,
        f"scale[{idx}] seed={seed} ref={ref} raw={preds[0][0]} safe={safe}({reason}) {score:.4f}",
        (8, 18),
        cv.FONT_HERSHEY_SIMPLEX,
        0.42,
        (255, 255, 255),
        1,
        cv.LINE_AA,
    )
    cv.putText(
        header,
        f"views={[(t, round(s, 3)) for t, s in preds]} dot_x={coords[0]:.3f} sign_x={coords[1]:.3f}",
        (8, 38),
        cv.FONT_HERSHEY_SIMPLEX,
        0.38,
        (180, 230, 255),
        1,
        cv.LINE_AA,
    )
    panels.extend([header, crop_big])

    for k, v in enumerate(view_imgs):
        norm = np.clip((v - v.min()) / max(v.max() - v.min(), 1e-5) * 255, 0, 255).astype(np.uint8)
        vb = cv.resize(cv.cvtColor(norm, cv.COLOR_GRAY2BGR), (480, 100), interpolation=cv.INTER_NEAREST)
        cv.putText(vb, f"view {k}: {preds[k][0]} ({preds[k][1]:.4f})", (8, 18), cv.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1, cv.LINE_AA)
        panels.append(vb)

    canvas = np.vstack(panels)
    out_img = OUT / f"diag_scale_{idx}.png"
    cv.imwrite(str(out_img), canvas)
    return dict(
        index=idx,
        seed=seed,
        reference=ref,
        coords=[round(c, 4) for c in coords],
        preds=[[t, round(s, 4)] for t, s in preds],
        safe=safe,
        reason=reason,
        score=round(score, 4),
        image=str(out_img),
    )


if __name__ == "__main__":
    baseline = build_inventory()
    diag = dict(
        rgb_3884=diagnose_video_frame("rgb", "V", 3884, radius=4),
        sampleR_145=diagnose_video_frame("sampleR", "", 145, radius=4),
        scale_392=diagnose_scale(392),
    )
    (OUT / "diag_misreads.json").write_text(json.dumps(diag, indent=2), "utf8")
    print("Manifest counts:", baseline["local_manifest_counts"])
    for key in ("rgb_3884", "sampleR_145"):
        print(f"=== {key} ===")
        for r in diag[key]["frames"]:
            mark = "*" if r["frame"] == diag[key]["center_frame"] else " "
            print(
                f"{mark} f={r['frame']} raw={r['preds'][0][0]:<7} safe={r['safe']:<7}({r['reason']:<9}) "
                f"s={r['score']:.3f} dP={r['diff_prev_mean']:>4.1f}/{r['diff_prev_p98']:>4.0f} "
                f"dN={r['diff_next_mean']:>4.1f}/{r['diff_next_p98']:>4.0f}"
            )
    print("=== scale_392 ===")
    print(json.dumps(diag["scale_392"], indent=2))

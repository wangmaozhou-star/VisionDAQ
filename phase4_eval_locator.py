"""Phase 4 strict zero-leakage evaluator for auto-locator + frozen gen2 reader.

Never imports phase2.MARGINS or uses reference readings to select boxes.
Evaluates:
  1) Independent unseen real meters: Mendeley CC0 (168 localization, 38 exact transcribed recognition)
  2) Held-out 3D scale (500 full frames from data/studio3)
  3) Local development videos (original, blind, accepted, tablet)
"""

import csv
import json
import time
from collections import defaultdict
from pathlib import Path
import cv2 as cv
import numpy as np

from compare_anshin import clips, sources
from line_reader import decide, predict
from locator import LOCATOR_ONNX, locate_lines, quad_iou, warp_line_quad
from phase1 import frame_at
from train_locator import studio3_line_quad

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out/phase4"
STUDIO = ROOT / "data/studio3"


def ratio_str(num, den):
    return f"{num}/{den} ({100.0 * num / den:.1f}%)" if den > 0 else "N/A"


def fmt_stats(rows, key):
    total = len(rows)
    ok = wrong = rej = dot = sign = loc_ok = 0
    for r in rows:
        loc_ok += int(r.get("loc_ok", 0))
        t, v = r["reference"], r[key]
        if v == t:
            ok += 1
        elif not v:
            rej += 1
        else:
            wrong += 1
            dot += (t.replace(".", "") == v.replace(".", "")) or (("." in t) != ("." in v))
            sign += t.startswith("-") != v.startswith("-")
    emitted = ok + wrong
    return dict(
        total=total,
        loc_ok=loc_ok,
        match=ok,
        wrong=wrong,
        reject=rej,
        emitted=emitted,
        dot=dot,
        sign=sign,
        loc_rate=round(loc_ok / total, 4) if total else None,
        match_rate=round(ok / total, 4) if total else None,
        misread_rate=round(wrong / emitted, 4) if emitted else None,
        reject_rate=round(rej / total, 4) if total else None,
    )


def eval_mendeley():
    catalog = json.loads((OUT / "mendeley_catalog.json").read_text("utf8"))
    manifest = {
        r["id"]: r
        for r in csv.DictReader((OUT / "mendeley_unseen_manifest.csv").open(encoding="utf8"))
    }
    loc_by_cond = defaultdict(list)
    rec_rows = []
    lat_loc = []
    lat_e2e = []
    vis_tiles = []

    for rec in catalog:
        im = cv.imread(str(ROOT / rec["file"]))
        gt_q = np.asarray(rec["quad"], np.float32)

        t0 = time.perf_counter()
        dets = locate_lines(im, score_thresh=0.30)
        t_loc = (time.perf_counter() - t0) * 1000.0
        lat_loc.append(t_loc)

        # Match best detection by polygon IoU against COCO GT quad
        best_det = None
        best_iou = 0.0
        for d in dets:
            v = quad_iou(d["quad"], gt_q)
            if v > best_iou:
                best_iou = v
                best_det = d
        # Also allow center-inside-GT fallback check for diagnostic reporting
        ok_loc = int(best_iou >= 0.45)
        loc_by_cond["ALL_168"].append((ok_loc, best_iou, len(dets)))
        loc_by_cond[rec["condition"]].append((ok_loc, best_iou, len(dets)))

        # End-to-end recognition on the 38 independently transcribed unseen meters
        mrow = manifest.get(rec["id"])
        if mrow and int(mrow["coco_box_ok"]) == 1:
            t1 = time.perf_counter()
            if best_det is not None and best_iou >= 0.30:
                crop = warp_line_quad(im, best_det["quad"], pad_x=0.04, pad_y=0.01)
                if crop is not None:
                    preds = predict(crop, second=True)
                    raw = preds[0][0]
                    safe, reason, score = decide(preds)
                else:
                    raw, safe, reason, score = "", "", "no_crop", 0.0
            else:
                raw, safe, reason, score = "", "", "no_det", 0.0
            t_e2e = t_loc + (time.perf_counter() - t1) * 1000.0
            lat_e2e.append(t_e2e)
            rec_rows.append(
                dict(
                    id=rec["id"],
                    condition=rec["condition"],
                    reference=mrow["reference"],
                    loc_ok=ok_loc,
                    best_iou=round(best_iou, 3),
                    n_dets=len(dets),
                    auto_raw=raw,
                    auto_safe=safe,
                    auto_reason=reason,
                    auto_score=round(score, 4),
                )
            )
            if len(vis_tiles) < 16:
                vis = im.copy()
                cv.polylines(vis, [np.rint(gt_q).astype(np.int32)], True, (255, 180, 0), max(2, vis.shape[1] // 300))
                for d in dets:
                    pts = np.rint(np.asarray(d["quad"])).astype(np.int32)
                    cv.polylines(vis, [pts], True, (0, 255, 0), max(2, vis.shape[1] // 250))
                    cv.circle(vis, tuple(pts[0]), max(4, vis.shape[1] // 180), (0, 0, 255), -1)
                vis = cv.resize(vis, (360, 220))
                cv.rectangle(vis, (0, 0), (360, 28), (15, 15, 15), -1)
                cv.putText(
                    vis,
                    f"#{rec['id']} IoU={best_iou:.2f} ref={mrow['reference']} -> {safe or reason}",
                    (6, 19),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (120, 255, 120) if safe == mrow["reference"] else (120, 210, 255),
                    1,
                    cv.LINE_AA,
                )
                vis_tiles.append(vis)

    if vis_tiles:
        while len(vis_tiles) % 4 != 0:
            vis_tiles.append(np.zeros_like(vis_tiles[0]))
        grid = np.vstack([np.hstack(vis_tiles[i : i + 4]) for i in range(0, len(vis_tiles), 4)])
        cv.imwrite(str(OUT / "locator_eval_mendeley.png"), grid)

    loc_summary = {}
    for g, vals in loc_by_cond.items():
        n = len(vals)
        hit = sum(v[0] for v in vals)
        loc_summary[g] = dict(
            total=n,
            loc_ok=hit,
            loc_rate=round(hit / n, 4),
            mean_iou=round(float(np.mean([v[1] for v in vals])), 4),
        )

    rec_summary = {"ALL_38": fmt_stats(rec_rows, "auto_safe"), "ALL_38_raw": fmt_stats(rec_rows, "auto_raw")}
    for cond in sorted({r["condition"] for r in rec_rows}):
        sub = [r for r in rec_rows if r["condition"] == cond]
        rec_summary[cond] = fmt_stats(sub, "auto_safe")

    with (OUT / "mendeley_auto_results.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rec_rows[0].keys()))
        w.writeheader()
        w.writerows(rec_rows)

    return dict(
        localization_168=loc_summary,
        recognition_38=rec_summary,
        cpu_loc_ms=dict(median=round(float(np.median(lat_loc)), 2), p95=round(float(np.percentile(lat_loc, 95)), 2)),
        cpu_e2e_ms=dict(median=round(float(np.median(lat_e2e)), 2), p95=round(float(np.percentile(lat_e2e, 95)), 2)),
    )


def eval_scale():
    rows_3d = [
        json.loads(line)
        for line in (STUDIO / "labels.jsonl").read_text("utf8").splitlines()
    ]
    scale_rows = [
        r for r in rows_3d if r.get("status") == "synthetic" and r["settings"]["device"] == "scale"
    ]
    results = []
    lat_e2e = []
    for idx, r in enumerate(scale_rows):
        im = cv.imread(str(STUDIO / r["file"]))
        gt_q = studio3_line_quad(r)
        t0 = time.perf_counter()
        dets = locate_lines(im, score_thresh=0.30)
        best_det, best_iou = None, 0.0
        for d in dets:
            v = quad_iou(d["quad"], gt_q)
            if v > best_iou:
                best_iou, best_det = v, d
        if best_det is not None and best_iou >= 0.30:
            crop = warp_line_quad(im, best_det["quad"], pad_x=0.04, pad_y=0.01)
            if crop is not None:
                preds = predict(crop, second=True)
                raw = preds[0][0]
                safe, reason, score = decide(preds)
            else:
                raw, safe, reason, score = "", "", "no_crop", 0.0
        else:
            raw, safe, reason, score = "", "", "no_det", 0.0
        lat_e2e.append((time.perf_counter() - t0) * 1000.0)
        results.append(
            dict(
                index=idx,
                seed=r["seed"],
                reference=r["target"],
                loc_ok=int(best_iou >= 0.45),
                best_iou=round(best_iou, 3),
                auto_raw=raw,
                auto_safe=safe,
                auto_reason=reason,
                auto_score=round(score, 4),
            )
        )
        if r["seed"] == 711964:
            # Diagnostic check for scale 392 (-.1775)
            vis = im.copy()
            if best_det is not None:
                cv.polylines(vis, [np.rint(np.asarray(best_det["quad"])).astype(np.int32)], True, (0, 255, 0), 2)
                crop_s = warp_line_quad(im, best_det["quad"], pad_x=0.04, pad_y=0.01)
                if crop_s is not None:
                    crop_s = cv.resize(crop_s, (360, 90))
                    vis = np.vstack([vis, crop_s])
            cv.putText(vis, f"scale392 IoU={best_iou:.2f} raw={raw} safe={safe}({reason})", (6, 18), cv.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            cv.imwrite(str(OUT / "locator_eval_scale392.png"), vis)

    with (OUT / "scale_auto_results.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)

    return dict(
        raw=fmt_stats(results, "auto_raw"),
        safe=fmt_stats(results, "auto_safe"),
        mean_iou=round(float(np.mean([r["best_iou"] for r in results])), 4),
        cpu_e2e_ms=dict(median=round(float(np.median(lat_e2e)), 2), p95=round(float(np.percentile(lat_e2e, 95)), 2)),
    )


def eval_local_videos():
    """Evaluate full-frame auto-locator on all local dev videos without touching phase2.MARGINS."""
    # Group labeled frames by video so each frame is decoded once
    by_video = defaultdict(list)
    for group, clip, frame, unit, ref, _ in sources():
        if ref == "?":
            continue
        vid = "sample" if clip.startswith("sample") else clip
        by_video[vid].append((group, clip, frame, unit, ref))

    rows_out = []
    lat_e2e = []
    vis_tiles = []

    for vid, (path, coarse_boxes) in clips.items():
        entries = by_video.get(vid, [])
        if not entries:
            continue
        cap = cv.VideoCapture(str(ROOT / path))
        frame_cache = {}
        try:
            unique_frames = sorted({e[2] for e in entries})
            for f in unique_frames:
                im = frame_at(cap, f)
                t0 = time.perf_counter()
                dets = locate_lines(im, score_thresh=0.30)
                t_loc = (time.perf_counter() - t0) * 1000.0
                frame_cache[f] = (im, dets, t_loc)
        finally:
            cap.release()

        # Render one representative overlay per video (first labeled frame)
        f0 = unique_frames[0]
        im0, dets0, _ = frame_cache[f0]
        vis = im0.copy()
        for j, d in enumerate(dets0):
            pts = np.rint(np.asarray(d["quad"])).astype(np.int32)
            cv.polylines(vis, [pts], True, (0, 255, 0), max(2, vis.shape[1] // 260))
            cv.circle(vis, tuple(pts[0]), max(4, vis.shape[1] // 180), (0, 0, 255), -1)
            cv.putText(
                vis,
                f"{j}:{d['score']:.2f}",
                tuple(pts[0]),
                cv.FONT_HERSHEY_SIMPLEX,
                max(0.45, vis.shape[1] / 1200),
                (0, 255, 255),
                max(1, vis.shape[1] // 400),
            )
        vis = cv.resize(vis, (360, 220))
        cv.rectangle(vis, (0, 0), (360, 26), (15, 15, 15), -1)
        cv.putText(vis, f"{vid} f={f0} dets={len(dets0)}", (6, 18), cv.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv.LINE_AA)
        vis_tiles.append(vis)

        for group, clip, frame, unit, ref in entries:
            im, dets, t_loc = frame_cache[frame]
            H, W = im.shape[:2]
            chosen = None
            # Pure geometric + self-format channel assignment (no MARGINS, no reference values!)
            valid_dets = []
            for d in dets:
                c_chk = warp_line_quad(im, d["quad"], pad_x=0.04, pad_y=0.01)
                if c_chk is None:
                    continue
                p_chk = predict(c_chk, second=True)
                _, r_chk, _ = decide(p_chk)
                # Keep candidates whose raw decode isn't obvious non-digit junk
                if r_chk != "format" or d["score"] >= 0.70:
                    valid_dets.append((d, r_chk == "ok"))
            cand_dets = [d for d, _ in valid_dets] if valid_dets else []

            if vid == "test":
                # Dual stacked rows: top = V, bottom = A (sorted top-to-bottom)
                ok_dets = [d for d, is_ok in valid_dets if is_ok]
                pool = ok_dets if len(ok_dets) >= 2 else cand_dets
                if len(pool) >= 2:
                    by_y = sorted(pool, key=lambda d: float(np.mean([p[1] for p in d["quad"]])))
                    chosen = by_y[0] if unit == "V" else by_y[1]
                elif len(pool) == 1:
                    cy = float(np.mean([p[1] for p in pool[0]["quad"]]))
                    if (unit == "V" and cy < H * 0.45) or (unit == "A" and cy >= H * 0.35):
                        chosen = pool[0]
            elif vid == "sample":
                band = {"sampleL": (0, W / 3), "sampleM": (W / 3, 2 * W / 3), "sampleR": (2 * W / 3, W + 1)}[clip]
                cands = [
                    d for d in dets if band[0] <= float(np.mean([p[0] for p in d["quad"]])) < band[1]
                ]
                if cands:
                    chosen = max(cands, key=lambda d: d["score"])
            else:
                # Single-meter clip: prefer valid-format detection, else highest locator score
                pool = cand_dets if cand_dets else dets
                if pool:
                    chosen = max(pool, key=lambda d: d["score"])

            t1 = time.perf_counter()
            if chosen is not None:
                crop = warp_line_quad(im, chosen["quad"], pad_x=0.04, pad_y=0.01)
                if crop is not None:
                    preds = predict(crop, second=True)
                    raw = preds[0][0]
                    safe, reason, score = decide(preds)
                else:
                    raw, safe, reason, score = "", "", "no_crop", 0.0
            else:
                raw, safe, reason, score = "", "", "no_det", 0.0
            t_e2e = t_loc + (time.perf_counter() - t1) * 1000.0
            lat_e2e.append(t_e2e)
            rows_out.append(
                dict(
                    group=group,
                    video=vid,
                    channel=clip + unit if clip == "test" else clip,
                    frame=frame,
                    reference=ref,
                    loc_ok=int(chosen is not None),
                    n_dets=len(dets),
                    angle_deg=chosen["angle_deg"] if chosen else "",
                    auto_raw=raw,
                    auto_safe=safe,
                    auto_reason=reason,
                    auto_score=round(score, 4),
                )
            )

    while len(vis_tiles) % 3 != 0:
        vis_tiles.append(np.zeros_like(vis_tiles[0]))
    grid = np.vstack([np.hstack(vis_tiles[i : i + 3]) for i in range(0, len(vis_tiles), 3)])
    cv.imwrite(str(OUT / "locator_eval_local.png"), grid)

    with (OUT / "local_auto_results.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)

    summary = {}
    for g in ("original", "blind", "accepted", "tablet"):
        sub = [r for r in rows_out if r["group"] == g]
        summary[g] = dict(raw=fmt_stats(sub, "auto_raw"), safe=fmt_stats(sub, "auto_safe"))
    for ch in sorted({r["channel"] for r in rows_out}):
        sub = [r for r in rows_out if r["channel"] == ch and r["group"] != "accepted"]
        if sub:
            summary["ch/" + ch] = dict(raw=fmt_stats(sub, "auto_raw"), safe=fmt_stats(sub, "auto_safe"))
    summary["cpu_e2e_ms"] = dict(
        median=round(float(np.median(lat_e2e)), 2),
        p95=round(float(np.percentile(lat_e2e, 95)), 2),
    )
    return summary


if __name__ == "__main__":
    assert LOCATOR_ONNX.exists(), f"Missing {LOCATOR_ONNX}"
    report = dict(
        mendeley=eval_mendeley(),
        scale=eval_scale(),
        local=eval_local_videos(),
    )
    (OUT / "locator_eval_summary.json").write_text(json.dumps(report, indent=2), "utf8")

    print("=== MENDELEY UNSEEN (168 LOC / 38 EXACT) ===")
    for k, v in report["mendeley"]["localization_168"].items():
        print(f"  LOC {k:<14}: {v['loc_ok']}/{v['total']} ({100*v['loc_rate']:.1f}%) meanIoU={v['mean_iou']:.3f}")
    for k, v in report["mendeley"]["recognition_38"].items():
        print(f"  REC {k:<14}: match={v['match']}/{v['total']} wrong={v['wrong']} rej={v['reject']} dot={v['dot']}")
    print("  CPU ms:", report["mendeley"]["cpu_loc_ms"], "e2e:", report["mendeley"]["cpu_e2e_ms"])

    print("\n=== 3D SCALE (500) ===")
    s = report["scale"]
    print(f"  LOC: {s['safe']['loc_ok']}/500 meanIoU={s['mean_iou']:.3f} | raw={s['raw']['match']}/500 | safe={s['safe']['match']}/{s['safe']['wrong']}/{s['safe']['reject']} | ms={s['cpu_e2e_ms']}")

    print("\n=== LOCAL DEV VIDEOS (ZERO MARGINS) ===")
    for k, v in report["local"].items():
        if k == "cpu_e2e_ms":
            print("  CPU e2e ms:", v)
            continue
        r, sf = v["raw"], v["safe"]
        print(f"  {k:<14} N={sf['total']:>3} | loc={sf['loc_ok']:>3}/{sf['total']:<3} | raw={r['match']:>3}/{r['total']:<3} | safe={sf['match']:>3} / {sf['wrong']} / {sf['reject']:<3} (dot={sf['dot']} sign={sf['sign']})")

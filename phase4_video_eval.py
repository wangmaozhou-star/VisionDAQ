"""Phase 4 Step 4: Video tracking, loss re-detection, and temporal reliability evaluation."""

import csv
import json
import time
from collections import defaultdict
from pathlib import Path
import cv2 as cv
import numpy as np

from compare_anshin import clips, sources
from line_reader import decide, predict
from locator import locate_lines, warp_line_quad
from phase1 import frame_at
from tracker import QuadLineReader, _roi_norm_gray, apply_temporal_policy, transition_score

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out/phase4"


def crop_manual_frame(frame, clip, unit, margins):
    name = "sample" if clip.startswith("sample") else clip
    x, y, r, b = clips[name][1][clip]
    l, t, right, bottom = margins[clip + unit if clip == "test" else clip]
    if clip == "rec":
        return cv.rotate(
            frame[y - l : b + right, x - bottom : r + t], cv.ROTATE_90_COUNTERCLOCKWISE
        )
    return frame[y - t : b + bottom, x - l : r + right]


def load_phase2_margins():
    # Read MARGINS dict from phase2.py without importing torch
    import ast

    tree = ast.parse((ROOT / "phase2.py").read_text("utf8"))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "MARGINS":
                    return ast.literal_eval(node.value)
    raise RuntimeError("MARGINS not found")


def eval_temporal_on_labeled():
    """Compare none / confirm_next / confirm_both / transient_gate on all labeled real frames."""
    margins = load_phase2_margins()
    by_video = defaultdict(list)
    for group, clip, frame, unit, ref, _ in sources():
        if ref == "?":
            continue
        vid = "sample" if clip.startswith("sample") else clip
        by_video[vid].append((group, clip, frame, unit, ref))

    # Extract (prev, curr, next) crops for both manual box and auto-located quad
    manual_triplets = []
    auto_triplets = []

    for vid, (path, _) in clips.items():
        entries = by_video.get(vid, [])
        if not entries:
            continue
        cap = cv.VideoCapture(str(ROOT / path))
        n_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))
        try:
            # Cache frames needed (f-1, f, f+1)
            needed = set()
            for _, _, f, _, _ in entries:
                for df in (-1, 0, 1):
                    if 0 <= f + df < n_frames:
                        needed.add(f + df)
            frames = {f: frame_at(cap, f) for f in sorted(needed)}
        finally:
            cap.release()

        # Run locator once on each labeled frame (zero MARGINS!)
        loc_cache = {}
        for _, _, f, _, _ in entries:
            if f not in loc_cache:
                loc_cache[f] = locate_lines(frames[f], score_thresh=0.30)

        for group, clip, f, unit, ref in entries:
            ch = clip + unit if clip == "test" else clip
            H, W = frames[f].shape[:2]

            # 1) Manual-box triplet
            m_recs = []
            for df in (-1, 0, 1):
                if f + df not in frames:
                    m_recs.append(dict(value="", status="eof", score=0.0, patch=None))
                else:
                    crop = crop_manual_frame(frames[f + df], clip, unit, margins)
                    val, st, sc = decide(predict(crop, second=True))
                    m_recs.append(dict(value=val, status=st, score=sc, patch=_roi_norm_gray(crop)))
            ts_m = transition_score(m_recs[0]["patch"], m_recs[1]["patch"], m_recs[2]["patch"])
            manual_triplets.append(
                dict(group=group, video=vid, channel=ch, frame=f, reference=ref, recs=m_recs, ts=ts_m)
            )

            # 2) Auto-located quad triplet (apply the quad located at frame f to f-1, f, f+1)
            dets = loc_cache[f]
            valid_dets = []
            for d in dets:
                c_chk = warp_line_quad(frames[f], d["quad"], pad_x=0.04, pad_y=0.01)
                if c_chk is None:
                    continue
                _, r_chk, _ = decide(predict(c_chk, second=True))
                if r_chk != "format" or d["score"] >= 0.70:
                    valid_dets.append((d, r_chk == "ok"))
            cand_dets = [d for d, _ in valid_dets] if valid_dets else []

            chosen = None
            if vid == "test":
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
                cands = [d for d in dets if band[0] <= float(np.mean([p[0] for p in d["quad"]])) < band[1]]
                if cands:
                    chosen = max(cands, key=lambda d: d["score"])
            else:
                pool = cand_dets if cand_dets else dets
                if pool:
                    chosen = max(pool, key=lambda d: d["score"])

            a_recs = []
            for df in (-1, 0, 1):
                if chosen is None or f + df not in frames:
                    a_recs.append(dict(value="", status="no_det" if chosen is None else "eof", score=0.0, patch=None))
                else:
                    crop = warp_line_quad(frames[f + df], chosen["quad"], pad_x=0.04, pad_y=0.01)
                    if crop is None:
                        a_recs.append(dict(value="", status="no_crop", score=0.0, patch=None))
                    else:
                        val, st, sc = decide(predict(crop, second=True))
                        a_recs.append(dict(value=val, status=st, score=sc, patch=_roi_norm_gray(crop)))
            ts_a = transition_score(a_recs[0]["patch"], a_recs[1]["patch"], a_recs[2]["patch"])
            auto_triplets.append(
                dict(group=group, video=vid, channel=ch, frame=f, reference=ref, recs=a_recs, ts=ts_a)
            )

    def summarize(triplets, label):
        policies = [
            ("none", "none", 0.0),
            ("confirm_next", "confirm_next", 0.0),
            ("confirm_both", "confirm_both", 0.0),
            ("tgate_0.10", "transient_gate", 0.10),
            ("tgate_0.14", "transient_gate", 0.14),
            ("tgate_0.18", "transient_gate", 0.18),
        ]
        out = {}
        print(f"\n=== Temporal Policy Comparison ({label}) ===")
        for pname, pol, tau in policies:
            out[pname] = {}
            for g in ("original", "blind", "accepted", "tablet"):
                sub = [t for t in triplets if t["group"] == g]
                ok = wrong = rej = 0
                wrongs = []
                for t in sub:
                    res = apply_temporal_policy(t["recs"], policy=pol, trans_thresh=tau)[1]
                    v = res[0]
                    if v == t["reference"]:
                        ok += 1
                    elif not v:
                        rej += 1
                    else:
                        wrong += 1
                        wrongs.append(f"{t['channel']}@{t['frame']}:{t['reference']}->{v}(ts={t['ts']:.3f})")
                out[pname][g] = dict(total=len(sub), match=ok, wrong=wrong, reject=rej, wrongs=wrongs)
            line = " | ".join(
                f"{g[:4]}={out[pname][g]['match']}/{out[pname][g]['wrong']}/{out[pname][g]['reject']}"
                for g in ("original", "blind", "accepted", "tablet")
            )
            wlist = [w for g in ("original", "blind", "accepted", "tablet") for w in out[pname][g]["wrongs"]]
            print(f"  {pname:<14}: {line}  wrongs={wlist}")
        return out

    # Print exact transition scores for the two misread frames
    for t in manual_triplets:
        if (t["channel"] == "rgb" and t["frame"] == 3884) or (t["channel"] == "sampleR" and t["frame"] == 145):
            print(
                f"  [DIAG manual] {t['channel']}@{t['frame']}: vals={[r['value'] for r in t['recs']]} ts={t['ts']:.4f}"
            )
    for t in auto_triplets:
        if (t["channel"] == "rgb" and t["frame"] == 3884) or (t["channel"] == "sampleR" and t["frame"] == 145):
            print(
                f"  [DIAG auto  ] {t['channel']}@{t['frame']}: vals={[r['value'] for r in t['recs']]} ts={t['ts']:.4f}"
            )

    return dict(
        manual=summarize(manual_triplets, "Manual Fixed Box"),
        auto=summarize(auto_triplets, "Auto Quad"),
    )


def eval_sampleL_tracking():
    """Full-video tracking test on sample.mov (1165 frames), checking sampleL after frame 628 displacement."""
    path = ROOT / clips["sample"][0]
    cap = cv.VideoCapture(str(path))
    try:
        ok, f0 = cap.read()
        assert ok
        H, W = f0.shape[:2]
        # Start from the historical frame-0 user box (manual init -> automatic tracking across displacement)
        # Also record whether auto-locator found sampleL on frame 0
        dets0 = locate_lines(f0, score_thresh=0.30)
        left_cands = [d for d in dets0 if float(np.mean([p[0] for p in d["quad"]])) < W / 3]
        auto_init_found = len(left_cands) > 0
        if auto_init_found:
            init_quad = max(left_cands, key=lambda d: d["score"])["quad"]
            init_mode = "auto_locator"
        else:
            # Fallback to frame-0 coarse manual box (simulating user drawing box on frame 0)
            margins = load_phase2_margins()
            x, y, r, b = clips["sample"][1]["sampleL"]
            l, t, right, bottom = margins["sampleL"]
            x0, y0, x1, y1 = x - l, y - t, r + right, b + bottom
            init_quad = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
            init_mode = "manual_f0_fallback"

        reader_static = QuadLineReader(dict(quad=init_quad, second=True, track=False, pad_x=0.0, pad_y=0.0), f0)
        reader_track = QuadLineReader(dict(quad=init_quad, second=True, track=True, relocate=True, pad_x=0.0, pad_y=0.0), f0)

        static_rows = []
        track_rows = []
        track_times = []
        snapshots = {}
        snap_frames = [0, 300, 628, 700, 900, 1100]

        cap.set(cv.CAP_PROP_POS_FRAMES, 0)
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            sv, ss, ssc = reader_static.read(frame)
            static_rows.append((i, sv, ss, ssc))

            t0 = time.perf_counter()
            tv, ts, tsc, tpatch = reader_track.read_with_patch(frame)
            track_times.append((time.perf_counter() - t0) * 1000.0)
            track_rows.append((i, tv, ts, tsc, tpatch))

            if i in snap_frames:
                vis = frame[:, : W // 2].copy()
                # Red = static initial quad, Green = tracked quad
                cv.polylines(vis, [np.rint(np.asarray(init_quad)).astype(np.int32)], True, (0, 0, 255), 2)
                cv.polylines(vis, [np.rint(reader_track.last_quad).astype(np.int32)], True, (0, 255, 0), 2)
                vis = cv.resize(vis, (360, 240))
                cv.rectangle(vis, (0, 0), (360, 34), (15, 15, 15), -1)
                cv.putText(
                    vis,
                    f"f={i} static={sv or ss} | track={tv or ts}",
                    (6, 22),
                    cv.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (120, 255, 120) if tv else (120, 200, 255),
                    1,
                    cv.LINE_AA,
                )
                snapshots[i] = vis
            i += 1
    finally:
        cap.release()

    if snapshots:
        tiles = [snapshots[f] for f in snap_frames if f in snapshots]
        while len(tiles) % 3 != 0:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[k : k + 3]) for k in range(0, len(tiles), 3)])
        cv.imwrite(str(OUT / "sampleL_track_compare.png"), grid)

    total = len(static_rows)
    s_all = sum(bool(r[1]) for r in static_rows)
    s_post = sum(bool(r[1]) for r in static_rows if r[0] >= 628)
    t_all = sum(bool(r[1]) for r in track_rows)
    t_post = sum(bool(r[1]) for r in track_rows if r[0] >= 628)
    recs = [dict(value=r[1], status=r[2], score=r[3], patch=r[4]) for r in track_rows]
    tg = apply_temporal_policy(recs, policy="transient_gate", trans_thresh=0.16)
    tg_all = sum(bool(r[0]) for r in tg)
    tg_post = sum(bool(r[0]) for idx, r in enumerate(tg) if idx >= 628)

    res = dict(
        init_mode=init_mode,
        auto_init_found=auto_init_found,
        total_frames=total,
        post628_frames=total - 628,
        static_ok_all=s_all,
        static_ok_post628=s_post,
        track_ok_all=t_all,
        track_ok_post628=t_post,
        track_tgate_all=tg_all,
        track_tgate_post628=tg_post,
        relocations=reader_track.tracker.relocations if reader_track.tracker else 0,
        cpu_ms_median=round(float(np.median(track_times)), 2),
        cpu_ms_p95=round(float(np.percentile(track_times, 95)), 2),
    )
    print("\n=== sampleL Full-Video Tracking (1165 frames, camera shifts after f=628) ===")
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    report = dict(
        temporal=eval_temporal_on_labeled(),
        sampleL_tracking=eval_sampleL_tracking(),
    )
    (OUT / "video_eval_summary.json").write_text(json.dumps(report, indent=2), "utf8")

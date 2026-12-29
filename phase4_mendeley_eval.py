"""Freeze independent Mendeley CC0 transcription manifest and evaluate frozen gen2 upper bound on unseen real meters."""

import csv
import json
from collections import defaultdict
from pathlib import Path
import cv2 as cv
import numpy as np

from line_reader import decide, predict
from phase4_mendeley import OUT, ROOT, warp_quad

# Independently transcribed from out/phase4/mendeley_transcribe_p1.png & p2.png BEFORE running any model.
# Format: id -> (reference_string, readability, coco_box_ok)
TRANSCRIPTIONS = {
    "1": ("03525.9", "readable", 1),
    "8": ("1179.6", "readable", 1),
    "11": ("4540.9", "readable", 1),
    "16": ("6324.8", "readable", 1),
    "19": ("1573.1", "readable", 1),
    "22": ("496.1", "readable", 1),
    "26": ("5563.4", "readable", 1),
    "30": ("3939.3", "readable", 1),
    "33": ("1927.7", "readable", 1),
    "36": ("1025.0", "readable", 1),
    "40": ("4059.9", "readable", 1),
    "43": ("1192.7", "readable", 1),
    "51": ("2050.9", "readable", 1),
    "55": ("13510.4", "readable", 1),
    "63": ("5974.3", "readable", 1),
    "66": ("1643.2", "readable", 1),
    "70": ("03556.7", "readable", 1),
    "72": ("03662.0", "readable", 1),
    "75": ("441.8", "coco_box_bad", 0),
    "79": ("03876.7", "readable", 1),
    "86": ("1922.8", "readable", 1),
    "88": ("2015.8", "readable", 1),
    "90": ("4414.7", "readable", 1),
    "92": ("3193.5", "readable", 1),
    "100": ("13510.4", "readable", 1),
    "104": ("1792.7", "readable", 1),
    "108": ("6997.8", "readable", 1),
    "117": ("442.1", "coco_box_bad", 0),
    "123": ("5901.1", "readable", 1),
    "126": ("1922.8", "readable", 1),
    "129": ("1573.1", "readable", 1),
    "133": ("684.2", "readable", 1),
    "136": ("2703.7", "readable", 1),
    "139": ("1025.0", "readable", 1),
    "150": ("5372.3", "blurred", 1),
    "153": ("804.3", "blurred", 1),
    "155": ("2519.9", "blurred", 1),
    "158": ("00254.9", "blurred", 1),
    "161": ("5209.3", "blurred", 1),
    "167": ("208.1", "blurred", 1),
}


def stats(rows, key):
    ok = wrong = rej = dot = sign = 0
    for r in rows:
        t, v = r["reference"], r[key]
        if v == t:
            ok += 1
        elif not v:
            rej += 1
        else:
            wrong += 1
            dot += (t.replace(".", "") == v.replace(".", "")) or (
                ("." in t) != ("." in v)
            )
            sign += t.startswith("-") != v.startswith("-")
    return dict(total=len(rows), match=ok, wrong=wrong, reject=rej, dot=dot, sign=sign)


def run_eval():
    catalog = {r["id"]: r for r in json.loads((OUT / "mendeley_catalog.json").read_text("utf8"))}
    manifest_rows = []
    eval_rows = []

    for img_id, (ref, readability, box_ok) in TRANSCRIPTIONS.items():
        rec = catalog[img_id]
        mrow = dict(
            id=img_id,
            file=rec["file"],
            condition=rec["condition"],
            sha256=rec["sha256"],
            reference=ref,
            readability=readability,
            coco_box_ok=box_ok,
            angle_deg=rec["angle_deg"],
            license=rec["license"],
            source=rec["source"],
        )
        manifest_rows.append(mrow)
        if not box_ok:
            continue

        im = cv.imread(str(ROOT / rec["file"]))
        # Compare AABB crop (padded like manual box) vs perspective-rectified quad crop
        x, y, r_x, b_y = rec["bbox"]
        w, h = r_x - x, b_y - y
        px, py = round(0.06 * w), round(0.10 * h)
        x0, y0 = max(0, int(x) - px), max(0, int(y) - py)
        x1, y1 = min(im.shape[1], int(r_x) + px), min(im.shape[0], int(b_y) + py)
        crop_aabb = im[y0:y1, x0:x1]
        crop_rect = warp_quad(im, rec["quad"], pad_x=0.06, pad_y=0.10)

        p_aabb = predict(crop_aabb, second=True)
        s_aabb, r_aabb, sc_aabb = decide(p_aabb)
        p_rect = predict(crop_rect, second=True)
        s_rect, r_rect, sc_rect = decide(p_rect)

        eval_rows.append(
            dict(
                **mrow,
                aabb_raw=p_aabb[0][0],
                aabb_safe=s_aabb,
                aabb_reason=r_aabb,
                aabb_score=round(sc_aabb, 4),
                rect_raw=p_rect[0][0],
                rect_safe=s_rect,
                rect_reason=r_rect,
                rect_score=round(sc_rect, 4),
            )
        )

    with (OUT / "mendeley_unseen_manifest.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        w.writeheader()
        w.writerows(manifest_rows)

    with (OUT / "mendeley_gen2_upperbound.csv").open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(eval_rows[0].keys()))
        w.writeheader()
        w.writerows(eval_rows)

    groups = defaultdict(list)
    for r in eval_rows:
        groups["ALL_38"].append(r)
        groups[r["condition"]].append(r)

    summary = {}
    for g, sub in groups.items():
        summary[g] = {
            k: stats(sub, k) for k in ("aabb_raw", "aabb_safe", "rect_raw", "rect_safe")
        }
        a_r = summary[g]["aabb_raw"]
        a_s = summary[g]["aabb_safe"]
        q_r = summary[g]["rect_raw"]
        q_s = summary[g]["rect_safe"]
        print(
            f"{g:<14} N={a_r['total']:>2} | "
            f"AABB raw={a_r['match']}/{a_r['total']} safe={a_s['match']}/{a_s['wrong']}/{a_s['reject']} | "
            f"QUAD raw={q_r['match']}/{q_r['total']} safe={q_s['match']}/{q_s['wrong']}/{q_s['reject']}"
        )

    print("\n--- QUAD safe misreads (if any) ---")
    for r in eval_rows:
        if r["rect_safe"] and r["rect_safe"] != r["reference"]:
            print(r["id"], r["condition"], "ref=", r["reference"], "pred=", r["rect_safe"], "score=", r["rect_score"])

    print("\n--- QUAD raw errors (sample) ---")
    for r in eval_rows:
        if r["rect_raw"] != r["reference"]:
            print(r["id"], r["condition"], "ref=", r["reference"], "raw=", r["rect_raw"], "safe=", r["rect_safe"] or f"REJ({r['rect_reason']})", r["rect_score"])

    (OUT / "mendeley_gen2_upperbound.json").write_text(json.dumps(summary, indent=2), "utf8")


if __name__ == "__main__":
    run_eval()

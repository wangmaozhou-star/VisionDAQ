"""Score saved automatic predictions and run the separate fixed-crop controls."""

import csv, json, hashlib
from pathlib import Path
from collections import defaultdict, Counter
import cv2 as cv
import numpy as np
from phase5_auto import OUT, CROPS, infer
from phase4_mendeley import warp_quad
from locator import quad_iou
from train_locator import studio3_line_quad

P4 = Path("out/phase4")


def read(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(p, rows):
    with (OUT / p).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load(p):
    return json.loads(p.read_text("utf8"))


def stats(rr, field):
    bad = [r for r in rr if r[field] and r[field] != r["ref"]]
    ok = sum(r[field] == r["ref"] for r in rr)

    def dot(s):
        return len(s.rsplit(".", 1)[1]) if "." in s else -1

    return [
        ok,
        len(bad),
        len(rr) - ok - len(bad),
        sum(dot(r[field]) != dot(r["ref"]) for r in bad),
        sum(r[field].startswith("-") != r["ref"].startswith("-") for r in bad),
    ]


def score():
    cv.setNumThreads(2)
    for r in read(OUT / "frozen.csv"):
        assert (
            hashlib.sha256(Path(r["Path"]).read_bytes()).hexdigest().upper()
            == r["Hash"]
        )
    pred = load(OUT / "predictions.json")
    rows = []
    loc = []
    times = defaultdict(list)

    def add(key, group, ch, i, ref, crops, gt=None):
        for g in ("2", "3"):
            result = pred[key][g]
            a = result["channels"][ch if gt is None else "still"]
            hit = a["quad"] is not None
            if gt is not None:
                hit = hit and quad_iou(a["quad"], gt) >= 0.45
            for mode, crop in list(crops.items()) + [("auto", None)]:
                r = a if mode == "auto" else infer(crop, int(g), False)
                rows.append(
                    dict(
                        group=group,
                        ch=ch,
                        id=i,
                        g=g,
                        mode=mode,
                        ref=ref,
                        loc=int(hit if mode == "auto" else True),
                        raw=r["raw"],
                        safe=r["value"],
                        status=r["status"],
                        score=r["score"],
                        gate=r.get("gate", r["value"]),
                        wide=r.get("wide", r["value"]),
                        image=r.get("image", ""),
                    )
                )

    def localization(key, group, gt):
        for g, v in pred[key].items():
            iou = max((quad_iou(q, gt) for q in v["quads"]), default=0)
            loc.append(
                dict(
                    key=key,
                    group=group,
                    g=g,
                    n=len(v["quads"]),
                    iou=iou,
                    hit=int(iou >= 0.45),
                )
            )

    manifest = {
        r["id"]: r
        for r in read(P4 / "mendeley_unseen_manifest.csv")
        if r["coco_box_ok"] == "1"
    }
    assert len(manifest) == 38
    for rec in load(P4 / "mendeley_catalog.json"):
        key = rec["file"]
        i = rec["id"]
        localization(key, rec["condition"], rec["quad"])
        if i not in manifest:
            continue
        assert (
            hashlib.sha256(Path(key).read_bytes()).hexdigest().upper()
            == manifest[i]["sha256"]
        )
        im = cv.imread(key)
        x, y, u, v = rec["bbox"]
        px, py = round(0.06 * (u - x)), round(0.10 * (v - y))
        box = im[max(0, int(y) - py) : int(v) + py, max(0, int(x) - px) : int(u) + px]
        add(
            key,
            "M",
            rec["condition"],
            i,
            manifest[i]["reference"],
            dict(AABB=box, QUAD=warp_quad(im, rec["quad"], 0.06, 0.10)),
            rec["quad"],
        )
    scale = [
        r
        for r in map(
            json.loads,
            Path("data/studio3/labels.jsonl").read_text("utf-8-sig").splitlines(),
        )
        if r["settings"]["device"] == "scale"
    ]
    with np.load("out/gen2/scale.npz") as data:
        assert len(scale) == len(data["labels"]) == 500
        for i, (row, crop, ref, seed) in enumerate(
            zip(scale, data["images"], data["labels"], data["seeds"])
        ):
            assert row["target"] == ref and row["seed"] == seed
            key = "data/studio3/" + row["file"]
            gt = studio3_line_quad(row)
            localization(key, "scale", gt)
            add(key, "scale", "scale", str(i), str(ref), dict(manual=crop), gt)
    cache = {
        (
            r["group"],
            r["clip"] + (r["unit"] if r["clip"] == "test" else ""),
            str(r["frame"]),
        ): r
        for r in load(Path("out/neural/lines.json"))
    }
    with np.load("out/neural/crops.npz") as crops:
        for r in read(P4 / "local_manifest.csv"):
            if r["reference"] == "?":
                continue
            group, ch, i = r["group"], r["channel"], r["frame"]
            m = cache[group, ch, i]
            assert m["reference"] == r["reference"]
            add(
                r["video"] + "_" + i,
                group,
                ch,
                i,
                r["reference"],
                dict(manual=crops["arr_" + str(m["index"])]),
            )
    save("details.csv", rows)
    save("localization.csv", loc)
    for key, gens in pred.items():
        group = (
            "M"
            if key.startswith("data/mendeley")
            else "scale"
            if key.startswith("data/")
            else "video"
        )
        for g, result in gens.items():
            times[group + g].append([result["loc_ms"], result["ms"]])
    latency = {
        k: np.percentile(v, [50, 95], axis=0).round(3).tolist()
        for k, v in times.items()
    }
    print(latency)
    summary = {}
    for group in ["M", "scale", "original", "blind", "accepted", "tablet"]:
        subset = [r for r in rows if r["group"] == group]
        for ch in ["ALL"] + sorted(set(r["ch"] for r in subset)):
            if ch != "ALL" and group in ("scale", "accepted", "tablet"):
                continue
            for mode in sorted(set(r["mode"] for r in subset)):
                for g in ("2", "3"):
                    rr = [
                        r
                        for r in subset
                        if r["mode"] == mode
                        and r["g"] == g
                        and (ch == "ALL" or r["ch"] == ch)
                    ]
                    k = "/".join((group, ch, mode, g))
                    summary[k] = dict(
                        n=len(rr),
                        loc=sum(r["loc"] for r in rr),
                        reasons=Counter(r["status"] for r in rr),
                        **{f: stats(rr, f) for f in ("raw", "safe", "gate", "wide")},
                    )
                    print(
                        k,
                        summary[k]["loc"],
                        summary[k]["raw"][0],
                        summary[k]["safe"],
                        summary[k]["gate"],
                        summary[k]["wide"],
                    )
    locsum = {}
    for group in ["M"] + sorted(set(r["group"] for r in loc)):
        for g in ("2", "3"):
            sub = [
                r
                for r in loc
                if r["g"] == g
                and (r["group"] == group or (group == "M" and r["group"] != "scale"))
            ]
            locsum[group + g] = [
                sum(r["hit"] for r in sub),
                len(sub),
                float(np.mean([r["iou"] for r in sub])),
            ]
    print(locsum)
    (OUT / "summary.json").write_text(
        json.dumps(
            dict(metrics=summary, latency=latency, localization=locsum), indent=2
        )
    )
    for g in ("2", "3"):
        for group in ("M", "scale", "video"):
            sub = [
                r
                for r in rows
                if r["image"]
                and r["g"] == g
                and r["safe"] != r["ref"]
                and (r["group"] if r["group"] in ("M", "scale") else "video") == group
            ]
            sub.sort(key=lambda r: (not r["safe"], r["raw"] == r["ref"]))
            tiles = []
            for r in sub[:12]:
                im = cv.resize(cv.imread(str(CROPS / r["image"])), (380, 94))
                tile = cv.copyMakeBorder(im, 46, 3, 2, 2, cv.BORDER_CONSTANT)
                for y, t in [
                    (17, f"{r['ch']} #{r['id']} GT {r['ref']}"),
                    (38, f"raw {r['raw']} safe {r['safe'] or r['status']}"),
                ]:
                    cv.putText(tile, t, (6, y), 0, 0.52, (80, 185, 255), 1, cv.LINE_AA)
                tiles.append(tile)
            if tiles:
                while len(tiles) % 3:
                    tiles.append(np.zeros_like(tiles[0]))
                cv.imwrite(
                    str(OUT / f"errors_{group}_g{g}.png"),
                    np.vstack(
                        [np.hstack(tiles[i : i + 3]) for i in range(0, len(tiles), 3)]
                    ),
                )


if __name__ == "__main__":
    score()

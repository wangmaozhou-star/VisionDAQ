"""Compare fixed reference points and an exploratory no-training fallback."""

from compare_anshin import *
import base64, re, collections


def geometry():
    g = {}
    for f, d in json.loads((auto / "inferred.json").read_text()).items():
        for q in d["channels"]:
            g[Path(f).stem, q["unit"]] = q
    for k, d in json.loads((blind / "summary.json").read_text(encoding="utf8")).items():
        if len(d["geometry"]) == 1:
            g[k, ""] = d["geometry"][0]
    return g


def fallback(d, q):
    if d["opencv"]:
        return d["opencv"]
    if not q or not q["places"]:
        return ""
    a = d["svtr"]
    if not re.fullmatch(r"\d+\.?\d*", a):
        return ""
    s = a.replace(".", "")
    if len(s) != q["digits"]:
        return ""
    n = q["places"]
    val = s[:-n] + "." + s[-n:]
    return val if a in (s, val) else ""


def metrics(rows):
    g = geometry()
    for d in rows:
        d["fallback"] = fallback(d, g.get((d["clip"], d["unit"])))
    for group in (
        "original",
        "blind",
        "accepted",
        "tablet",
        "coin",
        "rgb",
        "testV",
        "testA",
        "volt",
        "cool",
        "sampleL",
        "sampleM",
        "sampleR",
        "rec",
        "dmm",
    ):
        sub = [
            r
            for r in rows
            if r["reference"] != "?"
            and (
                r["group"] == group
                or (
                    r["group"] != "accepted"
                    and (r["clip"] == group or r["clip"] + r["unit"] == group)
                )
            )
        ]
        print(group, len(sub), end=" ")
        for m in ("opencv", "crnn", "svtr", "fallback"):
            correct = sum(r[m] == r["reference"] for r in sub)
            wrong = sum(bool(r[m]) and r[m] != r["reference"] for r in sub)
            dot = sum(
                r[m] == r["reference"].replace(".", "") and r[m] != r["reference"]
                for r in sub
            )
            print(f"{m}={correct}/{wrong}/{dot}", end=" ")
        print()


if __name__ == "__main__":
    rows = read(out / ("sample-audit.csv" if "--sample" in sys.argv else "audit.csv"))
    metrics(rows)
    if "--sample" in sys.argv:
        sys.exit()
    write(out / "comparison.csv", rows)

    names = {
        "coin": "电池 LED",
        "rgb": "电池 RGB",
        "test": "USB 双路",
        "dmm": "Wavetek 85XT",
        "volt": "METRAHIT",
        "cool": "GTH 215",
        "sampleL": "左 · GTH 175",
        "sampleM": "中 · METRAHIT",
        "sampleR": "右 · GTH 215",
        "rec": "UT58A 侧转",
        "temp": "平板",
    }
    for name, (path, boxes) in clips.items():
        cap = cv.VideoCapture(str(path))
        for i in sorted({int(d["frame"]) for d in rows if d["clip"] in boxes}):
            cap.set(1, i)
            ok, a = cap.read()
            assert ok
            for d in rows:
                k = d["clip"]
                if k not in boxes or int(d["frame"]) != i:
                    continue
                x, y, r, b = boxes[k]
                im = a[y:b, x:r]
                if im.shape[1] > 220:
                    im = cv.resize(
                        im,
                        (220, round(220 * im.shape[0] / im.shape[1])),
                        interpolation=cv.INTER_AREA,
                    )
                d["pic"] = base64.b64encode(
                    cv.imencode(".jpg", im, [cv.IMWRITE_JPEG_QUALITY, 93])[1]
                ).decode()
                d["name"] = names[k] + " " + d["unit"]
        cap.release()
    page = Path("anshin_view.html").read_text(encoding="utf-8-sig")
    (out / "report.html").write_text(
        page.replace("/*DATA*/", json.dumps(rows)), encoding="utf8"
    )

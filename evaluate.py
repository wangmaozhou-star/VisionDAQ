"""Compare frame-indexed readings with manual labels and build the offline viewer."""

import base64, csv, json
from pathlib import Path
from sampling import testframes, extra


def report(out=Path("out"), auto=False):
    data = []
    with (out / "audit.csv").open("w", newline="") as f:
        log = csv.writer(f)
        log.writerow(
            "video unit set frame time_s reference output status result".split()
        )
        for name, unit, title in [
            ("coin", "V", "纽扣电池 · LED"),
            ("rgb", "V", "纽扣电池 · RGB"),
            ("test", "V", "USB · 电压"),
            ("test", "A", "USB · 电流"),
        ]:
            rows = list(csv.DictReader((out / (name + ".csv")).open()))
            # A held display value is not a fresh measurement.
            for row in rows:
                if row[unit + "_status"].startswith("held:"):
                    row[unit] = ""
            values = [float(row[unit]) if row[unit] else None for row in rows]
            times = [float(row["time_s"]) for row in rows]
            assert all(t > s for s, t in zip(times, times[1:]))
            images = []
            audit = []
            for file, indices, count in [
                ("labels", testframes, 40),
                ("extra", extra, 24),
            ]:
                labels = next(
                    row[2].split()
                    for row in csv.reader(open(file + ".csv"))
                    if row[:2] == [name, unit]
                )
                assert len(labels) == count
                images.append(
                    "data:image/png;base64,"
                    + base64.b64encode(
                        (out / (name + str(count) + ".png")).read_bytes()
                    ).decode()
                )
                for k, ref in zip(indices(len(rows)), labels):
                    expected = ref[0] + "." + ref[1:]
                    seen = rows[k][unit]
                    result = (
                        "miss" if not seen else "match" if expected == seen else "wrong"
                    )
                    audit.append([k, expected, result])
                    log.writerow(
                        [
                            name,
                            unit,
                            file,
                            k,
                            times[k],
                            expected,
                            seen,
                            rows[k][unit + "_status"],
                            result,
                        ]
                    )
            print(
                name,
                unit,
                sum(v is not None for v in values),
                len(values),
                [sum(a[2] == s for a in audit) for s in ["match", "miss", "wrong"]],
            )
            data.append(
                dict(
                    name=name,
                    unit=unit,
                    title=title,
                    values=values,
                    times=times,
                    images=images,
                    audit=audit,
                )
            )
    template = Path("viewer.html").read_text(encoding="utf8")
    if auto:
        template = (
            template.replace(
                "人工标定显示区域、三位数字位置、极性和小数点位置",
                "每段仅在首帧粗框一次屏幕，算法推断行数、位数、极性和小数点。单位按录像含义补充",
            )
            .replace("VisionDAQ · 录像复核", "VisionDAQ · 自动校准复核")
            .replace("3 段录像", "自动校准 · 3 段录像")
        )
    (out / "report.html").write_text(
        template.replace("/*DATA*/", json.dumps(data)), encoding="utf8"
    )


if __name__ == "__main__":
    report()

"""Fixed-crop comparison. No refitting on real frames."""

import csv, json, time, sys
from collections import defaultdict
import numpy as np
import torch
from neural import ROOT, model, decode, WEIGHTS
from line_reader import decide, views, decode_line
from studio_data import OUT

BASE = ROOT / "out/neural"


def average(name, left, right):
    def weights(tag):
        return torch.load(OUT / (tag + ".pt"), map_location="cpu", weights_only=True)[
            "weights"
        ]

    a, b = weights(left), weights(right)
    for key in a:
        if a[key].is_floating_point():
            a[key] = torch.lerp(a[key], b[key], 0.5)
    torch.save(dict(weights=a, sources=[left, right]), OUT / (name + ".pt"))


def data(second=False):
    with (BASE / "results.csv").open() as f:
        rows = list(csv.DictReader(f))
    with np.load(BASE / "crops.npz") as cache:
        imgs = [cache["arr_" + r["index"]] for r in rows]
    with np.load(OUT / "scale.npz") as d:
        for i, (im, t) in enumerate(zip(d["images"], d["labels"])):
            rows.append(
                dict(group="scale", clip="scale", frame=i, unit="", reference=t)
            )
            imgs.append(im)
    return rows, np.stack([list(views(im, second)) for im in imgs]).reshape(
        -1, 1, 40, 160
    )


def stats(rows, key):
    ok = wrong = empty = dot = sign = 0

    def places(t):
        return (t.count("."), len(t.rsplit(".", 1)[1]) if "." in t else 0)

    for r in rows:
        t, v = r["reference"], r[key]
        if v == t:
            ok += 1
        elif not v:
            empty += 1
        else:
            wrong += 1
            dot += places(t) != places(v)
            sign += t.startswith("-") != v.startswith("-")
    return dict(match=ok, wrong=wrong, reject=empty, dot=dot, sign=sign)


@torch.no_grad()
def evaluate(tags):
    torch.set_num_threads(3)
    rows, x = data()
    _, bright = data(True)
    summary = {}
    groups = defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
        groups[r["group"] + "/" + r["clip"] + r["unit"]].append(r)
    for tag in tags:
        image = bright if tag.endswith("_led") else x
        name = tag.removesuffix("_led")
        checkpoint = WEIGHTS if name == "first" else OUT / (name + ".pt")
        net = model()
        net.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True)["weights"]
        )
        net.eval()
        preds = []
        for start in range(0, len(x), 96):
            preds.extend(decode(net(torch.from_numpy(image[start : start + 96]))))
        for i, r in enumerate(rows):
            v = preds[i * 3 : i * 3 + 3]
            r[tag] = v[0][0]
            r[tag + "_safe"], r[tag + "_reason"], _ = decide(v)
            r[tag + "_score"] = round(min(p for _, p in v), 6)
            if tag == "first" and r["group"] != "scale":
                assert r["neural"] == r[tag] and r["guarded"] == r[tag + "_safe"]
        summary[tag] = {
            k: [stats(sub, tag), stats(sub, tag + "_safe")] for k, sub in groups.items()
        }
        for name in ("original", "blind", "accepted", "tablet", "scale"):
            a, b = summary[tag][name]
            print(tag, name, *a.values(), "/", *b.values(), flush=True)
    fields = "group clip unit frame reference".split() + [
        k for t in tags for k in [t, t + "_safe", t + "_reason", t + "_score"]
    ]
    with (OUT / "comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    (OUT / "metrics.json").write_text(json.dumps(summary, indent=2), "utf8")


def export(tag):
    import onnxruntime as ort

    net = model()
    net.load_state_dict(
        torch.load(
            OUT / (tag.removesuffix("_led") + ".pt"),
            map_location="cpu",
            weights_only=True,
        )["weights"]
    )
    net.eval()
    path = OUT / (tag + ".onnx")
    torch.onnx.export(
        net,
        torch.zeros(1, 1, 40, 160),
        str(path),
        input_names=["line"],
        output_names=["logits"],
        dynamic_axes={"line": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    with (OUT / "comparison.csv").open() as f:
        rows = list(csv.DictReader(f))
    crops, x = data(tag.endswith("_led"))
    assert len(rows) == len(crops)
    times = []
    for i, r in enumerate(rows):
        start = time.perf_counter()
        result = [
            decode_line(a) for a in session.run(None, {"line": x[i * 3 : i * 3 + 3]})[0]
        ]
        times.append((time.perf_counter() - start) * 1000)
        assert result[0][0] == r[tag] and decide(result)[0] == r[tag + "_safe"], i
    print(tag, len(times), path.stat().st_size, np.percentile(times, [50, 95]))
    if tag == "padded_led":
        with np.load(BASE / "following.npz") as data_next:
            for r, source in zip(rows, crops):
                if source["group"] == "scale":
                    continue
                im = data_next["arr_" + source["index"]]
                value = r[tag + "_safe"]
                r["confirmed"] = ""
                if not im.size or not value:
                    continue
                batch = np.stack(list(views(im, True)))[:, None]
                pred = [decode_line(a) for a in session.run(None, {"line": batch})[0]]
                if decide(pred)[0] == value:
                    r["confirmed"] = value
        confirm = {
            k: stats([r for r in rows if r["group"] == k], "confirmed")
            for k in ["original", "blind", "accepted", "tablet"]
        }
        print(confirm)
        (OUT / "confirmed.json").write_text(json.dumps(confirm, indent=2), "utf8")
        (OUT / "reader.onnx").write_bytes(path.read_bytes())


if __name__ == "__main__":
    if "--export" in sys.argv:
        export(sys.argv[-1])
    else:
        average("balanced", "control", "low")
        average("blend", "control", "padded")
        evaluate(
            [
                "first",
                "control",
                "mixed",
                "gen2",
                "low",
                "padded",
                "balanced",
                "blend",
                "control_led",
                "pad2d_led",
                "padded_led",
            ]
        )

"""Gen3. Only synthetic data. Filter studio metadata before opening any image."""

import hashlib, json, random, sys, time
import cv2 as cv
import numpy as np
import torch
import torch.nn.functional as F
from neural import model, ALPHABET, ROOT
from train_neural import batch
from train_gen2 import dataset, mix
from locator import warp_line_quad
from line_reader import decode_line

OUT = ROOT / "out/phase5"
OUT.mkdir(exist_ok=True, parents=True)
SEED = 53819
BASE = ROOT / "out/gen2/padded.pt"


def studio():
    folder = ROOT / "data/studio3"
    rng = random.Random(SEED)
    crops, labels = [], []
    erased = 0
    for line in (folder / "labels.jsonl").read_text("utf-8-sig").splitlines():
        row = json.loads(line)
        if row["settings"]["device"] not in {"field", "bench", "panel", "climate"}:
            continue
        assert row["status"] == "synthetic" and row["target"] == row["expected"]
        im = cv.imread(str(folder / row["file"]), 0)
        qs = np.float32([c["quad"] for c in row["chars"]])
        if rng.random() < 0.55:
            for c, q in zip(row["chars"], qs):
                if c["char"] == "9":
                    # Extend interior background over bottom stroke, preserve right leg.
                    local = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
                    M = cv.getPerspectiveTransform(local, q)
                    region = np.float32(
                        [[[0.08, 0.83], [0.81, 0.83], [0.81, 1.04], [0.08, 1.04]]]
                    )
                    poly = cv.perspectiveTransform(region, M)[0]
                    x, y = np.rint(
                        cv.perspectiveTransform(np.float32([[[0.45, 0.73]]]), M)[0, 0]
                    ).astype(int)
                    cv.fillConvexPoly(
                        im, np.rint(poly).astype(np.int32), int(im[y, x]), cv.LINE_AA
                    )
                    erased += 1
        quad = [qs[0, 0], qs[-1, 1], qs[-1, 2], qs[0, 3]]
        crop = warp_line_quad(
            im, quad, rng.uniform(0.03, 0.10), rng.uniform(0.01, 0.14)
        )
        if crop is not None:
            crops.append(cv.resize(crop, (160, 40), interpolation=cv.INTER_AREA))
            labels.append(row["target"])
    print("studio", len(labels), "erased", erased)
    x = torch.tensor(np.array(crops), device="cuda").float()[:, None]
    y = torch.zeros(len(labels), 9, dtype=torch.long)
    for i, t in enumerate(labels):
        y[i, : len(t)] = torch.tensor([ALPHABET.index(c) for c in t])
    return (
        norm(x),
        y.cuda(),
        torch.tensor(list(map(len, labels))),
        torch.zeros(len(x), 2, device="cuda"),
        labels,
    )


def norm(x):
    return (x - x.mean((2, 3), True)) / x.std((2, 3), keepdim=True).clamp_min(0.03)


def masks():
    rng = random.Random(SEED)
    a = np.zeros((2048, 40, 160), np.uint8)
    for im in a:
        text = rng.choice(["kWh", "V", "A", "CUM", "OK"])
        size = rng.uniform(0.23, 0.55)
        w, h = cv.getTextSize(text, 0, size, 1)[0]
        x, y = rng.choice(
            [
                (rng.randint(151, 158), rng.randint(9, 39)),
                (rng.randint(2, 10) - w, rng.randint(9, 39)),
                (rng.randint(0, 150), rng.randint(2, 6)),
                (rng.randint(0, 150), 40 + h - rng.randint(2, 6)),
            ]
        )
        cv.putText(im, text, (x, y), 0, size, 255, rng.choice([1, 1, 2]), cv.LINE_AA)
    return torch.tensor(a, device="cuda")[:, None] / 255.0


def train(steps=1500):
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    g = torch.Generator().manual_seed(SEED)
    net = model()
    net.load_state_dict(
        torch.load(BASE, map_location="cpu", weights_only=True)["weights"]
    )
    net = net.cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.00016, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000012)
    orig, rect, bank = dataset("train"), studio(), masks()
    start = time.time()
    for step in range(1, steps + 1):
        parts = [
            batch(72, "cuda", rng, varied=True),
            mix(orig, 12, g),
            mix(rect, 12, g),
        ]
        x, y, l = [torch.cat(items) for items in list(zip(*parts))[:3]]
        bg = x.flatten(2).median(2).values[:, :, None, None]
        ink = torch.where(bg > 0, -1.0, 1.0)
        mask = bank[torch.randint(len(bank), (96,), device="cuda")]
        alpha = torch.rand(96, 1, 1, 1, device="cuda")
        x = torch.lerp(x, bg + ink * 2.4, mask * (alpha > 0.45) * alpha)
        if step % 5 in (1, 2, 3):
            dx, dy = [(4, 2), (9, 3), (19, 6)][step % 5 - 1]
            x = (
                F.interpolate(
                    F.pad(x - bg, (dx, dx, dy, dy)),
                    (40, 160),
                    mode="bilinear",
                    align_corners=False,
                )
                + bg
            )
        z = net(norm(x).contiguous(memory_format=torch.channels_last))
        loss = F.ctc_loss(
            z.log_softmax(1).permute(2, 0, 1), y, torch.full((96,), z.size(2)), l
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sched.step()
        if step % 100 == 0:
            print(step, loss.item(), time.time() - start, flush=True)
    torch.save(
        dict(weights=net.state_dict(), seed=SEED, steps=steps), OUT / "reader.pt"
    )


def export():
    import onnxruntime as ort

    torch.set_num_threads(2)
    net = model().eval()
    net.load_state_dict(
        torch.load(OUT / "reader.pt", map_location="cpu", weights_only=True)["weights"]
    )
    path = OUT / "reader.onnx"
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
    sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    torch.manual_seed(421)
    x = batch(384, "cpu", random.Random(421), varied=True)[0]
    with torch.no_grad():
        a = net(x).numpy()
    b = sess.run(None, {"line": x.numpy()})[0]
    err = float(np.abs(a - b).max())
    assert err < 0.0001 and all(
        decode_line(i)[0] == decode_line(j)[0] for i, j in zip(a, b)
    )
    report = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), max_abs=err)
    for n in (1, 3):
        feed = {"line": x[:n].numpy()}
        times = []
        for i in range(320):
            t = time.perf_counter()
            sess.run(None, feed)
            times.append((time.perf_counter() - t) * 1000)
        report[str(n)] = np.percentile(times[20:], [50, 95]).tolist()
    print(report)
    (OUT / "export.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    export() if "--export" in sys.argv else train()

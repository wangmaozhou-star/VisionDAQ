"""Generate independent batches of synthetic displays on GPU. No real labels."""

import argparse, time
import numpy as np
import torch
import torch.nn.functional as F
from neural import ALPHABET, H, W, WEIGHTS, model, decode
from synth import SEG, reading
import random


def batch(n, device, rng, *, varied=False):
    texts = [reading(rng) for _ in range(n)]
    ids = np.zeros((n, 9), np.int64)
    digits = np.zeros((n, 9, 7), np.float32)
    dots = np.zeros(n, np.float32)
    lengths = []
    for j, t in enumerate(texts):
        ids[j, : len(t)] = [ALPHABET.index(k) for k in t]
        s = t.replace(".", "")
        lengths.append(len(s))
        dots[j] = t.find(".")
        for i, ch in enumerate(s):
            digits[j, i] = [k in SEG[ch] for k in "abcdefg"]
        if varied and rng.random() < 0.55:
            for i, ch in enumerate(s):
                if ch == "9":
                    digits[j, i, 3] = 0  # abcfg
        if rng.random() < 0.2:
            for i, ch in enumerate(s):
                if ch == "7":
                    digits[j, i, 5] = 1

    def gpu(a):
        return torch.as_tensor(a, device=device, dtype=torch.float32).view(n, 1, 1)

    def rand(a=0, b=1):
        return torch.rand((n, 1, 1), device=device) * (b - a) + a

    x = torch.arange(W, device=device).view(1, 1, W) / W
    y = torch.arange(H, device=device).view(1, H, 1) / H
    height = rand(0.4, 0.87)
    if varied:
        tight = rand() < 0.45
        height = torch.where(tight, rand(0.70, 0.91), height)
    top = (1 - height) * rand(0.14, 0.86)
    slope = rand(-0.18, 0.18)
    if varied:
        slope = torch.where(tight, slope * 0.25, slope)
    v = (y - top - (x - 0.5) * slope) / height
    total = rand(0.65, 0.97)
    if varied:
        total = torch.where(tight, rand(0.84, 0.99), total)
    left = (1 - total) * rand(0.12, 0.93)
    u = (x - left) * gpu(lengths) / total + rand(-0.04, 0.25) * (v - 0.5)
    idx = u.floor()
    d = u - idx - 0.5
    w = rand(0.19, 0.34)
    thick = rand(0.06, 0.174)
    tx = thick * rand(0.52, 0.83)
    ty = thick * 0.5
    # Horizontal and vertical bars with bevelled ends.
    gap = rand(-0.018, 0.04)

    def bar(a, b, l, r):
        return torch.minimum(r - b, l - a - gap - b * 0.55)

    hor = bar(d.abs(), (v * 2 - (v * 2).round()).abs() * 0.5, w, ty)
    ver = bar(
        ((v - 0.25) * 2 - ((v - 0.25) * 2).round()).abs() * 0.5,
        (d.abs() - w).abs(),
        0.25,
        tx,
    )
    hi = torch.where(v < 0.25, 0, torch.where(v < 0.75, 6, 3))
    vi = torch.where(d > 0, torch.where(v < 0.5, 1, 2), torch.where(v < 0.5, 5, 4))
    lut = torch.as_tensor(digits, device=device).view(n, -1)
    base = idx.clamp(0, 8).long() * 7
    ghost = rand(0, 0.32)

    def lit(a, i, guard):
        on = lut.gather(1, (base + i).flatten(1)).view(n, H, W)
        return (a * 40 + 0.5).clamp(0, 1) * guard * (ghost + (1 - ghost) * on)

    body = torch.maximum(
        lit(hor, hi, (v > -0.12) & (v < 1.12)), lit(ver, vi, (v > 0) & (v < 1))
    )
    body = body * ((idx >= 0) & (idx < gpu(lengths)))
    pos = gpu(dots)
    dx = (u - pos - rand(-0.055, 0.055)) * 0.7
    dy = v - rand(0.91, 1.04)
    dot = (rand(0.043, 0.09) - (dx.square() + dy.square()).sqrt()) * 36 + 0.5
    img = torch.maximum(body, dot.clamp(0, 1) * (pos >= 0) * rand(0.6, 1.1))
    # Random illumination and shadows, weak inactive LCD strokes, optical blur.
    # Partial unit labels and casing near the digit row.
    unit = (
        (rand(0.015, 0.044) - (v - rand(1.12, 1.35) - 2 * (x - rand()).abs()).abs())
        .sign()
        .clamp_min(0)
    )
    img = torch.maximum(img, unit * rand(0.25, 1.1))
    edge = (
        (v < rand(-0.55, -0.1))
        | (v > rand(1.14, 1.55))
        | (x < rand(-0.16, 0.055))
        | (x > rand(0.955, 1.18))
    )
    img = (
        img * rand(0.7, 1.3)
        + rand(-0.4, 0.4) * x
        + rand(-0.3, 0.3) * y
        + edge * rand(-1, 1.6)
    )
    img += rand(-0.52, 0.52) * torch.exp(
        -((x - rand() + y * rand(-0.5, 0.5)) / rand(0.05, 0.4)).square()
    )
    img = img[:, None]
    img = torch.lerp(img, F.avg_pool2d(img, 3, 1, 1), rand(0, 1)[:, None])
    img = torch.lerp(img, F.avg_pool2d(img, (3, 5), 1, (1, 2)), rand(0, 0.86)[:, None])
    img += torch.randn_like(img) * rand(0.005, 0.09)[:, None]
    img *= torch.where(rand() < 0.65, -1.0, 1.0)[:, None]
    img = (img - img.mean((2, 3), keepdim=True)) / img.std(
        (2, 3), keepdim=True
    ).clamp_min(0.03)
    return (
        img,
        torch.as_tensor(ids, device=device),
        torch.tensor(list(map(len, texts))),
        texts,
    )


def train(steps, b, seed):
    torch.manual_seed(seed)
    torch.backends.cudnn.allow_tf32 = True
    rng = random.Random(seed)
    net = model().cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, fused=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 0.0025, steps, pct_start=0.08)
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    valid = batch(256, "cuda", random.Random(seed + 10000))
    for step in range(1, steps + 1):
        x, y, l, _ = batch(b, "cuda", rng)
        z = net(x.contiguous(memory_format=torch.channels_last))
        loss = F.ctc_loss(
            z.log_softmax(1).permute(2, 0, 1), y, torch.full((b,), z.size(2)), l
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sched.step()
        if step in (1, 50) or step % 250 == 0 or step == steps:
            net.eval()
            with torch.no_grad():
                preds = decode(net(valid[0]))
            net.train()
            print(
                step,
                round(time.time() - start, 1),
                round(loss.item(), 3),
                sum(p[0] == t for p, t in zip(preds, valid[3])),
                preds[0],
                valid[3][0],
                flush=True,
            )
            tmp = WEIGHTS.with_suffix(".tmp")
            torch.save(dict(weights=net.state_dict(), step=step, seed=seed), tmp)
            tmp.replace(WEIGHTS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3500)
    parser.add_argument("--batch", type=int, default=96)
    args = parser.parse_args()
    train(args.steps, args.batch, 372)

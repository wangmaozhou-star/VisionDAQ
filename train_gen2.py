"""Controlled continued training from VisionDAQ's 2D checkpoint."""

import random, time, argparse
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from neural import ALPHABET, WEIGHTS, model
from train_neural import batch
from studio_data import OUT


def dataset(name):
    with np.load(OUT / (name + ".npz")) as d:
        texts = d["labels"].tolist()
        assert (
            (d["devices"] == "scale").all()
            if name == "scale"
            else not (d["devices"] == "scale").any()
        )
        x = torch.from_numpy(d["images"]).cuda().float()[:, None]
        x = (x - x.mean((2, 3), keepdim=True)) / x.std(
            (2, 3), keepdim=True, unbiased=False
        ).clamp_min(3.0)
        pos = torch.from_numpy(d["coords"]).cuda()
    ids = torch.zeros(len(texts), 9, dtype=torch.long)
    for j, t in enumerate(texts):
        ids[j, : len(t)] = torch.tensor([ALPHABET.index(c) for c in t])
    return x, ids.cuda(), torch.tensor(list(map(len, texts))), pos, texts


def mix(data, n, generator):
    X, Y, L, P, _ = data
    idx = torch.randint(len(X), (n,), generator=generator)
    ids = idx.cuda()
    x = X[ids]

    def rnd():
        return torch.rand(n, 1, 1, 1, device="cuda")

    x = torch.lerp(x, F.avg_pool2d(x, 3, 1, 1), rnd() * 0.75)
    x += torch.randn_like(x) * rnd() * 0.14
    x = x * (0.85 + 0.3 * rnd())
    return x, Y[ids], L[idx], P[ids]


def train(tag, steps, fraction, aux, seed=3691):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    g = torch.Generator().manual_seed(seed)
    net = model()
    net.load_state_dict(
        torch.load(WEIGHTS, weights_only=True, map_location="cpu")["weights"]
    )
    net = net.cuda().to(memory_format=torch.channels_last)
    # Last hidden activation has shape N x 96 x 1 x 40.
    head = nn.Conv2d(96, 2, 1).cuda()
    opt = torch.optim.AdamW(
        [*net.parameters(), *head.parameters()], lr=0.00022, fused=True
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000015)
    n = round(96 * fraction)
    if aux and not n:
        raise ValueError("auxiliary targets require 3D data")
    data = dataset("train") if n else None
    start = time.time()
    for step in range(1, steps + 1):
        x, y, l, _ = batch(96 - n, "cuda", rng)
        if n:
            a, b, c, pos = mix(data, n, g)
            x, y, l = torch.cat([x, a]), torch.cat([y, b]), torch.cat([l, c])
        if tag in ("padded", "low", "pad2d"):
            # Teach the same scale changes used by the three-view runtime.
            pad = step % 4
            if pad in (1, 2):
                dx, dy = [(8, 3), (19, 6)][pad - 1]
                bg = x.flatten(2).median(2).values[:, :, None, None]
                x = (
                    F.interpolate(
                        F.pad(x - bg, (dx, dx, dy, dy)),
                        size=(40, 160),
                        mode="bilinear",
                        align_corners=False,
                    )
                    + bg
                )
                x = (x - x.mean((2, 3), keepdim=True)) / x.std(
                    (2, 3), keepdim=True
                ).clamp_min(0.03)
                if aux:
                    pos = torch.where(pos >= 0, (pos * 160 + dx) / (160 + 2 * dx), pos)
        features = net[:-2](x.contiguous(memory_format=torch.channels_last))
        z = net[-2:](features)
        loss = F.ctc_loss(
            z.log_softmax(1).permute(2, 0, 1), y, torch.full((len(x),), z.size(2)), l
        )
        if aux:
            pred = head(features[-n:]).squeeze(2)
            t = torch.arange(pred.shape[-1], device="cuda") + 0.5
            target = torch.exp(-0.5 * ((t - pos[:, :, None] * len(t)) / 0.85).square())
            loss = loss + 0.12 * F.binary_cross_entropy_with_logits(
                pred, target, weight=1 + target * 6
            )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        sched.step()
        if step % 200 == 0 or step == steps:
            print(
                tag,
                step,
                round(loss.item(), 4),
                round(time.time() - start, 1),
                flush=True,
            )
    net.eval()
    torch.save(
        dict(
            weights=net.state_dict(), steps=steps, seed=seed, fraction=fraction, aux=aux
        ),
        OUT / (tag + ".pt"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument(
        "--runs",
        nargs="+",
        default=["control", "mixed", "gen2", "low", "padded", "pad2d"],
    )
    args = parser.parse_args()
    for tag in args.runs:
        fraction, aux = {
            "control": (0, False),
            "mixed": (0.25, False),
            "gen2": (0.25, True),
            "padded": (0.25, True),
            "low": (0.0625, True),
            "pad2d": (0, False),
        }[tag]
        train(tag, args.steps, fraction, aux)

"""Single line seven-segment CTC recognizer. Input is a user-selected line."""

from pathlib import Path
from line_reader import ALPHABET, H, W, MODEL, preprocess
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "out/neural/reader.pt"


def model():
    layers = []
    c = 1
    for n, stride in [(24, 2), (48, 2), (64, (2, 1)), (96, (2, 1)), (96, 1)]:
        layers.extend(
            [nn.Conv2d(c, n, 3, stride, 1, bias=False), nn.BatchNorm2d(n), nn.ReLU()]
        )
        c = n
    return nn.Sequential(
        *layers,
        nn.Conv2d(c, 96, (3, 3), padding=(0, 1)),
        nn.ReLU(),
        nn.Conv2d(96, len(ALPHABET), 1),
        nn.Flatten(2)
    )


def decode(logits):
    probs, ids = logits.float().softmax(1).max(1)
    result = []
    for line, scores in zip(ids.tolist(), probs.tolist()):
        chars = []
        conf = []
        last = 0
        for k, p in zip(line, scores):
            if k and k != last:
                chars.append(ALPHABET[k])
                conf.append(p)
            elif k:
                conf[-1] = max(conf[-1], p)
            last = k
        result.append(("".join(chars), min(conf, default=0.0)))
    return result


if __name__ == "__main__":
    net = model()
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    net.load_state_dict(state["weights"])
    net.eval()
    torch.onnx.export(
        net,
        torch.zeros(1, 1, H, W),
        str(MODEL),
        input_names=["line"],
        output_names=["logits"],
        dynamic_axes={"line": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    print(state["step"], sum(p.numel() for p in net.parameters()), MODEL.stat().st_size)

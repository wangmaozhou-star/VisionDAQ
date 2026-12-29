from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import requests, hashlib

base = "https://raw.githubusercontent.com/"
sources = {
    "coin.mp4": (
        "prenone/MultimeterReader/HEAD/tests/video1/coincell_led.mp4",
        10689933,
    ),
    "rgb.mp4": (
        "prenone/MultimeterReader/HEAD/tests/video1/coincell_led_rgb.mp4",
        18510584,
    ),
    "test.mov": ("suyashkumar/seven-segment-ocr/HEAD/sample_files/test.mov", 23909820),
}


def fetch(name):
    url, size = sources[name]
    path = Path("samples") / name
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        r = requests.get(base + url, timeout=75)
        r.raise_for_status()
        assert len(r.content) == size
        path.write_bytes(r.content)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if f"{digest}  {name}" not in Path("SHA256SUMS").read_text().splitlines():
        raise ValueError(f"Unexpected SHA256 for {name}")
    print(name, digest, flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch, sources))

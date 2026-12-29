"""Render SevenSegLab locally into the same JPEG/labels.jsonl format as its ZIPs."""

import base64, json, random, subprocess, time, urllib.request, argparse, tempfile
from pathlib import Path
import websocket

ROOT = Path(__file__).resolve().parent
STUDIO = ROOT.parent / "SevenSegLab" / "meter3d" / "index.html"
DEVICES = ["field", "bench", "panel", "climate", "scale"]


def render(folder, count, seed):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "images").mkdir(exist_ok=True)
    if (folder / "labels.jsonl").exists():
        raise FileExistsError("Choose a new render directory")
    temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    profile = Path(temp.name)
    edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    proc = subprocess.Popen(
        [
            edge,
            "--headless=new",
            "--no-first-run",
            "--disable-background-networking",
            "--remote-debugging-port=0",
            "--user-data-dir=" + str(profile.resolve()),
            "about:blank",
        ],
        creationflags=subprocess.CREATE_NO_WINDOW,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(150):
            try:
                port = (profile / "DevToolsActivePort").read_text().splitlines()[0]
                tabs = json.load(
                    urllib.request.urlopen(
                        "http://127.0.0.1:" + port + "/json/list", timeout=2
                    )
                )
                ws = websocket.create_connection(
                    next(
                        t["webSocketDebuggerUrl"] for t in tabs if t["type"] == "page"
                    ),
                    suppress_origin=True,
                    timeout=80,
                )
                break
            except Exception:
                time.sleep(0.15)
        else:
            raise RuntimeError("Edge startup")

        def run(expr):
            ws.send(
                json.dumps(
                    dict(
                        id=1,
                        method="Runtime.evaluate",
                        params=dict(
                            expression=expr, returnByValue=True, awaitPromise=True
                        ),
                    )
                )
            )
            while True:
                msg = json.loads(ws.recv())
                if msg.get("id") == 1:
                    break
            res = msg["result"]
            if "exceptionDetails" in res:
                raise RuntimeError(str(res)[:700])
            return res["result"].get("value")

        ws.send(
            json.dumps(
                dict(id=3, method="Page.navigate", params=dict(url=STUDIO.as_uri()))
            )
        )
        time.sleep(2)
        for _ in range(80):
            if run("typeof annotation==='function' && typeof renderer!=='undefined'"):
                break
            time.sleep(0.25)
        print(
            run(
                """renderer.shadowMap.enabled=false;renderer.setPixelRatio(1);
        renderer.setSize(360,216,false);camera.aspect=360/216;camera.updateProjectionMatrix();
        window.makeSample=([dev,value,az,glass,rx,ry,rz,zoom,dust,prints])=>{
          if(dev!==current)selectDevice(dev);
          const d=devices[current];pivot.set(d.x,d.y,d.z);
          $('zoom').value=zoom*69/d.width;
          $('light').value=az;$('glass').value=glass;$('dust').value=dust;$('prints').value=prints;
          q.setFromEuler(new T.Euler(rx,ry,rz,'YXZ'));
          drawLCD(value,current,d.unit);render();
          if(renderer.getContext().isContextLost())throw Error('WebGL lost');
          return [annotation(value),stage.toDataURL('image/jpeg',.94).split(',')[1]]
        };[Object.keys(devices),stage.width,stage.height]"""
            ),
            flush=True,
        )
        start = time.time()
        with (folder / "labels.jsonl").open("x", encoding="utf8") as f:
            for i in range(count):
                rng = random.Random(seed + i)
                dev = DEVICES[i % 5]
                n = rng.choice([3, 4, 4])
                s = "".join(rng.choices("0123456789", k=n))
                if rng.random() < 0.28:
                    s = "0" + s[1:]
                p = rng.choice([0, 1, 1, 2, 2, 3, n])
                if p:
                    s = s[:-p] + "." + s[-p:]
                if rng.random() < 0.31:
                    s = "-" + s
                u = rng.uniform
                args = [
                    dev,
                    s,
                    rng.randint(-180, 180),
                    rng.randint(0, 65),
                    u(-0.46, 0.46),
                    u(-0.56, 0.56),
                    u(-0.125, 0.125),
                    u(249, 324),
                    rng.randint(0, 46),
                    rng.randint(0, 54),
                ]
                row, data = run("makeSample(" + json.dumps(args) + ")")
                row.update(file=f"images/{i:06}.jpg", seed=seed + i)
                (folder / row["file"]).write_bytes(base64.b64decode(data))
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                if i == 4 or (i + 1) % 50 == 0:
                    f.flush()
                    print(i + 1, round(time.time() - start, 2), flush=True)
    finally:
        if "ws" in locals():
            ws.send(json.dumps(dict(id=2, method="Browser.close")))
            ws.close()
        try:
            proc.wait(timeout=4)
        except subprocess.TimeoutExpired:
            proc.terminate()
        temp.cleanup()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--count", type=int, default=2500)
    args = parser.parse_args()
    render(args.folder, args.count, 710000)

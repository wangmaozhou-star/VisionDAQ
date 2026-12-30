"""Offline video measurement workbench."""

import bisect
import copy
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from pathlib import Path
import cv2 as cv
from read_meter import ROOT, make_reader, centers, scan, save_csv, hold_last
from calibrate import calibrate

dark = "#102337"
mint = "#42e4bd"
fields = {
    "digits": "位数",
    "places": "小数位",
    "x": "左侧 X",
    "y": "顶部 Y",
    "pitch": "位间距",
    "width": "单字宽",
    "height": "字高",
    "slant": "倾斜量",
}
reasons = {
    "truncated": "末位可能出框",
    "format": "网络输出格式异常",
    "disagree": "多次识别不一致",
    "uncertain": "网络置信度低",
    "unconfirmed": "次帧未确认",
    "transient": "刷新过渡帧",
    "contrast": "对比度低",
    "dot": "未见小数点",
    "pattern": "段码不符",
    "transition": "临界读数",
    "ok": "有效",
}


def fit(x, y, right, bottom, n, places, unit, led, bar, W):
    pitch = (right - x) / (n - 0.35)
    width = round(0.65 * pitch)
    h = bottom - y
    return dict(
        x=x,
        y=y,
        width=width,
        height=h,
        pitch=round(pitch),
        digits=n,
        places=places,
        slant=round(0.12 * h),
        left=max(0, x - round(0.6 * pitch)),
        right=min(W, right + round(0.6 * pitch)),
        unit=unit,
        led=led,
        bar=bar,
        dot=[round(x + (n - places - 0.22) * pitch), bottom],
    )


class App:
    def __init__(self, w):
        self.w = w
        w.title("VisionDAQ  ·  视频读数工作台")
        w.geometry("1040x740")
        w.minsize(880, 650)
        w.option_add("*Font", ("Microsoft YaHei UI", 10))
        self.channels = []
        self.rows = []
        self.display_rows = []
        self.cap = self.frame = self.path = None
        self.index = self.i = 0
        self.busy = self.zoom = False
        self.start = None
        bar = tk.Frame(w, bg=dark, padx=16, pady=10)
        bar.pack(fill="x")
        tk.Label(
            bar, text="VisionDAQ", font=("Arial", 18, "bold"), bg=dark, fg=mint
        ).pack(side="left", padx=(0, 22))
        ttk.Button(bar, text="打开录像", command=self.choose).pack(side="left")
        for key, label in zip(
            ("coin", "rgb", "test"), ["纽扣电池", "RGB 负载", "USB 双路"]
        ):
            ttk.Button(bar, text=label, command=lambda k=key: self.demo(k)).pack(
                side="left", padx=3
            )
        self.name = tk.Label(bar, bg=dark, fg="white")
        self.name.pack(side="right")
        panel = ttk.Frame(w, padding=12, width=300)
        panel.pack(side="right", fill="y")
        panel.pack_propagate(False)
        top = ttk.Frame(panel)
        top.pack(fill="x")
        self.combo = ttk.Combobox(top, width=10, state="readonly")
        self.combo.pack(side="left")
        self.combo.bind(
            "<<ComboboxSelected>>", lambda e: self.select(self.combo.current())
        )
        ttk.Button(top, text="新增", width=6, command=self.add).pack(
            side="left", padx=6
        )
        ttk.Button(top, text="移除", width=6, command=self.remove).pack(side="left")
        self.value = tk.Label(
            panel, text="—", font=("Consolas", 28, "bold"), fg="#086b60"
        )
        self.value.pack(pady=(8, 0))
        self.status = ttk.Label(panel, text="打开录像或选择样片", wraplength=270)
        self.status.pack()
        self.auto = tk.BooleanVar(value=True)
        self.neural = tk.BooleanVar(value=False)
        self.second = tk.BooleanVar(value=False)
        self.third = tk.BooleanVar(value=False)
        self.confirm = tk.BooleanVar(value=False)
        self.tgate = tk.BooleanVar(value=False)
        self.track = tk.BooleanVar(value=True)
        self.rotate = tk.BooleanVar(value=False)
        options = ttk.Frame(panel)
        opt_row1 = ttk.Frame(options)
        opt_row1.pack(fill="x")
        ttk.Checkbutton(opt_row1, text="二代", variable=self.second,
                        command=lambda: self.third.set(False)).pack(side="left")
        ttk.Checkbutton(opt_row1, text="三代", variable=self.third,
                        command=lambda: self.second.set(False)).pack(side="left")
        ttk.Checkbutton(opt_row1, text="次帧确认", variable=self.confirm).pack(
            side="left"
        )
        ttk.Checkbutton(opt_row1, text="逆时针90°", variable=self.rotate).pack(
            side="left"
        )
        self.gen3_warning = ttk.Label(options, text="三代实验版可能漏读小数，请核对原帧", foreground="#b45309")
        def show_generation_warning(*_):
            if self.third.get():
                self.gen3_warning.pack(anchor="w")
            else:
                self.gen3_warning.pack_forget()
        self.third.trace_add("write", show_generation_warning)
        opt_row2 = ttk.Frame(options)
        opt_row2.pack(fill="x", pady=(2, 0))
        ttk.Checkbutton(opt_row2, text="过渡拒读", variable=self.tgate).pack(side="left")
        ttk.Checkbutton(opt_row2, text="跟踪", variable=self.track).pack(side="left")
        ttk.Button(opt_row2, text="自动定位", width=9, command=self.auto_locate).pack(
            side="right"
        )
        ttk.Checkbutton(
            panel,
            text="神经网络 · 下次框选单行（实验）",
            variable=self.neural,
            command=lambda: (
                options.pack(before=auto_button, anchor="w", fill="x")
                if self.neural.get()
                else options.pack_forget()
            ),
        ).pack(anchor="w")
        auto_button = ttk.Checkbutton(
            panel, text="自动校准 · 一次框选多行", variable=self.auto
        )
        auto_button.pack(anchor="w")
        self.vars = {}
        grid = ttk.Frame(panel)
        grid.pack(pady=10)
        for j, (k, label) in enumerate(fields.items()):
            v = self.vars[k] = tk.StringVar(
                value={"digits": "3", "places": "2"}.get(k, "0")
            )
            ttk.Label(grid, text=label).grid(
                row=j // 2, column=j % 2 * 2, sticky="w", padx=4, pady=4
            )
            lo, hi = {"digits": (1, 8), "places": (0, 7), "slant": (-500, 500)}.get(
                k, (0, 16000)
            )
            ttk.Spinbox(grid, textvariable=v, width=5, from_=lo, to=hi).grid(
                row=j // 2, column=j % 2 * 2 + 1
            )
            v.trace_add("write", self.change)
        self.led = tk.BooleanVar()
        self.bar = tk.BooleanVar()
        for v, label in [(self.led, "亮字暗底 LED"), (self.bar, "兼容左上段亮起的 7")]:
            ttk.Checkbutton(panel, text=label, variable=v, command=self.change).pack(
                anchor="w"
            )
        ttk.Button(panel, text="放大读数区 / 返回全图", command=self.toggle).pack(
            fill="x", pady=8
        )
        ttk.Label(
            panel,
            text="框住完整屏幕，四周留一点空白。\n青点是段中心，橙点是小数点。\n右键修正小数点，取消自动可手调。",
            foreground="#506479",
        ).pack(anchor="w")
        self.run = ttk.Button(panel, text="开始提取", command=self.process)
        self.run.pack(fill="x", pady=(14, 6))
        self.progress = ttk.Progressbar(panel)
        self.progress.pack(fill="x")
        self.info = ttk.Label(panel, text="")
        self.info.pack(pady=5)
        ttk.Button(panel, text="导出全部通道 CSV", command=self.export).pack(fill="x")
        main = ttk.Frame(w, padding=12)
        main.pack(fill="both", expand=True)
        self.chart = tk.Canvas(main, height=145, bg=dark, highlightthickness=0)
        self.chart.pack(side="bottom", fill="x")
        self.chart.bind("<Configure>", lambda e: self.plot())
        self.chart.bind("<Button-1>", self.jump)
        playback = ttk.Frame(main)
        playback.pack(side="bottom", fill="x", pady=8)
        self.hold = tk.BooleanVar(value=True)
        ttk.Checkbutton(playback, text="拒读沿用上次读数", variable=self.hold).pack(side="right")
        self.hold.trace_add("write", self.refresh_readings)
        self.slider = ttk.Scale(playback, command=self.seek)
        self.slider.pack(side="left", fill="x", expand=True, padx=(0, 10))
        self.image = tk.Canvas(main, bg="#192f43", highlightthickness=0)
        self.image.pack(fill="both", expand=True)
        self.image.bind("<Configure>", lambda e: self.draw())
        self.image.bind("<Button-1>", self.begin)
        self.image.bind("<B1-Motion>", self.drag)
        self.image.bind("<ButtonRelease-1>", self.end)
        self.image.bind("<Button-3>", self.dot)
        self.loading = False
        if (ROOT / "samples/test.mov").exists():
            self.demo("test")

    def choose(self):
        if self.busy:
            return
        p = filedialog.askopenfilename(
            filetypes=[("录像", "*.mp4 *.mov *.avi *.mkv *.webm"), ("全部", "*")]
        )
        if p:
            self.open(Path(p), [])

    def demo(self, k):
        self.open(
            ROOT / "samples" / (k + (".mov" if k == "test" else ".mp4")),
            [],
        )

    def open(self, p, qs):
        if self.busy:
            return
        c = cv.VideoCapture(str(p))
        ok, a = c.read()
        if not ok:
            c.release()
            return messagebox.showerror(
                "无法读取", "请检查编码或先运行 fetch.py 下载样片"
            )
        if self.cap:
            self.cap.release()
        self.cap, self.path, self.frame, self.channels = c, p, a, qs
        self.name.config(text=p.name[:22])
        self.n = max(1, int(c.get(cv.CAP_PROP_FRAME_COUNT)))
        self.slider.configure(to=self.n - 1)
        self.slider.set(0)
        self.i = 0
        self.clear()
        self.select(0)

    def clear(self):
        self.rows = []
        self.display_rows = []
        self.info.config(text="")
        self.progress["value"] = 0
        self.chart.delete("all")

    def select(self, i):
        if self.busy:
            self.combo.current(self.index)
            return
        self.index = i
        self.loading = True
        self.combo["values"] = [q["unit"] for q in self.channels] + ["待框选"]
        self.combo.current(i)
        self.zoom = i < len(self.channels)
        if self.zoom:
            q = self.channels[i]
            for k, v in self.vars.items():
                v.set(q[k])
            self.led.set(q["led"])
            self.bar.set(q["bar"])
        else:
            for k, v in self.vars.items():
                v.set({"digits": 3, "places": 2}.get(k, 0))
            self.led.set(False)
            self.bar.set(False)
        self.run.state(["!disabled"])
        self.loading = False
        self.draw()
        self.plot()

    def add(self):
        if self.frame is not None and not self.busy:
            self.select(len(self.channels))

    def remove(self):
        if self.busy or self.index >= len(self.channels):
            return
        self.channels.pop(self.index)
        self.clear()
        self.select(0)

    def change(self, *args):
        if self.loading or self.busy or self.index >= len(self.channels):
            return
        if "line" in self.channels[self.index] or "quad" in self.channels[self.index]:
            return
        self.clear()
        try:
            values = {k: int(v.get()) for k, v in self.vars.items()}
        except ValueError:
            return self.invalid()
        if not (
            1 <= values["digits"] <= 8
            and 0 <= values["places"] < values["digits"]
            and min(values[k] for k in ("height", "pitch", "width")) > 0
            and max(map(abs, values.values())) <= 16000
        ):
            return self.invalid()
        q = self.channels[self.index]
        q.update(values, led=self.led.get(), bar=self.bar.get())
        self.run.state(["!disabled"])
        self.draw()

    def invalid(self):
        self.value.config(text="—")
        self.status.config(text="检查参数，小数位应小于位数")
        self.run.state(["disabled"])

    def toggle(self):
        self.zoom = not self.zoom
        self.draw()

    def draw(self):
        a = self.image
        a.delete("all")
        if self.frame is None:
            return
        H, W = self.frame.shape[:2]
        q = self.channels[self.index] if self.index < len(self.channels) else None
        l, t, r, b = 0, 0, W, H
        if self.zoom and q:
            l, r = q["left"], q["right"]
            t, b = max(0, q["y"] - 20), min(H, q["y"] + q["height"] + 20)
            if t >= b:
                t, b = 0, H
        w, h = a.winfo_width(), a.winfo_height()
        s = min(w / (r - l), h / (b - t))
        self.s, self.ox, self.oy = s, (w - (r + l) * s) / 2, (h - (t + b) * s) / 2
        pic = cv.resize(
            self.frame[t:b, l:r],
            (max(1, round((r - l) * s)), max(1, round((b - t) * s))),
            interpolation=cv.INTER_LINEAR if s >= 1 else cv.INTER_AREA,
        )
        self.photo = tk.PhotoImage(data=cv.imencode(".png", pic)[1].tobytes())
        a.create_image(w / 2, h / 2, image=self.photo)
        value, why = "", "左键框选数字"
        held = False
        if q:
            if "quad" in q:
                pts = []
                for px, py in q["quad"]:
                    pts.extend([self.ox + px * s, self.oy + py * s])
                a.create_polygon(*pts, outline=mint, fill="", width=2)
                a.create_oval(
                    pts[0] - 3, pts[1] - 3, pts[0] + 3, pts[1] + 3, outline="#ff5555", width=2
                )
            elif "line" in q:
                x, y, right, bottom = q["line"]
                a.create_rectangle(
                    self.ox + x * s,
                    self.oy + y * s,
                    self.ox + right * s,
                    self.oy + bottom * s,
                    outline=mint,
                    width=2,
                )
            for j, (x, y) in enumerate([] if ("line" in q or "quad" in q) else centers(q)):
                X, Y = self.ox + x * s, self.oy + y * s
                color = mint if j < q["digits"] * 7 else "#ff9637"
                a.create_oval(X - 3, Y - 3, X + 3, Y + 3, outline=color, width=2)
            try:
                has_temporal = q.get("confirm") or q.get("temporal") in (
                    "confirm_next",
                    "confirm_both",
                    "transient_gate",
                )
                if self.i < len(self.display_rows):
                    k = 2 + 3 * self.index
                    row = self.display_rows[self.i]
                    value, key = row[k : k + 2]
                    held = key.startswith("held:")
                else:
                    value, key, _ = make_reader(
                        q, self.frame if "quad" in q else self.frame.shape
                    ).read(self.frame)
                prefix = (
                    ("CNN3-AUTO · " if "quad" in q else "CNN3 · ")
                    if q.get("generation") == 3
                    else "CNN2-AUTO · "
                    if "quad" in q
                    else (("CNN2 · " if q.get("second") else "CNN1 · ") if "line" in q else "")
                )
                why = prefix + reasons.get(key, key)
                if held:
                    source = row[2 + 3 * len(self.channels) + self.index]
                    cause = key.split(":", 1)[1]
                    age = row[1] - self.times[source]
                    why = f"沿用第 {source} 帧 · 已过 {age:.3f} 秒 · {reasons.get(cause, cause)}"
                if has_temporal and not self.rows:
                    why += " · 单帧预览"
            except ValueError:
                why = "采样点越界，请重新框选"
        self.value.config(text=value or "—", fg="#b45309" if held else "#086b60")
        self.status.config(text=f"帧 {self.i}  ·  {why}")
        self.cursor()

    def xy(self, e):
        return round((e.x - self.ox) / self.s), round((e.y - self.oy) / self.s)

    def begin(self, e):
        if not self.busy and self.frame is not None:
            self.start = (e.x, e.y, *self.xy(e))

    def drag(self, e):
        if self.start:
            self.image.delete("box")
            self.image.create_rectangle(
                *self.start[:2], e.x, e.y, outline=mint, width=2, tags="box"
            )

    def end(self, e):
        if not self.start:
            return
        x, y = self.start[2:]
        self.start = None
        self.image.delete("box")
        if self.busy:
            return
        r, b = self.xy(e)
        x, r = sorted([x, r])
        y, b = sorted([y, b])
        H, W = self.frame.shape[:2]
        if not (0 <= x < r <= W and 0 <= y < b <= H and b - y >= 10):
            return
        if self.neural.get():
            if r - x < 18:
                return
            used = {q["unit"] for q in self.channels}
            unit = (
                self.channels[self.index]["unit"]
                if self.index < len(self.channels)
                else next(
                    f"CH{k}" for k in range(1, len(used) + 2) if f"CH{k}" not in used
                )
            )
            q = fit(x, y, r, b, 3, 0, unit, False, False, W)
            q.update(
                line=(x, y, r, b),
                left=x,
                right=r,
                rotate=self.rotate.get(),
                second=self.second.get() or self.third.get(),
                generation=3 if self.third.get() else 2 if self.second.get() else 1,
                confirm=self.confirm.get(),
                temporal=(
                    "confirm_next"
                    if self.confirm.get()
                    else ("transient_gate" if self.tgate.get() else "none")
                ),
            )
            try:
                make_reader(q, self.frame.shape)
            except Exception as exc:
                return messagebox.showerror("神经网络加载失败", str(exc))
            self.channels[self.index : self.index + 1] = [q]
            self.clear()
            self.select(self.index)
            self.info.config(text="实验模式，请核对读数。段参数无效。", wraplength=260)
            return
        if self.auto.get():
            try:
                rows = calibrate(self.frame, (x, y, r, b))
            except ValueError as ex:
                self.draw()
                self.info.config(text=str(ex), wraplength=260)
                return
            # Replace the current channel and any other rows inside this selection.
            keep = [
                q
                for j, q in enumerate(self.channels)
                if j != self.index
                and not (
                    x <= q["x"] + (q["digits"] - 1) * q["pitch"] / 2 <= r
                    and y <= q["y"] + q["height"] / 2 <= b
                )
            ]
            used = {q["unit"] for q in keep}
            for q in rows:
                q["unit"] = next(
                    f"CH{k}" for k in range(1, len(used) + 2) if f"CH{k}" not in used
                )
                used.add(q["unit"])
            self.channels = keep + rows
            self.clear()
            self.select(len(keep))
            self.info.config(text=f"已识别 {len(rows)} 行，请核对小数点")
            return
        try:
            n, p = [int(self.vars[k].get()) for k in ("digits", "places")]
        except ValueError:
            return self.invalid()
        if not (1 <= n <= 8 and 0 <= p < n and r - x >= 6 * n):
            return self.invalid()
        if self.index == len(self.channels):
            unit = next(
                f"CH{i}"
                for i in range(1, len(self.channels) + 2)
                if all(q["unit"] != f"CH{i}" for q in self.channels)
            )
            self.channels.append({"unit": unit})
        self.channels[self.index] = fit(
            x,
            y,
            r,
            b,
            n,
            p,
            self.channels[self.index]["unit"],
            self.led.get(),
            self.bar.get(),
            W,
        )
        self.clear()
        self.select(self.index)

    def auto_locate(self):
        if self.busy or self.frame is None:
            return
        try:
            from locator import locate_lines, warp_line_quad
            from tracker import read_quad_crop
        except Exception as exc:
            return messagebox.showerror("自动定位加载失败", str(exc))

        H, W = self.frame.shape[:2]
        third = self.third.get()
        dets = locate_lines(self.frame, score_thresh=0.35, enhance=third)
        verified = []
        high_conf = []
        for d in dets:
            crop = warp_line_quad(self.frame, d["quad"])
            if crop is None:
                continue
            val, st, _ = read_quad_crop(self.frame, d["quad"], crop, third=third)
            if st == "ok":
                verified.append(d)
            elif d["score"] >= 0.65:
                high_conf.append(d)
        chosen = verified if verified else high_conf
        if not chosen:
            self.info.config(text="未检测到有效七段读数行，可手动框选。", wraplength=260)
            return

        temporal = (
            "confirm_next"
            if self.confirm.get()
            else ("transient_gate" if self.tgate.get() else "none")
        )
        new_channels = []
        for idx, d in enumerate(chosen, 1):
            bx0, by0, bx1, by1 = [int(round(v)) for v in d["bbox"]]
            bx0, by0 = max(0, bx0), max(0, by0)
            bx1, by1 = min(W, max(bx0 + 18, bx1)), min(H, max(by0 + 10, by1))
            q = fit(bx0, by0, bx1, by1, 3, 0, f"CH{idx}", False, False, W)
            q.update(
                quad=d["quad"],
                left=max(0, bx0 - 20),
                right=min(W, bx1 + 20),
                second=True,
                generation=3 if third else 2,
                track=self.track.get(),
                relocate=self.track.get(),
                confirm=self.confirm.get(),
                temporal=temporal,
            )
            new_channels.append(q)
        self.channels = new_channels
        self.clear()
        self.select(0)
        self.info.config(
            text=f"自动定位到 {len(new_channels)} 行，可核对或手动框选覆盖。",
            wraplength=260,
        )

    def dot(self, e):
        if not self.busy and self.index < len(self.channels):
            if "line" in self.channels[self.index] or "quad" in self.channels[self.index]:
                return
            self.channels[self.index]["dot"] = list(self.xy(e))
            self.clear()
            self.draw()

    def seek(self, v):
        if self.cap is None:
            return
        i = round(float(v))
        if i == self.i:
            return
        self.cap.set(cv.CAP_PROP_POS_FRAMES, i)
        ok, a = self.cap.read()
        if ok:
            self.i, self.frame = i, a
            self.draw()

    def process(self):
        if self.busy:
            self.stop.set()
            return
        if not self.channels:
            return self.info.config(text="请先框选数字")
        try:
            for q in self.channels:
                make_reader(q, self.frame if "quad" in q else self.frame.shape)
        except ValueError as ex:
            return messagebox.showerror("无法提取", str(ex))
        if self.index == len(self.channels):
            self.select(0)
        self.clear()
        self.busy = True
        self.run.config(text="取消提取")
        self.stop = threading.Event()
        self.events = queue.Queue()

        def worker():
            rows = []
            try:
                for row in scan(self.path, copy.deepcopy(self.channels)):
                    if self.stop.is_set():
                        break
                    rows.append(row)
                    if len(rows) % 100 == 0:
                        self.events.put(len(rows))
                self.events.put([] if self.stop.is_set() else rows)
            except Exception as ex:
                self.events.put(ex)

        threading.Thread(target=worker, daemon=True).start()
        self.poll()

    def poll(self):
        while not self.events.empty():
            item = self.events.get()
            if isinstance(item, int):
                self.progress["value"] = 100 * item / self.n
                self.info.config(text=f"已处理 {item} 帧")
                continue
            self.busy = False
            self.run.config(text="开始提取")
            self.select(self.index)
            if isinstance(item, Exception):
                self.clear()
                return messagebox.showerror("提取失败", str(item))
            if not item:
                return self.clear()
            self.rows = item
            self.times = [r[1] for r in item]
            self.progress["value"] = 100
            return self.refresh_readings()
        self.w.after(60, self.poll)

    def refresh_readings(self, *_):
        if not self.rows:
            return
        self.display_rows = (
            list(hold_last(self.rows, len(self.channels))) if self.hold.get() else self.rows
        )
        self.draw()
        self.plot()

    def plot(self):
        c = self.chart
        c.delete("all")
        if not self.display_rows or self.index >= len(self.channels):
            return
        k = 2 + 3 * self.index
        values = [float(r[k]) if r[k] else None for r in self.display_rows]
        held = [r[k + 1].startswith("held:") for r in self.display_rows]
        valid = [v for v in values if v is not None]
        self.info.config(
            text=f"实测 {len(valid)-sum(held)} · 沿用 {sum(held)} · 空缺 {len(values)-len(valid)}"
        )
        if not valid:
            return
        lo, hi = min(valid), max(valid)
        self.dx = max(1, c.winfo_width() - 80) / (self.times[-1] or 1)
        for y, v in [(18, hi), (110, lo)]:
            c.create_text(5, y, text=f"{v:g}", fill="white", anchor="w")
            c.create_line(60, y, c.winfo_width() - 20, y, fill="#355067")
        path = []
        color = mint
        for t, v, carried in zip(self.times, values, held):
            next_color = "#ffac54" if carried else mint
            if path and (v is None or color != next_color):
                c.create_line(*path, *path[-2:], fill=color, width=2)
                path = [] if v is None else path[-2:]
            if v is not None:
                color = next_color
                path.extend([60 + t * self.dx, 110 - 92 * (v - lo) / (hi - lo) if hi != lo else 64])
        if path:
            c.create_line(*path, *path[-2:], fill=color, width=2)
        c.create_text(
            60,
            131,
            text=f"0 — {self.times[-1]:.2f} s     点击查看原帧" + (" · 橙色为沿用值" if any(held) else ""),
            anchor="w",
            fill="white",
        )
        self.cursor()

    def cursor(self):
        c = self.chart
        c.delete("cursor")
        if self.rows and self.i < len(self.rows) and hasattr(self, "dx"):
            x = 60 + self.times[self.i] * self.dx
            c.create_line(x, 8, x, 116, fill="#ffc363", tags="cursor")

    def jump(self, e):
        if self.rows and hasattr(self, "dx"):
            t = (e.x - 60) / self.dx
            j = min(len(self.rows) - 1, bisect.bisect_left(self.times, t))
            if j and t - self.times[j - 1] < self.times[j] - t:
                j -= 1
            self.slider.set(j)

    def export(self):
        if not self.rows:
            return self.info.config(
                text="请先完成提取" if not self.busy else "正在提取"
            )
        p = filedialog.asksaveasfilename(
            defaultextension=".csv",
            initialfile=self.path.stem + ".csv",
            filetypes=[("CSV", "*.csv")],
        )
        if p:
            if Path(p).suffix.lower() != ".csv":
                return messagebox.showerror("导出失败", "请选择 CSV 文件")
            try:
                save_csv(p, self.channels, self.rows, hold=self.hold.get())
            except OSError as ex:
                messagebox.showerror("导出失败", str(ex))


if __name__ == "__main__":
    window = tk.Tk()
    App(window)
    window.mainloop()

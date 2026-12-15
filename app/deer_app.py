"""Deer Finder: desktop demo of the deer + species model.

Pick a folder of camera-trap photos and an output folder, press Start. Each
photo is shown as it is scored (with the detector's box and the verdict), the
progress bar, speed chart and counters update live, and every photo the model
calls "deer" is copied to the output folder. Photos the model is unsure about
can also be copied to an "unsure" subfolder. A results.csv with every photo's
score is written to the output folder.

Pause stops between photos and Resume carries on. Progress is saved to
results.csv after every photo, so after Stop, closing the app or a crash,
pressing Start with the same output folder offers to continue where it left off
(photos already in results.csv are skipped).

Run: python app/deer_app.py   (or the built DeerFinder.exe)
"""

import csv
import os
import queue
import shutil
import sys
import threading
import time
import tkinter as tk
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from PIL import Image, ImageDraw, ImageTk

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deer_core  # noqa: E402

PREVIEW = (560, 340)
THUMB = (160, 100)
COLORS = {"deer": "#2e7d32", "review": "#ef8f00", "other": "#6b6b6b"}
LABELS = {"deer": "DEER", "review": "UNSURE", "other": "NOT DEER"}
BG = "#f4f2ee"
CARD = "#ffffff"
INK = "#1f2a1f"
MUTED = "#6b6b6b"
ACCENT = "#2e7d32"
UNSURE_DIR = "unsure"


def fmt_time(s):
    s = int(s)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def unique_path(folder, name):
    p = folder / name
    k = 1
    while p.exists():
        p = folder / f"{Path(name).stem}_{k}{Path(name).suffix}"
        k += 1
    return p


def preview_image(img, r):
    """Photo fitted to the preview box, with the detector's box and a verdict banner."""
    im = img.copy()
    im.thumbnail(PREVIEW, Image.BILINEAR)
    d = ImageDraw.Draw(im)
    color = COLORS[r.decision]
    if r.box is not None and r.md_conf >= 0.2:
        x, y, w, h = r.box
        W, H = im.size
        d.rectangle([x * W, y * H, (x + w) * W, (y + h) * H], outline=color, width=3)
    return im


def thumb_image(img):
    im = img.copy()
    im.thumbnail(THUMB, Image.BILINEAR)
    canvas = Image.new("RGB", THUMB, "#dddddd")
    canvas.paste(im, ((THUMB[0] - im.width) // 2, (THUMB[1] - im.height) // 2))
    return canvas


LOG_COLUMNS = ["file", "decision", "p_deer", "detector_conf", "copied_to", "seconds"]


def find_photos(src, out, report):
    """Every photo under src (not under out), sorted; calls report(n) now and then.
    Uses os.scandir and plain path strings so 100,000s of files take seconds."""
    out_s = os.path.normcase(os.path.abspath(out)) + os.sep
    found, stack = [], [os.path.abspath(src)]
    while stack:
        d = stack.pop()
        if (os.path.normcase(d) + os.sep).startswith(out_s):
            continue
        try:
            entries = list(os.scandir(d))
        except OSError:
            continue
        for e in entries:
            if e.is_dir(follow_symlinks=False):
                stack.append(e.path)
            elif os.path.splitext(e.name)[1].lower() in deer_core.IMAGE_EXT:
                found.append(e.path)
                if len(found) % 5000 == 0:
                    report(len(found))
    found.sort()
    return [Path(p) for p in found]


def read_log(out):
    """Rows of an earlier run's results.csv (file -> row), or {} if there is none."""
    p = out / "results.csv"
    if not p.exists():
        return {}
    with open(p, newline="", encoding="utf-8") as f:
        return {r["file"]: r for r in csv.DictReader(f) if r.get("file")}


def folder_truth(path, root):
    """True/False if a folder between root and the photo is named like a label
    (DEER vs anything else), None if the photos are not sorted into folders."""
    parts = [p.lower() for p in path.relative_to(root).parts[:-1]]
    return None if not parts else "deer" in parts


class Worker(threading.Thread):
    """Scores the photos and copies the deer; talks to the window through a queue."""

    def __init__(self, model, root_in, out_dir, copy_unsure, done, events, stop, pause):
        super().__init__(daemon=True)
        self.model, self.root_in, self.out = model, root_in, out_dir
        self.copy_unsure, self.done, self.events = copy_unsure, done, events
        self.stop, self.pause = stop, pause

    def run(self):
        out = self.out
        all_files = find_photos(self.root_in, out, lambda n: self.events.put(("scan", n)))
        if self.stop.is_set():
            self.events.put(("done", 0, 0.0, True))
            return
        rel = lambda p: str(p.relative_to(self.root_in))  # noqa: E731
        self.files = [p for p in all_files if rel(p) not in self.done] if self.done else all_files
        self.events.put(("files", len(all_files), len(all_files) - len(self.files)))
        if not all_files:
            self.events.put(("done", 0, 0.0, False))
            return
        out.mkdir(parents=True, exist_ok=True)
        if self.copy_unsure:
            (out / UNSURE_DIR).mkdir(exist_ok=True)
        log_path = out / "results.csv"
        t0 = time.perf_counter()
        paused_for = 0.0
        n_done = 0
        resume = bool(self.done) and log_path.exists()
        with open(log_path, "a" if resume else "w", newline="", encoding="utf-8") as f, \
                ThreadPoolExecutor(2) as pool:
            log = csv.writer(f)
            if not resume:
                log.writerow(LOG_COLUMNS)
            f.flush()
            ahead = deque()
            it = iter(self.files)
            for p in it:  # keep a few photos decoded ahead of the GPU
                ahead.append((p, pool.submit(self.model.load, p)))
                if len(ahead) >= 4:
                    break
            while ahead and not self.stop.is_set():
                if self.pause.is_set():  # wait between photos; paused time is not counted
                    p0 = time.perf_counter()
                    self.events.put(("paused",))
                    while self.pause.is_set() and not self.stop.is_set():
                        time.sleep(0.1)
                    paused_for += time.perf_counter() - p0
                    if self.stop.is_set():
                        break
                    self.events.put(("resumed",))
                path, fut = ahead.popleft()
                nxt = next(it, None)
                if nxt is not None:
                    ahead.append((nxt, pool.submit(self.model.load, nxt)))
                t1 = time.perf_counter()
                try:
                    img, md_img = fut.result()
                    r = self.model.predict_loaded(img, md_img)
                except Exception as e:  # unreadable file: note it and carry on
                    log.writerow([rel(path), "error", "", "", str(e), ""])
                    f.flush()
                    self.events.put(("error", path.name, str(e)))
                    n_done += 1
                    continue
                dest = ""
                if r.decision == "deer":
                    dest = unique_path(out, path.name)
                elif r.decision == "review" and self.copy_unsure:
                    dest = unique_path(out / UNSURE_DIR, path.name)
                if dest:
                    shutil.copy2(path, dest)
                    dest = str(dest.relative_to(out))
                dt = time.perf_counter() - t1
                log.writerow([rel(path), r.decision, f"{r.p_deer:.4f}", f"{r.md_conf:.3f}", dest, f"{dt:.3f}"])
                f.flush()  # every photo is saved, so a later run can continue from here
                n_done += 1
                self.events.put(("photo", path, r, preview_image(img, r),
                                 thumb_image(img) if r.decision == "deer" else None,
                                 n_done, time.perf_counter() - t0 - paused_for))
            for _, fut in ahead:
                fut.cancel()
        self.events.put(("done", n_done, time.perf_counter() - t0 - paused_for, self.stop.is_set()))


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Deer Finder - Snapshot Wisconsin deer + species model")
        self.configure(bg=BG)
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        w, h = min(1180, sw - 40), min(840, sh - 80)
        self.geometry(f"{w}x{h}+{max((sw - w) // 2, 0)}+{max((sh - h) // 3, 0)}")
        self.minsize(min(980, w), min(700, h))
        self.model = None
        self.events = queue.Queue()
        self.stop = threading.Event()
        self.pause = threading.Event()
        self.worker = None
        self.speed_hist = deque(maxlen=400)  # (elapsed s, photos done)
        self.thumbs = []
        self._style()
        self._build()
        self.protocol("WM_DELETE_WINDOW", self._close)
        threading.Thread(target=self._load_model, daemon=True).start()
        self.after(50, self._poll)

    # ---------- layout ----------
    def _style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure(".", background=BG, foreground=INK, font=("Segoe UI", 10))
        s.configure("Card.TFrame", background=CARD)
        s.configure("Card.TLabel", background=CARD)
        s.configure("Title.TLabel", font=("Segoe UI Semibold", 18), background=BG)
        s.configure("Sub.TLabel", foreground=MUTED, background=BG)
        s.configure("Big.TLabel", font=("Segoe UI Semibold", 22), background=CARD)
        s.configure("Small.TLabel", foreground=MUTED, background=CARD, font=("Segoe UI", 9))
        s.configure("Start.TButton", font=("Segoe UI Semibold", 11), padding=(18, 6),
                    background=ACCENT, foreground="white")
        s.map("Start.TButton", background=[("disabled", "#9bb59c"), ("active", "#256628")])
        s.configure("TCheckbutton", background=BG)
        s.configure("green.Horizontal.TProgressbar", troughcolor="#e2dfd8", background=ACCENT,
                    thickness=18)

    def _build(self):
        pad = dict(padx=16)
        head = ttk.Frame(self)
        head.pack(fill="x", pady=(12, 4), **pad)
        ttk.Label(head, text="Deer Finder", style="Title.TLabel").pack(side="left")
        self.status = ttk.Label(head, text="Loading models...", style="Sub.TLabel")
        self.status.pack(side="right")

        form = ttk.Frame(self)
        form.pack(fill="x", pady=4, **pad)
        self.in_var, self.out_var = tk.StringVar(), tk.StringVar()
        for r, (label, var, cmd) in enumerate((("Photos folder", self.in_var, self._pick_in),
                                               ("Output folder (deer)", self.out_var, self._pick_out))):
            ttk.Label(form, text=label, width=20).grid(row=r, column=0, sticky="w", pady=3)
            ttk.Entry(form, textvariable=var).grid(row=r, column=1, sticky="ew", padx=6)
            ttk.Button(form, text="Browse...", command=cmd).grid(row=r, column=2)
        form.columnconfigure(1, weight=1)

        bar = ttk.Frame(self)
        bar.pack(fill="x", pady=(4, 8), **pad)
        self.start_btn = ttk.Button(bar, text="Start", style="Start.TButton", command=self._start,
                                    state="disabled")
        self.start_btn.pack(side="left")
        self.pause_btn = ttk.Button(bar, text="Pause", command=self._pause, state="disabled")
        self.pause_btn.pack(side="left", padx=(8, 0))
        self.stop_btn = ttk.Button(bar, text="Stop", command=self._stop, state="disabled")
        self.stop_btn.pack(side="left", padx=8)
        self.open_btn = ttk.Button(bar, text="Open output folder", command=self._open_out,
                                   state="disabled")
        self.open_btn.pack(side="left")
        self.unsure_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text=f'Also copy unsure photos to "{UNSURE_DIR}" subfolder',
                        variable=self.unsure_var).pack(side="right")

        prog = ttk.Frame(self)
        prog.pack(fill="x", **pad)
        self.progress = ttk.Progressbar(prog, style="green.Horizontal.TProgressbar", maximum=1)
        self.progress.pack(fill="x")
        self.prog_lbl = ttk.Label(prog, text="", style="Sub.TLabel")
        self.prog_lbl.pack(side="left", pady=(2, 6))
        self.truth_lbl = ttk.Label(prog, text="", style="Sub.TLabel")
        self.truth_lbl.pack(side="right", pady=(2, 6))

        mid = ttk.Frame(self)
        mid.pack(fill="x", **pad)
        left = ttk.Frame(mid, style="Card.TFrame", padding=10)
        left.pack(side="left", fill="y")
        ttk.Label(left, text="Now scanning", style="Small.TLabel").pack(anchor="w")
        self.preview = tk.Label(left, bg="#2b2b2b", width=PREVIEW[0], height=PREVIEW[1])
        self.preview.pack()
        self.verdict = tk.Label(left, text=" ", font=("Segoe UI Semibold", 14), fg="white",
                                bg=CARD, anchor="w", padx=10)
        self.verdict.pack(fill="x", pady=(6, 0))

        right = ttk.Frame(mid)
        right.pack(side="left", fill="both", expand=True, padx=(12, 0))
        tiles = ttk.Frame(right)
        tiles.pack(fill="x")
        self.tiles = {}
        for i, (key, title) in enumerate((("speed", "Photos / second"), ("elapsed", "Elapsed"),
                                          ("eta", "Time left"), ("deer", "Deer found"),
                                          ("review", "Unsure"), ("other", "Not deer"))):
            f = ttk.Frame(tiles, style="Card.TFrame", padding=(12, 8))
            f.grid(row=i // 3, column=i % 3, sticky="nsew", padx=4, pady=4)
            ttk.Label(f, text=title, style="Small.TLabel").pack(anchor="w")
            v = ttk.Label(f, text="-", style="Big.TLabel")
            if key in COLORS:
                v.configure(foreground=COLORS[key])
            v.pack(anchor="w")
            self.tiles[key] = v
            tiles.columnconfigure(i % 3, weight=1)
        chart = ttk.Frame(right, style="Card.TFrame", padding=10)
        chart.pack(fill="both", expand=True, padx=4, pady=4)
        ttk.Label(chart, text="Speed over time (photos / second)", style="Small.TLabel").pack(anchor="w")
        self.chart = tk.Canvas(chart, bg=CARD, highlightthickness=0, height=150)
        self.chart.pack(fill="both", expand=True)

        gal = ttk.Frame(self, style="Card.TFrame", padding=10)
        gal.pack(fill="both", expand=True, pady=(8, 12), **pad)
        self.gal_title = ttk.Label(gal, text="Deer found (copied to the output folder)",
                                   style="Small.TLabel")
        self.gal_title.pack(anchor="w")
        self.gal = tk.Canvas(gal, bg=CARD, highlightthickness=0, height=THUMB[1] + 26)
        sb = ttk.Scrollbar(gal, orient="horizontal", command=self.gal.xview)
        self.gal.configure(xscrollcommand=sb.set)
        self.gal.pack(fill="both", expand=True)
        sb.pack(fill="x")

    # ---------- actions ----------
    def _load_model(self):
        try:
            m = deer_core.DeerModel(log=lambda s: self.events.put(("status", s)))
            self.events.put(("ready", m))
        except Exception as e:
            self.events.put(("fatal", f"Could not load the models:\n{e}"))

    def _pick_in(self):
        d = filedialog.askdirectory(title="Folder of photos to scan")
        if d:
            self.in_var.set(os.path.normpath(d))
            if not self.out_var.get():
                self.out_var.set(os.path.normpath(d) + "_deer")

    def _pick_out(self):
        d = filedialog.askdirectory(title="Folder to copy the deer photos into")
        if d:
            self.out_var.set(os.path.normpath(d))

    def _start(self):
        src, out = Path(self.in_var.get().strip()), Path(self.out_var.get().strip())
        if not self.in_var.get().strip() or not src.is_dir():
            return messagebox.showwarning("Deer Finder", "Choose a folder of photos first.")
        if not self.out_var.get().strip():
            return messagebox.showwarning("Deer Finder", "Choose an output folder.")
        if os.path.normcase(os.path.abspath(out)) == os.path.normcase(os.path.abspath(src)):
            return messagebox.showwarning("Deer Finder", "The output folder must differ from the photos folder.")
        done = read_log(out)
        if done:
            ans = messagebox.askyesnocancel(
                "Deer Finder", f"This output folder has an earlier run with {len(done):,} photos done.\n\n"
                "Yes: continue where it left off (skip those photos)\n"
                "No: start over (results.csv is replaced; copied photos stay)\n"
                "Cancel: do nothing")
            if ans is None:
                return
            if not ans:
                done = {}
        elif out.exists() and any(out.iterdir()):
            if not messagebox.askyesno("Deer Finder", f"{out} is not empty. Add the deer photos to it anyway?"):
                return
        self.total = 0
        self.prev = len(done)
        self.counts = {"deer": 0, "review": 0, "other": 0, "error": 0}
        self.truth = {"deer": 0, "calls": 0, "right": 0, "unsure_deer": 0}
        for f, row in done.items():  # earlier run's photos count in the totals
            dec = row.get("decision", "")
            self.counts[dec if dec in self.counts else "error"] += 1
            t = folder_truth(src / f, src)
            if t is not None:
                self._tally(t, dec)
        self.speed_hist.clear()
        self.speed_hist.append((0.0, 0))
        self.gal.delete("all")
        self.thumbs.clear()
        self.progress.configure(maximum=1, value=0)
        for k in ("deer", "review", "other"):
            self.tiles[k].configure(text=f"{self.counts[k]:,}")
        for k in ("speed", "elapsed", "eta"):
            self.tiles[k].configure(text="-")
        self.stop.clear()
        self.pause.clear()
        self.out_dir, self.src = out, src
        self.truth_lbl.configure(text=self._truth_text() if self.truth["calls"] or self.truth["deer"] else "")
        self.worker = Worker(self.model, src, out, self.unsure_var.get(), done, self.events, self.stop, self.pause)
        self.worker.start()
        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.pause_btn.configure(state="disabled", text="Pause")
        self.open_btn.configure(state="normal")
        self.status.configure(text="Finding photos...")
        self.prog_lbl.configure(text="Finding photos...")

    def _pause(self):
        if self.pause.is_set():
            self.pause.clear()
            self.pause_btn.configure(text="Pause")
            self.status.configure(text=f"Scanning {self.total:,} photos on {self.model.gpu_name}")
        else:
            self.pause.set()
            self.pause_btn.configure(text="Resume")
            self.status.configure(text="Pausing after this photo...")

    def _stop(self):
        self.stop.set()
        self.stop_btn.configure(state="disabled")
        self.pause_btn.configure(state="disabled")
        self.status.configure(text="Stopping...")

    def _open_out(self):
        if getattr(self, "out_dir", None) and self.out_dir.exists():
            os.startfile(self.out_dir)

    def _close(self):
        self.stop.set()
        self.destroy()

    # ---------- updates from the worker ----------
    def _poll(self):
        last_photo = None
        try:
            while True:
                ev = self.events.get_nowait()
                kind = ev[0]
                if kind == "photo":
                    last_photo = ev
                    self._count(ev)
                elif kind == "status":
                    self.status.configure(text=ev[1])
                elif kind == "ready":
                    self.model = ev[1]
                    self.status.configure(text=f"Ready ({self.model.gpu_name})")
                    self.start_btn.configure(state="normal")
                elif kind == "fatal":
                    self.status.configure(text="Model loading failed")
                    messagebox.showerror("Deer Finder", ev[1])
                elif kind == "error":
                    self.counts["error"] += 1
                elif kind == "scan":
                    self.prog_lbl.configure(text=f"Finding photos... {ev[1]:,} so far")
                elif kind == "files":
                    self.total, skipped = ev[1], ev[2]
                    self.progress.configure(maximum=max(self.total, 1), value=skipped)
                    self.prog_lbl.configure(text=f"{skipped:,} of {self.total:,}")
                    self.pause_btn.configure(state="normal")
                    self.status.configure(text=f"Scanning {self.total - skipped:,} photos on {self.model.gpu_name}"
                                          + (f" (continuing: {skipped:,} already done)" if skipped else ""))
                elif kind == "paused":
                    self.status.configure(text="Paused. Press Resume to carry on.")
                    self.tiles["speed"].configure(text="paused")
                elif kind == "resumed":
                    self.speed_hist.append(self.speed_hist[-1])
                elif kind == "done":
                    self._done(*ev[1:])
        except queue.Empty:
            pass
        if last_photo is not None:  # draw only the newest photo; cheap when many arrive at once
            self._show(last_photo)
        self.after(40, self._poll)

    def _count(self, ev):
        _, path, r, _, thumb, n, elapsed = ev
        self.counts[r.decision] += 1
        t = folder_truth(path, self.src)
        if t is not None:
            self._tally(t, r.decision)
        self.speed_hist.append((elapsed, n))
        if thumb is not None and r.decision == "deer":
            self._add_thumb(thumb, r)

    def _tally(self, is_deer, decision):
        k = self.truth
        k["deer"] += is_deer
        k["calls"] += decision == "deer"
        k["right"] += decision == "deer" and is_deer
        k["unsure_deer"] += decision == "review" and is_deer

    def _show(self, ev):
        _, path, r, prev, _, n_run, elapsed = ev
        n = self.prev + n_run  # photos done, this run and earlier ones
        self._prev_tk = ImageTk.PhotoImage(prev)
        self.preview.configure(image=self._prev_tk, width=PREVIEW[0], height=PREVIEW[1])
        self.verdict.configure(text=f"{LABELS[r.decision]}   P(deer) {r.p_deer:.0%}    {path.name}",
                               bg=COLORS[r.decision])
        self.progress.configure(value=n)
        self.prog_lbl.configure(text=f"{n:,} of {self.total:,}  ({n / self.total:.0%})")
        for k in ("deer", "review", "other"):
            self.tiles[k].configure(text=f"{self.counts[k]:,}")
        speed = self._speed()
        if not self.pause.is_set():
            self.tiles["speed"].configure(text=f"{speed:.1f}" if speed else "-")
        self.tiles["elapsed"].configure(text=fmt_time(elapsed))
        self.tiles["eta"].configure(text=fmt_time((self.total - n) / speed) if speed else "-")
        self._draw_chart()
        k = self.truth
        if k["deer"] or k["calls"]:
            self.truth_lbl.configure(text=self._truth_text())

    def _truth_text(self):
        k = self.truth
        txt = f"Checked against folder names: {k['right']:,} of {k['calls']:,} deer calls correct"
        if k["deer"]:
            txt += f"; found {k['right']:,} of {k['deer']:,} deer photos (+{k['unsure_deer']:,} in unsure)"
        return txt

    def _speed(self, window=5.0):
        """Photos per second over the last few seconds."""
        h = self.speed_hist
        if len(h) < 2:
            return 0.0
        t_end, n_end = h[-1]
        for t, n in h:
            if t >= t_end - window:
                break
        return (n_end - n) / (t_end - t) if t_end > t else 0.0

    def _draw_chart(self):
        c = self.chart
        c.delete("all")
        W, H = max(c.winfo_width(), 100), max(c.winfo_height(), 60)
        h = list(self.speed_hist)
        if len(h) < 3:
            return
        # photos/s per point, from consecutive samples smoothed over 3 s
        pts = []
        for i, (t, n) in enumerate(h):
            j = i
            while j > 0 and h[j][0] > t - 3:
                j -= 1
            if t > h[j][0]:
                pts.append((t, (n - h[j][1]) / (t - h[j][0])))
        if len(pts) < 2:
            return
        top = max(p for _, p in pts) * 1.2 or 1
        t0, t1 = pts[0][0], max(pts[-1][0], pts[0][0] + 1)
        L, B = 36, 18
        for frac in (0, 0.5, 1):
            y = H - B - frac * (H - B - 6)
            c.create_line(L, y, W - 6, y, fill="#ece9e3")
            c.create_text(L - 6, y, text=f"{top * frac:.0f}" if top >= 4 else f"{top * frac:.1f}",
                          anchor="e", fill=MUTED, font=("Segoe UI", 8))
        xy = []
        for t, p in pts:
            xy += [L + (t - t0) / (t1 - t0) * (W - L - 8), H - B - p / top * (H - B - 6)]
        c.create_line(*xy, fill=ACCENT, width=2, smooth=True)
        c.create_text(L, H - 2, text=f"{fmt_time(t0)}", anchor="sw", fill=MUTED, font=("Segoe UI", 8))
        c.create_text(W - 6, H - 2, text=f"{fmt_time(t1)}", anchor="se", fill=MUTED, font=("Segoe UI", 8))

    def _add_thumb(self, thumb, r):
        tw, th = THUMB
        x = len(self.thumbs) * (tw + 8)
        tkimg = ImageTk.PhotoImage(thumb)
        self.thumbs.append(tkimg)
        self.gal.create_image(x, 0, image=tkimg, anchor="nw")
        self.gal.create_rectangle(x, th, x + tw, th + 22, fill=COLORS[r.decision], width=0)
        self.gal.create_text(x + tw / 2, th + 11, text=f"{LABELS[r.decision]} {r.p_deer:.0%}",
                             fill="white", font=("Segoe UI Semibold", 9))
        self.gal.configure(scrollregion=(0, 0, x + tw, th + 22))
        self.gal.xview_moveto(1.0)
        self.gal_title.configure(text=f"Deer found ({self.counts['deer']:,}) - copied to the output folder")

    def _done(self, n, elapsed, stopped):
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.pause_btn.configure(state="disabled", text="Pause")
        self.pause.clear()
        rate = n / elapsed if elapsed else 0
        c = self.counts
        if not stopped and self.total == 0:
            self.status.configure(text="No photos (.jpg, .png, ...) found in that folder.")
            return
        msg = (f"{'Stopped' if stopped else 'Finished'}: {n:,} photos in {fmt_time(elapsed)} "
               f"({rate:.1f} photos/s). {c['deer']:,} deer copied to the output folder.")
        if stopped:
            msg += " Press Start with the same folders to continue."
        if c["error"]:
            msg += f" {c['error']} files could not be read (see results.csv)."
        self.status.configure(text=msg)
        self.tiles["eta"].configure(text="done" if not stopped else "-")
        self.tiles["speed"].configure(text=f"{rate:.1f}")
        self.tiles["elapsed"].configure(text=fmt_time(elapsed))


def dpi_aware():
    """Sharp text on high-DPI Windows screens."""
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass


def self_test(app, src, out):
    """--selftest SRC OUT: fill in the folders, start, write the final status to
    OUT/selftest.txt and close (used to check the built .exe without clicks)."""
    messagebox.askyesno = lambda *a, **k: True
    app.in_var.set(src)
    app.out_var.set(out)
    state = {"started": False}

    def tick():
        if not state["started"] and app.model is not None:
            app._start()
            state["started"] = True
        elif state["started"] and app.worker and not app.worker.is_alive() and app.events.empty():
            def finish():
                Path(out, "selftest.txt").write_text(
                    app.status.cget("text") + "\n" + app.truth_lbl.cget("text") + "\n", encoding="utf-8")
                app.destroy()
            app.after(600, finish)
            return
        app.after(200, tick)
    app.after(200, tick)


if __name__ == "__main__":
    dpi_aware()
    app = App()
    if len(sys.argv) == 4 and sys.argv[1] == "--selftest":
        self_test(app, sys.argv[2], sys.argv[3])
    app.mainloop()

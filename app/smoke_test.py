"""Drive the window end to end without clicks: pick folders, start, wait, screenshot.

Usage: python app/smoke_test.py SRC OUT [SHOT.png] [--exe-check]
Takes a screenshot mid-run and one at the end (SHOT_mid.png, SHOT_end.png).
"""
import sys
import time
from pathlib import Path

from PIL import ImageGrab

sys.path.insert(0, str(Path(__file__).resolve().parent))
import deer_app  # noqa: E402

src, out = sys.argv[1], sys.argv[2]
shot = Path(sys.argv[3] if len(sys.argv) > 3 else "smoke.png")
deer_app.messagebox.askyesno = lambda *a, **k: True
deer_app.dpi_aware()
app = deer_app.App()
app.in_var.set(src)
app.out_var.set(out)
state = {"started": False, "mid": False, "t": time.time()}


def grab(name):
    app.update()
    x, y = app.winfo_rootx(), app.winfo_rooty()
    ImageGrab.grab((x, y, x + app.winfo_width(), y + app.winfo_height())).save(shot.with_name(shot.stem + name))


def tick():
    if not state["started"] and app.model is not None:
        app._start()
        state["started"] = True
    elif state["started"] and not state["mid"] and app.progress["value"] >= app.total * 0.4:
        grab("_mid.png")
        state["mid"] = True
    elif state["started"] and app.worker is not None and not app.worker.is_alive() and app.events.empty():
        app.after(600, lambda: (grab("_end.png"), print(app.status.cget("text"), "|", app.truth_lbl.cget("text")), app.destroy()))
        return
    app.after(100, tick)


app.after(100, tick)
app.mainloop()

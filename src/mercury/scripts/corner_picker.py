"""Bokeh app: pick the four corner buttons on a queue of stitched images.

Started by run_corner_picker.py (`pick-corners`) as
    bokeh serve corner_picker.py --args <queue.json> <sidecar.yaml>

Each image shows its four corner crops (outer 1/8). Click once per crop to place that
corner; Prev/Next/the dropdown move through the queue. Every click rewrites the sidecar
(see mercury.pipeline.corner_queue), so closing the tab loses nothing and reloading
resumes. Gray markers are the previous image's corners, as a guide only.
"""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from bokeh.events import Tap
from bokeh.io import curdoc
from bokeh.layouts import column, gridplot, row
from bokeh.models import (Button, ColumnDataSource, Div, LinearColorMapper, PreText, Range1d, Select,
                          Slider)
from bokeh.palettes import Greys256
from bokeh.plotting import figure

from mercury.pipeline.corner_queue import (CORNER_NAMES, initial_picks, is_complete, to_point,
                                           write_picks)

FRACTION = 1 / 8  # each crop is this fraction of the image height/width

queue_path, sidecar = Path(sys.argv[1]), Path(sys.argv[2])
queue = json.loads(queue_path.read_text())
picks = initial_picks(queue, sidecar)
state = {"idx": 0, "lo": 0.0, "hi": 1.0}


def corner_slices(height, width):
    """(rows, cols) slices of the four corner crops: UL, UR, BL, BR."""
    h, w = int(height * FRACTION), int(width * FRACTION)
    return [(slice(0, h), slice(0, w)), (slice(0, h), slice(width - w, width)),
            (slice(height - h, height), slice(0, w)), (slice(height - h, height), slice(width - w, width))]


def load_crops(path):
    """Four float32 corner crops and their slices; the full image is not kept."""
    img = np.asarray(Image.open(path))
    slices = corner_slices(*img.shape)
    return [img[s].astype(np.float32) for s in slices], slices


# --------------------------------------------------------------------------- layout
mapper = LinearColorMapper(palette=Greys256, low=0, high=1)
plots, img_sources, pick_sources, ghost_sources = [], [], [], []
for i, name in enumerate(CORNER_NAMES):
    p = figure(title=name, width=700, height=700, tools="tap,pan,wheel_zoom,reset",
               active_scroll="wheel_zoom", x_range=Range1d(0, 1), y_range=Range1d(1, 0))
    src = ColumnDataSource(data=dict(image=[np.zeros((1, 1), np.float32)], x=[0], y=[0], dw=[1], dh=[1]))
    # y axis runs downward (image rows), so array row 0 drawn at y=row0 appears at the top
    p.image(image="image", x="x", y="y", dw="dw", dh="dh", color_mapper=mapper, source=src)
    ghost = ColumnDataSource(data=dict(x=[], y=[]))
    p.scatter("x", "y", size=14, marker="circle", fill_alpha=0, line_color="gray", line_width=2, source=ghost)
    pick = ColumnDataSource(data=dict(x=[], y=[]))
    p.scatter("x", "y", size=14, marker="cross", line_color="red", line_width=3, source=pick)
    plots.append(p)
    img_sources.append(src)
    pick_sources.append(pick)
    ghost_sources.append(ghost)

header = Div(styles={"font-size": "20px"})
select = Select(title="Image", options=[], width=500)
prev_btn = Button(label="◀ Prev", width=100)
next_btn = Button(label="Next ▶", width=100)
clear_btn = Button(label="Clear this image", button_type="warning", width=160)
brightness = Slider(start=0.2, end=10.0, value=1.0, step=0.1, title="Brightness", width=500)
output = PreText(text="", width=1400, styles={"font-size": "14px"})
status = Div(text=f"Saved to <code>{sidecar}</code> after every click.")


def option_label(i):
    it = queue[i]
    mark = "✓" if is_complete(picks[it["label"]]) else "·"
    return f"{mark} {i + 1}/{len(queue)}  {it['label']}"


def refresh_text():
    select.options = [(str(i), option_label(i)) for i in range(len(queue))]
    select.value = str(state["idx"])
    it = queue[state["idx"]]
    n = sum(p is not None for p in picks[it["label"]])
    header.text = (f"<b>{state['idx'] + 1} / {len(queue)}: {it['label']}</b> ({n}/4 corners)"
                   f"<br><span style='font-size:13px'>{it['image']}</span>")
    output.text = write_picks(sidecar, queue, picks)


def apply_brightness():
    lo, hi = state["lo"], state["hi"]
    mapper.low, mapper.high = lo, lo + (hi - lo) / brightness.value


def show_points():
    pts = picks[queue[state["idx"]]["label"]]
    prev = picks[queue[state["idx"] - 1]["label"]] if state["idx"] > 0 else [None] * 4
    for i in range(4):
        pick_sources[i].data = dict(x=[pts[i][0]] if pts[i] else [], y=[pts[i][1]] if pts[i] else [])
        ghost_sources[i].data = dict(x=[prev[i][0]] if prev[i] else [], y=[prev[i][1]] if prev[i] else [])


def show(idx):
    state["idx"] = idx
    crops, slices = load_crops(queue[idx]["image"])
    for i, (crop, (rs, cs)) in enumerate(zip(crops, slices)):
        img_sources[i].data = dict(image=[crop], x=[cs.start], y=[rs.start],
                                   dw=[cs.stop - cs.start], dh=[rs.stop - rs.start])
        p = plots[i]
        p.x_range.start = p.x_range.reset_start = cs.start
        p.x_range.end = p.x_range.reset_end = cs.stop
        p.y_range.start = p.y_range.reset_start = rs.stop
        p.y_range.end = p.y_range.reset_end = rs.start
    sample = np.concatenate([c[::4, ::4].ravel() for c in crops])
    state["lo"], state["hi"] = (float(v) for v in np.percentile(sample, [1, 99.5]))
    if state["hi"] <= state["lo"]:
        state["hi"] = state["lo"] + 1
    apply_brightness()
    show_points()
    refresh_text()


def make_tap(i):
    def on_tap(event):
        picks[queue[state["idx"]]["label"]][i] = to_point(event.x, event.y)
        show_points()
        refresh_text()
    return on_tap


for i, p in enumerate(plots):
    p.on_event(Tap, make_tap(i))


def on_clear():
    picks[queue[state["idx"]]["label"]] = [None] * 4
    show_points()
    refresh_text()


def on_select(attr, old, new):
    if new is not None and int(new) != state["idx"]:
        show(int(new))


prev_btn.on_click(lambda: state["idx"] > 0 and show(state["idx"] - 1))
next_btn.on_click(lambda: state["idx"] < len(queue) - 1 and show(state["idx"] + 1))
clear_btn.on_click(on_clear)
select.on_change("value", on_select)
brightness.on_change("value", lambda attr, old, new: apply_brightness())

# start on the first image that still needs corners
start = next((i for i, it in enumerate(queue) if not is_complete(picks[it["label"]])), 0)
show(start)

controls = row(prev_btn, next_btn, select, clear_btn, brightness)
grid = gridplot([[plots[0], plots[1]], [plots[2], plots[3]]])
curdoc().title = "pick-corners"
curdoc().add_root(column(header, controls, grid, status, output))

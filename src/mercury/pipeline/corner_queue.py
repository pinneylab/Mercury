"""Queue of images for pick-corners, and the YAML it writes.

pick-corners works through a list of (series, device, image) items. The list comes
either from image paths given on the command line, or from a processing.yaml: every
series/device without corners (all of them with include_all), using the reference
image the `corners` stage recorded in processing.resolved.yaml.

Picks are written to a sidecar YAML file that is both the resume state and the thing
to paste from. One flow-style `corners:` line per series, so it can replace the
series' `corners: {}` line in processing.yaml at any indentation:

    button_quant:
      corners: {d1: [[515, 446], [6745, 464], [502, 6764], [6728, 6789]]}
    _incomplete:            # fewer than 4 corners; not pasteable yet
      binding_gef_button/d2: [[512, 450], null, null, null]

Corners are (x, y) = (column, row) in stitched-image px, ordered UL, UR, BL, BR, as
integers (config.validate rejects floats).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import yaml

from mercury.pipeline import config as cfgmod

CORNER_NAMES = ("Top-Left", "Top-Right", "Bottom-Left", "Bottom-Right")  # UL, UR, BL, BR
INCOMPLETE_KEY = "_incomplete"
UNKNOWN_DEVICE = "UNKNOWN_DEVICE"

Point = Optional[List[int]]
Picks = Dict[str, List[Point]]  # label -> 4 points (None = not picked)


class CornerQueueError(ValueError):
    pass


def sidecar_path(config_path) -> Path:
    """processing.yaml -> processing.corners.yaml (next to .agent.yaml / .resolved.yaml)."""
    config_path = Path(config_path)
    return config_path.with_name(config_path.stem + ".corners.yaml")


def to_point(x: float, y: float) -> List[int]:
    """A click in data coordinates -> [x, y] integer stitched-image px."""
    return [int(round(float(x))), int(round(float(y)))]


def device_from_name(path) -> Optional[str]:
    """Device name (d1, d2, ...) from an image file name like ..._d1_aura_cyan_..."""
    m = re.search(r"(?:^|_)(d\d+)_", Path(path).name)
    return m.group(1) if m else None


def _item(group: str, device: str, image, existing=None) -> dict:
    return {"label": f"{group}/{device}", "group": group, "device": device,
            "image": str(image), "existing": existing}


def queue_from_images(paths: Sequence) -> List[dict]:
    """One item per image path, grouped by the image's file stem."""
    items, seen = [], set()
    for p in paths:
        it = _item(Path(p).stem, device_from_name(p) or UNKNOWN_DEVICE, Path(p).resolve())
        if it["label"] in seen:
            raise CornerQueueError(f"image given twice: {p}")
        seen.add(it["label"])
        items.append(it)
    return items


def queue_from_config(config_path, include_all: bool = False) -> List[dict]:
    """Series/devices that still need corners (all with include_all), in config order.

    Images are the ones the `corners` stage chose (processing.resolved.yaml), so that
    stage must have run once since the series was added. Corners already set in
    processing.yaml come along as `existing`, so --all shows and re-emits them.
    """
    from mercury.pipeline.stages import resolve_corners

    config_path = Path(config_path)
    cfg = cfgmod.load_config(config_path)
    rpath = cfgmod.resolved_path(config_path)
    resolved = (yaml.safe_load(rpath.read_text()) or {}) if rpath.exists() else {}
    recorded = resolved.get("series") or {}

    items, unrecorded = [], []
    for s in cfg["series"]:
        for d in cfgmod.series_devices(cfg, s):
            existing, _ = resolve_corners(cfg, s, d)
            if existing is not None and not include_all:
                continue
            image = (((recorded.get(s["name"]) or {}).get("devices") or {}).get(d) or {}).get("image", {}).get("path")
            if not image:
                unrecorded.append(f"{s['name']}/{d}")
                continue
            items.append(_item(s["name"], d, image, existing))
    if unrecorded:
        # Reference images are bgsub images chosen by the corners stage, which needs bgsub.
        stage_status = {k: (v or {}).get("status") for k, v in (resolved.get("stages") or {}).items()}
        todo = [st for st in ("bgsub", "corners") if stage_status.get(st) not in ("pass", "warn", "needs_human")]
        if stage_status.get("bgsub") in ("pass", "warn") and "corners" not in todo:
            todo = ["corners"]  # corners ran, but before these series/devices were added
        steps = " then ".join(f"`mercury-run {st} --config {config_path}`" for st in todo or ["corners"])
        raise CornerQueueError(
            "No reference image recorded yet for " + ", ".join(unrecorded) + ". pick-corners "
            "shows the reference image the corners stage chose from the background-subtracted "
            f"images, so run {steps} first (corners records the images, then stops for the "
            "missing corners).")
    return items


def initial_picks(queue: List[dict], sidecar: Optional[Path] = None) -> Picks:
    """Start from corners already in the config, then anything saved in the sidecar."""
    picks: Picks = {}
    for it in queue:
        ex = it.get("existing")
        picks[it["label"]] = [list(map(int, p)) for p in ex] if ex else [None] * 4
    if sidecar is not None and Path(sidecar).exists():
        for label, pts in load_picks(sidecar).items():
            if label in picks:
                picks[label] = pts
    return picks


def load_picks(sidecar) -> Picks:
    """Read a sidecar written by write_picks back into label -> 4 points."""
    data = yaml.safe_load(Path(sidecar).read_text()) or {}
    picks: Picks = {}
    for group, body in data.items():
        if group == INCOMPLETE_KEY:
            for label, pts in (body or {}).items():
                picks[label] = [list(p) if p else None for p in pts]
            continue
        for d, pts in ((body or {}).get("corners") or {}).items():
            picks[f"{group}/{d}"] = [list(p) for p in pts]
    return picks


def _flow_points(pts) -> str:
    return "[" + ", ".join("null" if p is None else f"[{int(p[0])}, {int(p[1])}]" for p in pts) + "]"


def _key(s: str) -> str:
    """A YAML mapping key, quoted only when it has to be."""
    return s if re.fullmatch(r"[A-Za-z0-9_.\-]+", s) else yaml.safe_dump(s, default_style='"').strip()


def is_complete(pts) -> bool:
    return pts is not None and len(pts) == 4 and all(p is not None for p in pts)


def format_picks(queue: List[dict], picks: Picks) -> str:
    """Sidecar text: one pasteable `corners:` line per group, then incomplete picks."""
    lines = ["# Written by pick-corners. Replace each series' `corners: {}` line in processing.yaml",
             "# with its `corners:` line below (flow style: indentation does not matter).",
             "# Corners are UL, UR, BL, BR as [x, y] stitched-image px."]
    groups: Dict[str, List[dict]] = {}
    for it in queue:
        groups.setdefault(it["group"], []).append(it)
    incomplete = []
    for group, items in groups.items():
        done = [(it["device"], picks.get(it["label"])) for it in items if is_complete(picks.get(it["label"]))]
        incomplete += [it["label"] for it in items
                       if not is_complete(picks.get(it["label"])) and any(picks.get(it["label"]) or [])]
        if done:
            body = ", ".join(f"{_key(d)}: {_flow_points(pts)}" for d, pts in done)
            lines += [f"{_key(group)}:", f"  corners: {{{body}}}"]
    if incomplete:
        lines.append(f"{INCOMPLETE_KEY}:            # fewer than 4 corners; not pasteable yet")
        lines += [f"  {_key(label)}: {_flow_points(picks[label])}" for label in incomplete]
    return "\n".join(lines) + "\n"


def write_picks(sidecar, queue: List[dict], picks: Picks) -> str:
    text = format_picks(queue, picks)
    Path(sidecar).write_text(text)
    return text

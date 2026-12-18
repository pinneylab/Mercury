"""Processing stages.

Each stage takes a record.Run and returns a result dict
    {"stage": str, "status": "pass" | "warn" | "needs_human" | "fail", "summary": {...}}
and records what it did in the resolved file and the log.

No image-derived parameters are estimated here. Stitching uses the user's
rotation/overlaps after a person approves test stitches (teststitch + `mercury-run
approve`); estimating them is the separate, experimental mercury.calibration tool.
Corners are the user's, picked with pick-corners; the corners stage only records them
and asks for any that are missing (refinement/QC code is kept, unused, in
mercury.processing.corners). Stages escalate (status needs_human) rather than guess,
and only consume resolved values, so a resolved file replays without any decisions
being re-made.

Every stage skips itself when its inputs (hashed) are unchanged since its last
successful run, unless redo=True.
"""

from __future__ import annotations

import contextlib
import fnmatch
import os
import pickle
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from mercury.pipeline import config as cfgmod
from mercury.pipeline.record import Run, file_sha256, now, plain

OK = ("pass", "warn")
ORDER = ["preflight", "teststitch", "stitch", "bgsub", "corners", "reference", "map"]


class StageError(RuntimeError):
    """A stage cannot run (missing prerequisite, unsafe overwrite, dirty code...)."""


def result(stage: str, status: str, **summary) -> dict:
    return {"stage": stage, "status": status, "summary": plain(summary)}


# --------------------------------------------------------------------------- helpers
# Progress bars. The library already draws tqdm bars for the slow loops (stitching,
# background subtraction, feature finding, quantification), but captured() sends every
# file descriptor to the log, so they were drawn into the log file: carriage-return
# animations that are useless after the fact and bury the messages worth keeping. The
# bars are therefore routed to the real terminal and labelled with the stage (and series)
# they belong to, while everything else a stage prints still goes to the log.

PROGRESS: Optional[bool] = None   # None = bars when stderr is a terminal; False = never
_LABEL = [""]                     # prefix for the bars currently being drawn


@contextlib.contextmanager
def progress_label(text: str):
    """Label the bars drawn inside this block, e.g. the series being quantified."""
    _LABEL.append(text)
    try:
        yield
    finally:
        _LABEL.pop()


@contextlib.contextmanager
def progress_to(stream, enabled: bool):
    """Draw the library's tqdm bars on `stream`, labelled; or suppress them entirely.

    tqdm resolves its output file at construction, so the stage's redirected sys.stderr
    would otherwise capture it. Patching the default is what lets an unmodified library
    call site draw on the terminal. When bars are off (not a terminal, or --no-progress)
    they are disabled rather than redirected, which keeps the log clean too.
    """
    try:
        from tqdm.std import tqdm as _tqdm   # tqdm.auto is this class outside notebooks
    except ImportError:
        yield
        return
    original = _tqdm.__init__

    def patched(self, *args, **kwargs):
        if not enabled:
            kwargs["disable"] = True
        elif len(args) < 5:                  # 5th positional argument is `file`
            # Only the stream is forced. Notably not dynamic_ncols: it makes tqdm re-read
            # the terminal width, and a terminal reporting 0 columns (under `script`, some
            # CI) then truncates every bar to nothing. tqdm's own default copes with that.
            kwargs.setdefault("file", stream)
            if _LABEL[-1] and len(args) < 2:  # 2nd positional is `desc`
                desc = kwargs.get("desc")
                kwargs["desc"] = f"{_LABEL[-1]}: {desc}" if desc else _LABEL[-1]
        original(self, *args, **kwargs)

    _tqdm.__init__ = patched
    try:
        yield
    finally:
        _tqdm.__init__ = original


@contextlib.contextmanager
def captured(run: Run, stage: str, label: Optional[str] = None):
    """Send library stdout/stderr (incl. worker processes) to <root>/qc/logs/<stage>_<time>.log.

    Progress bars are the exception: they go to the terminal (see progress_to), under
    `label` (default: the stage name).
    """
    logdir = run.root / "qc" / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    path = logdir / f"{stage}_{now().replace(':', '-')}.log"
    sys.stdout.flush()
    sys.stderr.flush()
    saved = os.dup(1), os.dup(2)
    terminal = os.fdopen(os.dup(2), "w")  # dup'd before the redirect: still the real stderr
    enabled = PROGRESS if PROGRESS is not None else terminal.isatty()
    with open(path, "a") as f:
        os.dup2(f.fileno(), 1)
        os.dup2(f.fileno(), 2)
        try:
            with contextlib.redirect_stdout(f), contextlib.redirect_stderr(f), \
                    progress_to(terminal, enabled), progress_label(label or stage):
                yield path
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            terminal.flush()
            terminal.close()
            os.dup2(saved[0], 1)
            os.dup2(saved[1], 2)
            os.close(saved[0])
            os.close(saved[1])


def require(run: Run, *stages: str) -> None:
    for s in stages:
        st = run.stage(s).get("status")
        if st not in OK:
            raise StageError(f"Stage '{s}' has not passed (status: {st or 'not run'}). Run it first.")


def load_imaging_csv(root: Path) -> pd.DataFrame:
    path = Path(root) / "imaging.csv"
    if not path.exists():
        raise StageError(f"{path} not found")
    return pd.read_csv(path)


def load_imaging(run: Run) -> pd.DataFrame:
    return load_imaging_csv(run.root)


def raster_table(imaging: pd.DataFrame) -> pd.DataFrame:
    """One row per raster (image_path_parent) with its acquisition settings."""
    t = imaging.drop_duplicates("image_path_parent").copy()
    t["name"] = t["image_path_parent"].map(lambda p: Path(p).name)
    t["series_dir"] = t["image_path_parent"].map(
        lambda p: Path(p).parts[1] if len(Path(p).parts) > 2 else None
    )
    return t.reset_index(drop=True)


def resolve_raster(rasters: pd.DataFrame, spec: str) -> str:
    """Raster dir (relative to root) for a spec: relative path, dir name, or unique suffix."""
    spec = str(spec).rstrip("/")
    for col in ("image_path_parent", "name"):
        hit = rasters[rasters[col] == spec]
        if len(hit) == 1:
            return hit["image_path_parent"].iloc[0]
    hit = rasters[rasters["image_path_parent"].str.endswith(spec)]
    if len(hit) == 1:
        return hit["image_path_parent"].iloc[0]
    raise StageError(f"Test raster {spec!r} matches {len(hit)} rasters in imaging.csv")


def series_rasters(rasters: pd.DataFrame, identifier: str) -> pd.DataFrame:
    """Rasters belonging to a series identifier (raw_images/<id>/...) or an image identifier (dir name)."""
    return rasters[(rasters["series_dir"] == identifier) | (rasters["name"] == identifier)]


def is_background(name: str, spec) -> bool:
    """background.images is a glob or a list of globs / names, matched on the raster or file name."""
    pats = [spec] if isinstance(spec, str) else list(spec)
    stem = name[:-4] if name.endswith(".tif") else name
    return any(fnmatch.fnmatch(stem, p) or fnmatch.fnmatch(stem + ".tif", p) for p in pats)


def nose_str(values: pd.Series) -> pd.Series:
    """Nosepiece as a string key ('4'), robust to float/NaN columns."""
    return pd.to_numeric(values, errors="coerce").map(lambda v: "" if v != v else str(int(v)))


def ff_mask(rasters: pd.Series, patterns: List[str]) -> pd.Series:
    names = rasters.map(lambda p: Path(p).name)
    return names.map(lambda n: any(fnmatch.fnmatch(n, pat) for pat in patterns))


def build_experiment(run: Run):
    from mercury.processing.experiment import Experiment, Device

    ex = Experiment(run.root)
    for d, dev in run.cfg["devices"].items():
        device = Device(setup=dev["setup"], dname=d, dims=tuple(dev["dims"]))
        pin = Path(dev["pinlist"])
        device.set_pinlist(pinlist_path=pin if pin.is_absolute() else run.root / pin)
        ex.add_device(device)
    return ex


def series_images(run: Run, s: dict) -> pd.DataFrame:
    """Background-subtracted images of a series (DataHandler), restricted to its devices."""
    from mercury.processing.experiment import DataHandler

    with captured(run, "datahandler"):
        dh = DataHandler(run.root)
        frames = []
        for ident in s["identifiers"]:
            try:
                df = dh.get_images([ident])
            except ValueError:  # pd.concat([]) when nothing matched
                df = pd.DataFrame()
            if df.empty:
                raise StageError(f"series {s['name']}: identifier {ident!r} matched no bgsub images")
            frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    return df[df["dname"].isin(cfgmod.series_devices(run.cfg, s))].reset_index(drop=True)


def pick_image(df: pd.DataFrame, ref: Optional[dict], root: Path) -> Tuple[Path, str]:
    """Choose the reference / corner-check image for one device of a series."""
    ref = ref or {"pick": "brightest"}
    pick, by = ref.get("pick", "brightest"), ref.get("by")
    paths = df["image_path"].map(Path)
    if pick == "image":
        want = str(ref["image"])
        for p in paths:
            if str(p) == want or p.stem == Path(want).stem or str(p).endswith(want):
                return p, f"image={want}"
        raise StageError(f"reference.image {want!r} is not among this series' images")
    if pick in ("first", "last"):
        order = df.sort_values(by or "image_path", kind="stable").index
        i = order[0] if pick == "first" else order[-1]
        return paths[i], f"{pick} by {by or 'image_path'}"
    if pick in ("max", "min"):
        if by not in df.columns:
            raise StageError(f"reference.by={by!r} is not a series metadata column ({list(df.columns)})")
        vals = pd.to_numeric(df[by], errors="coerce")
        i = vals.idxmax() if pick == "max" else vals.idxmin()
        return paths[i], f"{pick} {by} = {vals[i]}"
    # brightest: median of a strided subsample
    from skimage import io
    best, best_v = None, -np.inf
    for i, p in paths.items():
        v = float(np.median(io.imread(p)[::8, ::8]))
        if v > best_v:
            best, best_v = i, v
    return paths[best], f"brightest (median {best_v:.1f})"


def guard_overwrite(run: Run, stage: str, target: Path, overwrite: bool) -> None:
    """Refuse to replace outputs this runner didn't make (e.g. a hand-run stitch)."""
    if target.exists() and not run.stage(stage) and not overwrite:
        raise StageError(
            f"{target} exists but was not produced by this runner. "
            f"Re-run with --overwrite to replace it (ask the user first)."
        )


def code_id(run: Run) -> list:
    """Mercury commit + uncommitted-diff fingerprint; part of every stage's input hash."""
    return [run.provenance.get("commit"), run.provenance.get("diff_sha256")]


def unchanged(run: Run, stage: str, key: str, redo: bool) -> bool:
    rec = run.stage(stage)
    return (not redo) and rec.get("status") in OK and rec.get("inputs_sha256") == key


# --------------------------------------------------------------------------- preflight

def preflight(run: Run, **_) -> dict:
    cfg, root = run.cfg, run.root
    errors, warnings = [], []
    if not root.exists():
        errors.append(f"root {root} does not exist")
        return _finish_preflight(run, errors, warnings, {})

    imaging = load_imaging(run)
    rasters = raster_table(imaging)
    info = {"n_rasters": len(rasters), "n_tiles": len(imaging)}

    # tiles present / complete
    incomplete = []
    for parent, g in imaging.groupby("image_path_parent"):
        n_missing = sum(not (root / p).exists() for p in g["image_path"])
        expected = int(g["raster_width"].iloc[0]) * int(g["raster_height"].iloc[0])
        if n_missing or len(g) != expected:
            incomplete.append(f"{parent}: {n_missing} missing, {len(g)}/{expected} tiles listed")
    if incomplete:
        warnings.append({"rasters_incomplete (stitch will skip these)": incomplete})

    listed = set(imaging["image_path"])
    on_disk = [str(p.relative_to(root)) for p in (root / "raw_images").rglob("*.tif")]
    unlisted = sorted(p for p in on_disk if p not in listed)
    if unlisted:
        warnings.append({f"tiles_not_in_imaging_csv ({len(unlisted)})": unlisted[:10]})

    # overlap consistency per objective
    ov = rasters.groupby("nosepiece")["raster_overlap"].unique()
    for nose, vals in ov.items():
        if len(vals) > 1:
            warnings.append(f"nosepiece {nose}: raster_overlap differs across rasters {sorted(vals)}")

    # devices
    dnames = set(imaging["dname"].dropna())
    for d, dev in cfg["devices"].items():
        pin = Path(dev["pinlist"])
        pin = pin if pin.is_absolute() else root / pin
        if not pin.exists():
            errors.append(f"devices.{d}.pinlist {pin} not found")
        if d not in dnames:
            errors.append(f"device {d} not in imaging.csv dname values {sorted(dnames)}")

    # series identifiers
    used = set()
    index_ids = set()
    if (root / "series_index.json").exists():
        import json
        index_ids = {s["identifier"] for s in json.loads((root / "series_index.json").read_text())}
    for s in cfg["series"]:
        for ident in s["identifiers"]:
            hit = series_rasters(rasters, ident)
            if hit.empty:
                errors.append(f"series {s['name']}: identifier {ident!r} matches no raster")
                continue
            if (hit["series_dir"] == ident).any() and ident not in index_ids:
                errors.append(f"series {s['name']}: {ident!r} is a series but not in series_index.json")
            devs = set(cfgmod.series_devices(cfg, s))
            if not set(hit["dname"]) & devs:
                errors.append(f"series {s['name']}: {ident!r} has no images for devices {sorted(devs)}")
            used.update(hit["image_path_parent"])
        if s["reference"] is None and s["features"] != "button":
            warnings.append(f"series {s['name']}: reference is null, so features are found per image (slow)")
    if not (root / "series_index.json").exists():
        errors.append("series_index.json not found (DataHandler needs it)")

    # test rasters
    st = cfg["stitching"]
    if not st["test_rasters"]:
        errors.append("stitching.test_rasters is empty; teststitch needs at least one raster per objective")
    tested_nose = set()
    for spec in st["test_rasters"]:
        try:
            parent = resolve_raster(rasters, spec)
            tested_nose.add(nose_str(rasters.loc[rasters["image_path_parent"] == parent, "nosepiece"]).iloc[0])
        except StageError as e:
            errors.append(str(e))
    used_nose = set(nose_str(rasters.loc[rasters["image_path_parent"].isin(used), "nosepiece"]))
    if used_nose - tested_nose:
        warnings.append(f"no test raster for objective(s) {sorted(used_nose - tested_nose)} used by series")
    rep = calibration_report_path(run)
    if rep is not None and not rep.exists():
        errors.append(f"stitching.calibration_report {rep} not found")

    # background matching (on raster-level settings, as BackgroundSubtractor will see them)
    t = rasters.copy()
    t["apply_ff_correction"] = ff_mask(t["image_path_parent"], st["ff_correction"])
    keys = [k for k in cfg["background"]["settings_to_match"] if k in t.columns]
    missing_keys = [k for k in cfg["background"]["settings_to_match"] if k not in t.columns]
    if missing_keys:
        warnings.append(f"background.settings_to_match columns absent from imaging.csv: {missing_keys}")
    spec = cfg["background"]["images"]
    t["is_bg"] = t["name"].map(lambda n: is_background(n, spec))
    no_bg = []
    for _, g in t.groupby(keys, dropna=False):
        if not g["image_path_parent"].isin(used).any():
            continue
        bgs = sorted(g.loc[g["is_bg"], "name"])
        if not bgs:
            no_bg.append(", ".join(sorted(g.loc[g["image_path_parent"].isin(used), "name"]))[:300])
        elif len(bgs) > 1:
            # BackgroundSubtractor would silently take the first one.
            errors.append(f"ambiguous background: {bgs} match the same settings; "
                          "list the one to use in background.images")
    if no_bg:
        warnings.append({"series rasters with no matching background (subtracted with zeros)": no_bg})
    info["background_rasters"] = int(t["is_bg"].sum())

    # existing outputs from hand runs
    for d, stage in (("stitched_images/stitched_images.csv", "stitch"), ("bgsub_images/bgsub_images.csv", "bgsub")):
        if (root / d).exists() and not run.stage(stage):
            warnings.append(f"{d} exists from a run outside this tool; {stage} will need --overwrite")

    info["series_rasters"] = len(used)
    return _finish_preflight(run, errors, warnings, info)


def _finish_preflight(run, errors, warnings, info) -> dict:
    status = "needs_human" if errors else ("warn" if warnings else "pass")
    run.resolved["preflight"] = plain({"errors": errors, "warnings": warnings, **info})
    run.set_stage("preflight", status)
    if errors:
        run.escalate("preflight", "config", "; ".join(errors)[:500],
                     "Fix processing.yaml or the data folder, then re-run preflight.")
    else:
        run.close_escalations("preflight")
    return result("preflight", status, errors=errors, warnings=warnings, **info)


# --------------------------------------------------------------------------- teststitch

REVIEW_REQUEST = (
    "A person must look at {paths}. Approve if tiles meet cleanly (no doubled, cut or "
    "offset chambers at tile borders) and the device outline is continuous: run "
    "`mercury-run approve --config {config}` in a terminal. Otherwise change "
    "stitching.rotation / stitching.overlap_by_nosepiece / acqui_origin in processing.yaml "
    "and rerun teststitch. (Experimental helper for a first guess: python -m mercury.calibration.)"
)


def teststitch_key(run: Run) -> str:
    """Hash of everything that decides how rasters are stitched, and which test rasters show it.

    An approval holds only for this key: changing any of these (or the Mercury code)
    voids it, and both `approve` and `stitch` refuse until teststitch is rerun.
    """
    st = run.cfg["stitching"]
    return cfgmod.sha256_of({
        "stitching": {k: st[k] for k in ("rotation", "overlap_by_nosepiece", "test_rasters",
                                         "ff_correction", "method")},
        "acqui_origin": run.cfg["acqui_origin"], "code": code_id(run),
    })


def calibration_report_path(run: Run) -> Optional[Path]:
    """stitching.calibration_report resolved against root (None if unset)."""
    rep = run.cfg["stitching"].get("calibration_report")
    if not rep:
        return None
    p = Path(rep).expanduser()
    return p if p.is_absolute() else run.root / p


def prepared_stitcher(run: Run):
    """ImageStitcher for this run, with the config's flat-field selection applied.

    teststitch, stitch and stitchsweep all go through this, so a test or sweep image is
    stitched exactly as the stitch stage would stitch it.
    """
    from mercury.stitching import ImageStitcher

    stitcher = ImageStitcher(run.root)
    rd = stitcher.raster_data
    rd.loc[ff_mask(rd["image_path_parent"].map(str), run.cfg["stitching"]["ff_correction"]),
           "apply_ff_correction"] = True
    return stitcher


def raster_overlap(rasters: pd.DataFrame, parent: str, ov_user: Dict[str, float]) -> Tuple[str, float, str]:
    """(nosepiece, overlap, source) for one raster: the user's overlap, else imaging.csv's."""
    row = rasters.loc[rasters["image_path_parent"] == parent].iloc[0]
    nose = nose_str(pd.Series([row["nosepiece"]])).iloc[0]
    if nose in ov_user:
        return nose, float(ov_user[nose]), "user"
    return nose, float(row["raster_overlap"]), "imaging_csv"


def stitch_candidate(run: Run, stitcher, spec: str, parent: str, rotation: float,
                     overlap: float, outdir: Path, **extra) -> dict:
    """Stitch one raster at one (rotation, overlap) into outdir; record what happened."""
    out = Path(outdir) / f"{Path(parent).name}__rot{rotation:g}_ov{overlap:g}.tif"
    ok, path, err = stitcher.stitch_raster(run.root / parent, rotation, out, overlap=overlap,
                                           acqui_origin=tuple(run.cfg["acqui_origin"]),
                                           method=run.cfg["stitching"]["method"])
    rd = stitcher.raster_data
    ff = bool(rd.loc[rd["image_path_parent"] == run.root / parent, "apply_ff_correction"].iloc[0])
    return {"raster": spec, "path": str(path), "rotation": float(rotation), "overlap": float(overlap),
            "flat_field": ff, "ok": bool(ok), "error": err, **extra}


def teststitch(run: Run, redo: bool = False, **_) -> dict:
    """Stitch the test rasters with the user's settings and wait for a person's approval.

    No parameters are estimated here: rotation and overlaps come from processing.yaml.
    Always ends in needs_human until `mercury-run approve` records the approval.
    """
    require(run, "preflight")
    cfg, st = run.cfg, run.cfg["stitching"]
    key = teststitch_key(run)
    rec = run.stage("teststitch")
    if (not redo and rec.get("inputs_sha256") == key and rec.get("status") in ("pass", "needs_human")
            and all(s["ok"] and Path(s["path"]).exists() for s in rec.get("test_stitches", []))):
        return result("teststitch", rec["status"], cached=True, approved=rec.get("approved"),
                      **run.resolved.get("stitching", {}))

    rotation = float(st["rotation"])
    ov_user = {str(k): float(v) for k, v in (st["overlap_by_nosepiece"] or {}).items()}
    rasters = raster_table(load_imaging(run))
    stitches = []
    with captured(run, "teststitch") as logfile:
        stitcher = prepared_stitcher(run)
        for spec in st["test_rasters"]:
            parent = resolve_raster(rasters, spec)
            nose, ov, src = raster_overlap(rasters, parent, ov_user)
            stitches.append(stitch_candidate(run, stitcher, spec, parent, rotation, ov,
                                             run.root / "qc" / "test_stitches",
                                             nosepiece=nose, overlap_source=src))

    rep = calibration_report_path(run)
    run.resolved["stitching"] = plain({
        "rotation": {"value": rotation, "source": "user"},
        "overlap_by_nosepiece": {n: {"value": v, "source": "user"} for n, v in ov_user.items()},
        "acqui_origin": cfg["acqui_origin"],
        "test_stitches": stitches,
        "calibration_report": {"path": str(rep), "sha256": file_sha256(rep)} if rep else None,
    })
    failed = [s for s in stitches if not s["ok"]]
    if failed:
        run.escalate("teststitch", "review",
                     f"Test stitch failed for {[s['raster'] for s in failed]}: {failed[0]['error']}",
                     f"Check the raster (missing tiles?) or choose other stitching.test_rasters, "
                     f"then rerun teststitch. Library output: {logfile}")
    else:
        run.escalate("teststitch", "review",
                     f"Test stitches written at rotation {rotation:g} "
                     f"({', '.join(f'nosepiece {s['nosepiece']}: overlap {s['overlap']:g}' for s in stitches)}); "
                     "a person must review them before stitching.",
                     REVIEW_REQUEST.format(paths=", ".join(s["path"] for s in stitches), config=run.config_path))
    run.set_stage("teststitch", "needs_human", inputs_sha256=key, test_stitches=stitches,
                  approved=None, log=str(logfile))
    run.log("teststitch", rotation=rotation, overlaps=ov_user, test_stitches=stitches)
    return result("teststitch", "needs_human", rotation=rotation, overlap_by_nosepiece=ov_user,
                  test_stitches=stitches)


def pending_teststitch(run: Run) -> dict:
    """The teststitch record, if its images can be approved now; raises StageError otherwise.

    Refuses if teststitch has not run, any test stitch failed or is missing, or the
    stitching settings / Mercury code changed since the images were made.
    """
    rec = run.stage("teststitch")
    if not rec:
        raise StageError("teststitch has not run; there is nothing to approve.")
    if rec.get("inputs_sha256") != teststitch_key(run):
        raise StageError("Stitching settings or Mercury code changed since these test stitches were made. "
                         "Rerun teststitch and review the new images.")
    stitches = rec.get("test_stitches") or []
    bad = [s["raster"] for s in stitches if not s["ok"] or not Path(s["path"]).exists()]
    if not stitches or bad:
        raise StageError(f"Test stitches missing or failed ({bad or 'none written'}); rerun teststitch.")
    return rec


def approve_teststitch(run: Run, approver: Optional[str] = None) -> dict:
    """Record a person's approval of the current test stitches (`mercury-run approve`)."""
    rec = pending_teststitch(run)
    if rec.get("status") == "pass" and rec.get("approved"):
        return rec["approved"]
    approved = {"at": now(), "by": approver, "images": [s["path"] for s in rec["test_stitches"]]}
    keep = {k: v for k, v in rec.items() if k not in ("status", "finished", "mercury_commit", "mercury_dirty", "approved")}
    run.set_stage("teststitch", "pass", **keep, approved=approved)
    run.close_escalations("teststitch")
    run.log("approve", stage="teststitch", **approved)
    return approved


# --------------------------------------------------------------------------- stitchsweep

SWEEP_MAX_STITCHES = 48


def sweep_axis(spec: Optional[str], name: str) -> Optional[List[float]]:
    """Parse a sweep axis: 'a,b,c' or 'start:stop:step' (stop included). None passes through."""
    if spec is None:
        return None
    text = str(spec).strip()
    try:
        if ":" in text:
            start, stop, step = (float(x) for x in text.split(":"))
            if step <= 0:
                raise ValueError("step must be > 0")
            n = int(round((stop - start) / step))
            values = [round(start + i * step, 10) for i in range(n + 1)]
        else:
            values = [float(x) for x in text.split(",") if x.strip()]
    except ValueError as e:
        raise StageError(f"Cannot parse --{name} {spec!r}: {e}. Use 'a,b,c' or 'start:stop:step'.")
    if not values:
        raise StageError(f"--{name} {spec!r} is empty")
    return values


def stitchsweep(run: Run, rotations: Optional[List[float]] = None, overlaps: Optional[List[float]] = None,
                raster_specs: Optional[List[str]] = None, score: bool = False,
                max_stitches: int = SWEEP_MAX_STITCHES) -> dict:
    """Stitch every (rotation, overlap) combination on each raster, for a person to look at.

    Exploration, not a stage: it writes no stage state and cannot satisfy teststitch's
    approval. Its products are the images under <root>/qc/sweeps/<timestamp>/, an
    index.csv beside them, and the value to put in processing.yaml by hand.

    Defaults: rasters from stitching.test_rasters, rotation from stitching.rotation, and
    each raster's own overlap (overlap_by_nosepiece, else imaging.csv) — so sweeping one
    axis holds the other at what the config already says.

    With score=True, each raster's seams are registered once (rastering.measure_seams does
    not depend on rotation or overlap) and every combination is scored against them, so the
    table ranks the images before you open them. Those residuals come from the same
    experimental seam code as mercury.calibration. The rotation is judged by the along-seam
    residual and the overlap by the across-seam residual (independent drivers); use them to
    order candidates, and decide on the images.
    """
    from mercury.stitching import rastering

    require(run, "preflight")
    st = run.cfg["stitching"]
    ov_user = {str(k): float(v) for k, v in (st["overlap_by_nosepiece"] or {}).items()}
    rasters = raster_table(load_imaging(run))
    specs = list(raster_specs or st["test_rasters"])
    if not specs:
        raise StageError("No rasters to sweep: pass --raster, or set stitching.test_rasters.")
    rots = list(rotations) if rotations else [float(st["rotation"])]

    plan = []
    for spec in specs:
        parent = resolve_raster(rasters, spec)
        nose, ov_default, src = raster_overlap(rasters, parent, ov_user)
        ovs = list(overlaps) if overlaps else [ov_default]
        plan.append({"spec": spec, "parent": parent, "nosepiece": nose, "overlaps": ovs,
                     "overlap_source": "sweep" if overlaps else src})
    total = sum(len(rots) * len(p["overlaps"]) for p in plan)
    if total > max_stitches:
        raise StageError(
            f"{total} stitches ({len(specs)} raster(s) x {len(rots)} rotation(s) x overlaps) "
            f"exceeds --max-stitches {max_stitches}. Narrow the grid or raise the cap; each "
            "stitch writes a full-size TIF.")

    outdir = run.root / "qc" / "sweeps" / now().replace(":", "-")
    outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    with captured(run, "stitchsweep") as logfile:
        stitcher = prepared_stitcher(run)
        for p in plan:
            seams = None
            if score:
                df = stitcher.raster_data[stitcher.raster_data["image_path_parent"] == run.root / p["parent"]]
                row = rasters.loc[rasters["image_path_parent"] == p["parent"]].iloc[0]
                ov0 = float(row["raster_overlap"])
                try:
                    seams = rastering.measure_seams(
                        df["image_path"].to_list(),
                        dims=(int(row["raster_width"]), int(row["raster_height"])),
                        acqui_ori=tuple(run.cfg["acqui_origin"]),
                        overlap0=ov0 if 0.0 < ov0 < 1.0 else 0.1,
                    )
                except Exception as e:  # scoring is a convenience; the images are the point
                    print(f"seam measurement failed for {p['spec']}: {type(e).__name__}: {e}")
            combos = [(rot, ov) for rot in rots for ov in p["overlaps"]]
            for rot, ov in tqdm(combos, desc=Path(p["parent"]).name[:40], unit="stitch"):
                with progress_label(f"stitchsweep rot{rot:g} ov{ov:g}"):
                    rec = stitch_candidate(run, stitcher, p["spec"], p["parent"], rot, ov, outdir,
                                           nosepiece=p["nosepiece"])
                    if seams is not None and len(seams):
                        s = rastering.score_seams(seams, rot, ov)
                        rec.update({"n_inliers": s["n_inliers"],
                                    "along_median_abs": s["along_median_abs"],
                                    "across_median_abs": s["across_median_abs"]})
                    rows.append(rec)

    table = pd.DataFrame(rows)
    index_csv = outdir / "index.csv"
    table.to_csv(index_csv, index=False)

    cols = [c for c in ("raster", "nosepiece", "rotation", "overlap", "along_median_abs",
                        "across_median_abs", "n_inliers", "ok", "path") if c in table]
    scored = "along_median_abs" in table and table["along_median_abs"].notna().any()
    shown = table.sort_values(["along_median_abs", "across_median_abs"]) if scored else table
    print(shown[cols].to_string(index=False, float_format=lambda v: f"{v:g}"))

    failed = [r for r in rows if not r["ok"]]
    best = None
    if scored:
        # The two residuals have independent drivers (see rastering.score_seams): a seam's
        # along-offset is what the rotation gets wrong, its across-offset what the overlap
        # gets wrong. Ranking on one number would let a bad overlap bury a sharp rotation
        # minimum, so each axis is reported from its own column.
        a = table.loc[table["along_median_abs"].idxmin()]
        c = table.loc[table["across_median_abs"].idxmin()]
        best = {"rotation": {"value": float(a["rotation"]), "along_median_abs": float(a["along_median_abs"]),
                             "path": str(a["path"])},
                "overlap": {"value": float(c["overlap"]), "across_median_abs": float(c["across_median_abs"]),
                            "path": str(c["path"])}}
        print(f"\nlowest along-seam residual (rotation): {a['rotation']:g} deg "
              f"({a['along_median_abs']:.2f} px)")
        print(f"lowest across-seam residual (overlap):  {c['overlap']:g} "
              f"({c['across_median_abs']:.2f} px; positive across = gap, overlap set too high)")
        if len(table["overlap"].unique()) == 1 and c["across_median_abs"] > 1.0:
            print("  across stays high at the one overlap swept: sweep --overlaps too.")
    print(f"\n{len(rows) - len(failed)}/{len(rows)} stitched -> {outdir}")
    print("Open the images and pick the one whose tiles meet cleanly, then set it in "
          f"{run.config_path} by hand:\n  stitching:\n    rotation: <value>"
          + (f"\n    overlap_by_nosepiece: {{'{plan[0]['nosepiece']}': <value>}}" if overlaps else "")
          + "\nThen rerun `mercury-run teststitch` and approve. This sweep records nothing: "
            "it cannot stand in for that approval.")

    info = {"outdir": str(outdir), "index": str(index_csv), "n_stitches": len(rows),
            "n_failed": len(failed), "rotations": rots, "rasters": specs, "scored": bool(score),
            "best": best, "log": str(logfile)}
    run.log("stitchsweep", **info, stitches=rows)
    return result("stitchsweep", "warn" if failed else "pass", **info)


# --------------------------------------------------------------------------- stitch / bgsub

def stitch(run: Run, redo: bool = False, overwrite: bool = False, **_) -> dict:
    from mercury.stitching import ImageStitcher

    require(run, "teststitch")
    if run.stage("teststitch").get("inputs_sha256") != teststitch_key(run):
        raise StageError("Stitching settings or Mercury code changed since the test stitches were approved. "
                         "Rerun teststitch and approve the new images.")
    cfg, st = run.cfg, run.cfg["stitching"]
    res = run.resolved["stitching"]
    rotation = res["rotation"]["value"]
    overlaps = {k: v["value"] for k, v in res["overlap_by_nosepiece"].items()}
    key = cfgmod.sha256_of({"rotation": rotation, "overlaps": overlaps, "ff": st["ff_correction"],
                            "method": st["method"], "acqui_origin": cfg["acqui_origin"],
                            "code": code_id(run)})
    if unchanged(run, "stitch", key, redo):
        return result("stitch", run.stage("stitch")["status"], cached=True)
    guard_overwrite(run, "stitch", run.root / "stitched_images" / "stitched_images.csv", overwrite)

    with captured(run, "stitch") as logfile:
        stitcher = ImageStitcher(run.root)
        rd = stitcher.raster_data
        rd.loc[ff_mask(rd["image_path_parent"].map(str), st["ff_correction"]), "apply_ff_correction"] = True
        for nose, ov in overlaps.items():
            rd.loc[nose_str(rd["nosepiece"]) == str(nose), "raster_overlap"] = ov
        stitcher.stitch_images(rotation=rotation, acqui_origin=tuple(cfg["acqui_origin"]),
                               method=st["method"], n_workers=cfg["n_workers"])
    stitched = pd.read_csv(run.root / "stitched_images" / "stitched_images.csv")
    expected = rd["image_path_parent"].nunique()
    status = "pass" if len(stitched) == expected else "warn"
    info = {"n_stitched": len(stitched), "n_rasters": expected, "rotation": rotation,
            "overlap_by_nosepiece": overlaps, "log": str(logfile)}
    run.set_stage("stitch", status, inputs_sha256=key, **info)
    run.log("stitch", **info)
    return result("stitch", status, **info)


def bgsub(run: Run, redo: bool = False, overwrite: bool = False, **_) -> dict:
    from mercury.stitching import BackgroundSubtractor

    require(run, "stitch")
    cfg = run.cfg
    sdir = run.root / "stitched_images"
    backgrounds = sorted(str(p) for p in sdir.rglob("*.tif")
                         if is_background(p.name, cfg["background"]["images"]))
    key = cfgmod.sha256_of({"backgrounds": backgrounds, "settings": cfg["background"]["settings_to_match"],
                            "stitch": run.stage("stitch").get("finished"), "code": code_id(run)})
    if unchanged(run, "bgsub", key, redo):
        return result("bgsub", run.stage("bgsub")["status"], cached=True)
    guard_overwrite(run, "bgsub", run.root / "bgsub_images" / "bgsub_images.csv", overwrite)

    with captured(run, "bgsub") as logfile:
        BackgroundSubtractor(run.root).subtract(
            background_images=backgrounds,
            settings_to_match=cfg["background"]["settings_to_match"],
            n_workers=cfg["n_workers"],
        )
    b = pd.read_csv(run.root / "bgsub_images" / "bgsub_images.csv")
    n_fail = int((~b["success"].astype(bool)).sum())
    no_bg = b.loc[b["background_image"].isna() & b["success"].astype(bool), "image_path"].tolist()
    status = "warn" if (n_fail or no_bg) else "pass"
    info = {"n_images": len(b), "n_failed": n_fail, "n_without_background": len(no_bg),
            "without_background": no_bg[:20], "backgrounds": [Path(p).name for p in backgrounds],
            "log": str(logfile)}
    run.resolved["background"] = plain(info)
    run.set_stage("bgsub", status, inputs_sha256=key, n_images=len(b), n_failed=n_fail)
    run.log("bgsub", **info)
    return result("bgsub", status, **info)


# --------------------------------------------------------------------------- corners

def resolve_corners(cfg: dict, s: dict, d: str) -> Tuple[Optional[list], Optional[str]]:
    """Corners for one series/device from processing.yaml: series override, else device default."""
    if (s.get("corners") or {}).get(d):
        return s["corners"][d], "series_config"
    if cfg["devices"][d].get("corners"):
        return cfg["devices"][d]["corners"], "device_config"
    return None, None


def corners(run: Run, redo: bool = False, **_) -> dict:
    """Record the user's corners for every series/device; nothing is estimated or checked.

    Corners come from processing.yaml (series.<name>.corners.<d>, else devices.<d>.corners),
    in stitched-image pixels. The stage also fixes each series/device's reference image
    (the series' reference rule), so a missing corner set can name the image to pick on.
    """
    require(run, "bgsub")
    cfg = run.cfg
    rows, missing = [], []
    for s in cfg["series"]:
        srec = run.series_record(s["name"])
        dev_recs = srec.setdefault("devices", {})
        images = None
        for d in cfgmod.series_devices(cfg, s):
            item = f"{s['name']}/{d}"
            old = dev_recs.get(d, {})
            img_key = cfgmod.sha256_of({"ref": s["reference"], "bgsub": run.stage("bgsub").get("finished"),
                                        "code": code_id(run)})
            if not redo and old.get("image", {}).get("key") == img_key and Path(old["image"]["path"]).exists():
                image, rule = Path(old["image"]["path"]), old["image"]["rule"]
            else:
                if images is None:
                    images = series_images(run, s)
                dimg = images[images["dname"] == d]
                if dimg.empty:
                    raise StageError(f"series {s['name']}: no images for device {d}")
                image, rule = pick_image(dimg, s["reference"], run.root)
            value, source = resolve_corners(cfg, s, d)
            dev_recs[d] = plain({"image": {"path": str(image), "rule": rule, "key": img_key},
                                 "corners": {"value": value, "source": source}})
            if value is None:
                missing.append(item)
                run.escalate("corners", item, "No corners for this series/device.",
                             f"Run `pick-corners {image}` and set series.{s['name']}.corners.{d} "
                             f"(or devices.{d}.corners for every series) in processing.yaml, then rerun corners. "
                             f"`pick-corners --config {run.config_path}` queues every missing series/device at once.")
            else:
                run.close_escalations("corners", item)
            rows.append({"item": item, "corners": value, "source": source, "image": Path(image).name})
            run.log("corners", item=item, corners=value, source=source, image=str(image))

    status = "needs_human" if missing else "pass"
    run.set_stage("corners", status, missing=missing)
    return result("corners", status, devices=rows)


# --------------------------------------------------------------------------- reference

def _roi_cache_key(run: Run, image: Path, corners_value, s: dict, d: str) -> str:
    stat = Path(image).stat()
    return cfgmod.sha256_of({"image": str(image), "size": stat.st_size, "mtime": stat.st_mtime,
                             "corners": corners_value, "features": s["features"],
                             "coerce": s["coerce_chamber_center"], "dims": run.cfg["devices"][d]["dims"],
                             "code": code_id(run)})


def select_series(cfg: dict, names: Optional[List[str]]) -> List[dict]:
    """Series to run, in config order: all of them, or those named (unknown names are an error)."""
    if not names:
        return list(cfg["series"])
    known = [s["name"] for s in cfg["series"]]
    unknown = [n for n in names if n not in known]
    if unknown:
        raise StageError(f"unknown series {unknown}; series in processing.yaml: {known}")
    return [s for s in cfg["series"] if s["name"] in set(names)]


def _roi_current(run: Run, s: dict, d: str) -> bool:
    """A ROI pickle for this series/device exists and matches its current inputs."""
    drec = run.series_record(s["name"]).get("devices", {}).get(d, {})
    roi = drec.get("roi_cache") or {}
    if not roi.get("path") or not Path(roi["path"]).exists() or not drec.get("image"):
        return False
    return roi.get("key") == _roi_cache_key(run, Path(drec["image"]["path"]), drec["corners"]["value"], s, d)


def reference(run: Run, redo: bool = False, series: Optional[List[str]] = None, **_) -> dict:
    """Find features on each series' reference image and pickle the ROIs (qc/roi_cache/).

    series limits the run to those series; redo re-finds features even when the inputs
    are unchanged, replacing the pickle (the old file's sha256 is logged). The stage
    passes only when every series with a reference has current ROIs; otherwise it warns
    and lists the pending ones.
    """
    from mercury.processing import Processor

    require(run, "corners")
    cfg = run.cfg
    experiment = None
    rows = []
    for s in select_series(cfg, series):
        if s["reference"] is None:
            continue
        srec = run.series_record(s["name"])
        images = None
        for d in cfgmod.series_devices(cfg, s):
            drec = srec["devices"][d]
            image = Path(drec["image"]["path"])
            corner_value = drec["corners"]["value"]
            key = _roi_cache_key(run, image, corner_value, s, d)
            cache = run.root / "qc" / "roi_cache" / f"{s['name']}_{d}_{key[:16]}.pkl"
            if cache.exists() and not redo:
                drec["roi_cache"] = {**(drec.get("roi_cache") or {}), "path": str(cache), "key": key,
                                     "sha256": file_sha256(cache), "reused": True}
                rows.append({"item": f"{s['name']}/{d}", "cached": True})
                continue
            if experiment is None:
                experiment = build_experiment(run)
            if images is None:
                images = series_images(run, s)
            with captured(run, "reference", label=f"reference {s['name']}/{d}"):
                proc = Processor(experiment, image_data=images[images["dname"] == d].copy(), features=s["features"])
                proc.set_corners(d, [tuple(int(v) for v in c) for c in corner_value])
                proc.set_reference(image=image, save_summary_images=True,
                                   coerce_chamber_center=s["coerce_chamber_center"])
                roi_set = proc.reference_rois[d]
            replaced = file_sha256(cache) if cache.exists() else None
            cache.parent.mkdir(parents=True, exist_ok=True)
            with open(cache, "wb") as f:
                pickle.dump(roi_set, f)
            drec["roi_cache"] = {"path": str(cache), "key": key, "sha256": file_sha256(cache),
                                 "reused": False, "found_at": now()}
            rows.append({"item": f"{s['name']}/{d}", "cached": False, "image": image.name,
                         "replaced": replaced is not None})
            run.log("reference", item=f"{s['name']}/{d}", cache=str(cache), image=str(image),
                    sha256=drec["roi_cache"]["sha256"], replaced_sha256=replaced, redo=redo)

    pending = [f"{s['name']}/{d}" for s in cfg["series"] if s["reference"] is not None
               for d in cfgmod.series_devices(cfg, s) if not _roi_current(run, s, d)]
    status = "warn" if pending else "pass"
    run.set_stage("reference", status, pending=pending)
    return result("reference", status, references=rows, pending=pending)


# --------------------------------------------------------------------------- map

def map_(run: Run, redo: bool = False, overwrite: bool = False, series: Optional[List[str]] = None, **_) -> dict:
    """Quantify every image of each series into <root>/<output_dir>/<output>.

    series limits the run to those series. A series is recomputed when its inputs,
    including the sha256 of its ROI pickles, changed since its output was written, so
    re-found features always reach the output.
    """
    from mercury.processing import Processor

    require(run, "corners")
    cfg = run.cfg
    selected = select_series(cfg, series)
    if any(s["reference"] is not None for s in selected):
        require(run, "reference")
    for s in selected:
        if s["reference"] is not None:
            stale = [d for d in cfgmod.series_devices(cfg, s) if not _roi_current(run, s, d)]
            if stale:
                raise StageError(f"series {s['name']}: no current reference features for {stale}; "
                                 f"run `reference --series {s['name']}` first.")
    experiment = build_experiment(run)
    outdir = run.root / cfg["output_dir"]
    rows = []
    for s in selected:
        srec = run.series_record(s["name"])
        devs = cfgmod.series_devices(cfg, s)
        drecs = {d: srec["devices"][d] for d in devs}
        key = cfgmod.sha256_of({"series": {k: v for k, v in s.items()},
                                "corners": {d: r["corners"]["value"] for d, r in drecs.items()},
                                "roi": {d: [(r.get("roi_cache") or {}).get(k) for k in ("key", "sha256")]
                                        for d, r in drecs.items()},
                                "bgsub": run.stage("bgsub").get("finished"),
                                "code": code_id(run)})
        out = outdir / s["output"]
        prev = srec.get("output") or {}
        if (not redo and prev.get("inputs_sha256") == key and out.exists()
                and file_sha256(out) == prev.get("sha256")):
            rows.append({"series": s["name"], "cached": True, "path": str(out)})
            continue
        if out.exists() and file_sha256(out) != prev.get("sha256") and not overwrite:
            raise StageError(f"{out} exists and was not produced by this run record; use --overwrite (ask the user).")

        images = series_images(run, s)
        with captured(run, f"map_{s['name']}", label=f"map {s['name']}") as logfile:
            proc = Processor(experiment, image_data=images.copy(), features=s["features"])
            for d, r in drecs.items():
                proc.set_corners(d, [tuple(int(v) for v in c) for c in r["corners"]["value"]])
            if s["reference"] is not None:
                for d, r in drecs.items():
                    with open(r["roi_cache"]["path"], "rb") as f:
                        proc.reference_rois[d] = pickle.load(f)
                    proc.image_data.loc[proc.image_data["dname"] == d, "reference_image"] = r["image"]["path"]
                data = proc.process(use_reference=True, save_summary_images=s["save_summary_images"])
            else:
                data = proc.process(use_reference=False, save_summary_images=s["save_summary_images"],
                                    coerce_chamber_center=s["coerce_chamber_center"])
        out.parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(out)
        info = {"path": str(out), "n_rows": int(len(data)), "n_images": int(images["image_path"].nunique()),
                "sha256": file_sha256(out), "inputs_sha256": key, "log": str(logfile), "finished": now()}
        srec["output"] = info
        rows.append({"series": s["name"], **{k: info[k] for k in ("path", "n_rows", "n_images")}})
        run.log("map", series=s["name"], **info)
    missing = [x["name"] for x in cfg["series"] if not (run.series_record(x["name"]).get("output") or {}).get("path")]
    status = "warn" if missing else "pass"
    run.set_stage("map", status, pending=missing,
                  outputs=[run.series_record(x["name"])["output"]["path"] for x in cfg["series"] if x["name"] not in missing])
    return result("map", status, outputs=rows, pending=missing)


STAGES: Dict[str, Callable[..., dict]] = {
    "preflight": preflight, "teststitch": teststitch, "stitch": stitch, "bgsub": bgsub,
    "corners": corners, "reference": reference, "map": map_,
}

"""EXPERIMENTAL: estimate stitching rotation and overlap from seam registration.

Not part of the mercury-run pipeline. The pipeline stitches with the rotation and
overlaps written in processing.yaml and asks a person to approve test stitches
(`teststitch` stage). This module only *suggests* values: it never edits
processing.yaml or a run record. Copy values you trust into processing.yaml and check
them with `mercury-run teststitch`.

Model and known limits. Tiles are placed on the canvas by grid index with the
acqui_origin flips (rastering.grid_index), rotated by one angle and cut at one overlap
per objective. Seams between canvas neighbours are registered (rastering.measure_seams)
and compared with that model. Horizontal (H) and vertical (V) seams are checked
separately: a rigid camera/stage geometry gives the same angle for both, so
|theta_H - theta_V| above a tolerance, or one direction without inliers, means the
model does not fit (wrong acqui_origin, a transposed camera, anisotropic overlap...).
Pooled medians hide this because one direction can outnumber the other. Periodic chip
features can still alias a seam by one lattice period; prefer test rasters with
non-repeating features (device edge, manifold, debris).

    python -m mercury.calibration --help
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import yaml

EXPERIMENTAL_WARNING = (
    "mercury.calibration is EXPERIMENTAL: its suggestions can be confidently wrong on some "
    "setups. Check every suggestion with test stitches (mercury-run teststitch) before use."
)


def direction_summary(seams: pd.DataFrame) -> dict:
    """Inlier counts and median seam angles (deg) per direction (H, V)."""
    out = {}
    s = seams[seams["inlier"]] if len(seams) else seams
    for d in ("H", "V"):
        g = s[s["direction"] == d] if len(s) else s
        out[f"n_inliers_{d}"] = int(len(g))
        out[f"theta_{d}"] = float(g["theta_deg"].median()) if len(g) else float("nan")
    out["theta_disagreement"] = abs(out["theta_H"] - out["theta_V"])
    return out


def raster_consistency(dirs: dict, min_inliers_per_direction: int, max_angle_disagreement_deg: float) -> Optional[str]:
    """None if H and V seams agree with one rigid geometry, else the reason they don't."""
    weak = [d for d in ("H", "V") if dirs[f"n_inliers_{d}"] < min_inliers_per_direction]
    if weak:
        return (f"too few inlier seams in direction(s) {weak} "
                f"(H={dirs['n_inliers_H']}, V={dirs['n_inliers_V']}; need {min_inliers_per_direction})")
    if not dirs["theta_disagreement"] <= max_angle_disagreement_deg:
        return (f"H and V seams disagree on rotation: theta_H={dirs['theta_H']:.2f}, "
                f"theta_V={dirs['theta_V']:.2f} deg (tolerance {max_angle_disagreement_deg})")
    return None


def per_direction_pass(score: dict, max_residual_px: float) -> bool:
    """Every direction's median along and across residual within the gate."""
    vals = [score[k] for k in ("along_H", "along_V", "across_H", "across_V")]
    return all(np.isfinite(v) and abs(v) <= max_residual_px for v in vals)


def calibrate_stitching(
    root: Union[str, Path],
    rasters: Iterable[str],
    acqui_origin: Tuple[bool, bool] = (True, False),
    rotation: Optional[float] = None,
    overlap_by_nosepiece: Optional[Dict] = None,
    ff_correction: Iterable[str] = (),
    method: str = "cut",
    max_residual_px: float = 1.0,
    min_inliers: int = 5,
    min_inliers_per_direction: int = 3,
    max_angle_disagreement_deg: float = 0.2,
    n_seams: int = 20,
    outdir: Optional[Union[str, Path]] = None,
    stitch: bool = True,
) -> dict:
    """Suggest a rotation and per-objective overlaps from test rasters; write a report.

    Starting from the guess (rotation, overlap_by_nosepiece; imaging.csv overlap where
    unset), a value is kept if every consistent raster's residuals pass in both
    directions, otherwise re-estimated from the seams. Rasters whose H and V seams
    disagree are excluded and reported; if none are consistent there is no suggestion.

    Args:
        root: Experiment folder with imaging.csv and raw_images/.
        rasters: Raster specs (dir name, path relative to root, or unique suffix).
        acqui_origin: Acquisition-origin flags, as in processing.yaml.
        rotation: Starting rotation guess (deg); None to estimate.
        overlap_by_nosepiece: Starting overlaps, e.g. {4: 0.1}; default imaging.csv.
        ff_correction: Raster dir-name globs that get flat-field correction (test stitches).
        method: Stitching method for the test stitches.
        max_residual_px: Gate on |median residual| per direction, px.
        min_inliers: Fewer inlier seams than this in a raster -> unmeasurable.
        min_inliers_per_direction: Minimum inliers in each of H and V for consistency.
        max_angle_disagreement_deg: Maximum |theta_H - theta_V| for consistency.
        n_seams: Highest-contrast seams registered per raster.
        outdir: Report folder; default <root>/qc/calibration/<timestamp>/.
        stitch: Write test stitches at the suggested (or, without one, guessed) values.

    Returns:
        The report dict (also written to <outdir>/report.yaml). report["suggestion"]
        ["status"] is "pass", "fail" (consistent rasters but residuals over the gate at
        the suggestion), "inconsistent" (no raster fits the model) or "unmeasurable".
    """
    from mercury.pipeline.record import mercury_provenance, plain
    from mercury.pipeline.stages import ff_mask, load_imaging_csv, nose_str, raster_table, resolve_raster
    from mercury.stitching import ImageStitcher, rastering

    root = Path(root).expanduser()
    outdir = Path(outdir) if outdir else root / "qc" / "calibration" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    outdir.mkdir(parents=True, exist_ok=True)
    acqui_origin = tuple(bool(v) for v in acqui_origin)
    ov_guess = {str(k): float(v) for k, v in (overlap_by_nosepiece or {}).items()}
    table = raster_table(load_imaging_csv(root))

    stitcher = ImageStitcher(root)
    rd = stitcher.raster_data
    rd.loc[ff_mask(rd["image_path_parent"].map(str), list(ff_correction)), "apply_ff_correction"] = True

    tests = []
    for spec in rasters:
        parent = resolve_raster(table, spec)
        nose = nose_str(table.loc[table["image_path_parent"] == parent, "nosepiece"]).iloc[0]
        summary, seams = stitcher.check_stitching_params(
            root / parent, rotation=rotation if rotation is not None else 0.0,
            overlap=ov_guess.get(nose), acqui_origin=acqui_origin, n_seams=n_seams,
            max_residual_px=max_residual_px, min_inliers=min_inliers, save_seams=False,
        )
        seams_dir = outdir / "seams"
        seams_dir.mkdir(exist_ok=True)
        seams.to_csv(seams_dir / f"{Path(parent).name}.csv", index=False)
        dirs = direction_summary(seams)
        problem = None
        if summary["status"] == "unmeasurable":
            problem = f"unmeasurable: {summary['n_inliers']} inlier seams (< {min_inliers})"
        else:
            problem = raster_consistency(dirs, min_inliers_per_direction, max_angle_disagreement_deg)
        tests.append({"spec": spec, "parent": parent, "nosepiece": nose, "summary": summary,
                      "directions": dirs, "seams": seams, "problem": problem})

    usable = [t for t in tests if t["problem"] is None]
    measurable = [t for t in tests if t["summary"]["status"] != "unmeasurable"]
    suggestion: dict = {"rotation": None, "overlap_by_nosepiece": {}, "rescored": [],
                        "excluded": {t["spec"]: t["problem"] for t in tests if t["problem"]}}

    if not usable:
        suggestion["status"] = "inconsistent" if measurable else "unmeasurable"
    else:
        # rotation: keep the guess unless any usable raster's along residual fails (either direction)
        at_guess = {t["spec"]: t["summary"] for t in usable}
        rot_ok = rotation is not None and all(
            np.isfinite(s["along_H"]) and np.isfinite(s["along_V"])
            and max(abs(s["along_H"]), abs(s["along_V"])) <= max_residual_px for s in at_guess.values())
        if rot_ok:
            rot = {"value": float(rotation), "source": "guess"}
        else:
            est = float(np.median([t["directions"][f"theta_{d}"] for t in usable for d in ("H", "V")]))
            rot = {"value": round(est, 4), "source": "estimate", "guess": rotation}

        overlaps = {}
        for nose in sorted({t["nosepiece"] for t in usable}):
            group = [t for t in usable if t["nosepiece"] == nose]
            current = group[0]["summary"]["overlap"]
            sc = [rastering.score_seams(t["seams"], rot["value"], current) for t in group]
            if all(np.isfinite(s["across_H"]) and np.isfinite(s["across_V"])
                   and max(abs(s["across_H"]), abs(s["across_V"])) <= max_residual_px for s in sc):
                overlaps[nose] = {"value": current, "source": "guess" if nose in ov_guess else "imaging_csv"}
            else:
                est = float(np.median([rastering.estimate_from_seams(t["seams"], min_inliers)[1] for t in group]))
                overlaps[nose] = {"value": round(est, 5), "source": "estimate", "guess": current}

        rescored = []
        for t in usable:
            sc = rastering.score_seams(t["seams"], rot["value"], overlaps[t["nosepiece"]]["value"])
            rescored.append({"raster": t["spec"], "nosepiece": t["nosepiece"],
                             "pass": per_direction_pass(sc, max_residual_px),
                             **{k: sc[k] for k in ("along_H", "along_V", "across_H", "across_V")}})
        suggestion.update({"rotation": rot, "overlap_by_nosepiece": overlaps, "rescored": rescored})
        suggestion["status"] = "pass" if all(r["pass"] for r in rescored) and not suggestion["excluded"] else "fail"

    # Test stitches at the suggestion, or at the guess when there is none.
    stitches = []
    rot_val = suggestion["rotation"]["value"] if suggestion["rotation"] else rotation
    if stitch and rot_val is not None:
        sdir = outdir / "stitches"
        for t in tests:
            ov_entry = suggestion["overlap_by_nosepiece"].get(t["nosepiece"])
            ov = ov_entry["value"] if ov_entry else t["summary"]["overlap"]
            out = sdir / f"{Path(t['parent']).name}__rot{float(rot_val):g}_ov{float(ov):g}.tif"
            ok, path, err = stitcher.stitch_raster(root / t["parent"], rot_val, out, overlap=ov,
                                                   acqui_origin=acqui_origin, method=method)
            stitches.append({"raster": t["spec"], "path": str(path), "rotation": float(rot_val),
                             "overlap": float(ov), "ok": bool(ok), "error": err})

    report = plain({
        "experimental": True,
        "warning": EXPERIMENTAL_WARNING,
        "created": datetime.now().isoformat(timespec="seconds"),
        "mercury": mercury_provenance(),
        "inputs": {"root": str(root), "rasters": list(t["spec"] for t in tests),
                   "acqui_origin": list(acqui_origin), "rotation_guess": rotation,
                   "overlap_guess": ov_guess or None, "max_residual_px": max_residual_px,
                   "min_inliers": min_inliers, "min_inliers_per_direction": min_inliers_per_direction,
                   "max_angle_disagreement_deg": max_angle_disagreement_deg, "n_seams": n_seams},
        "suggestion": suggestion,
        "rasters": [{"raster": t["spec"], "nosepiece": t["nosepiece"], "problem": t["problem"],
                     **t["directions"],
                     **{k: t["summary"][k] for k in ("n_seams", "n_inliers", "rotation_estimate",
                                                     "overlap_estimate", "overlap", "along_H", "along_V",
                                                     "across_H", "across_V")}}
                    for t in tests],
        "test_stitches": stitches,
        "outdir": str(outdir),
    })
    (outdir / "report.yaml").write_text(yaml.safe_dump(report, sort_keys=False, width=120))
    return report

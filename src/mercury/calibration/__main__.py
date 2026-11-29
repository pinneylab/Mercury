"""EXPERIMENTAL: suggest stitching rotation/overlap for an experiment.

    python -m mercury.calibration --config processing.yaml
    python -m mercury.calibration --root /path/to/scope_data/YYYYMMDD --raster <raster dir> [--raster ...]

With --config, root, acqui_origin, stitching.test_rasters, rotation (as the starting
guess), overlap_by_nosepiece, ff_correction and method come from processing.yaml;
flags override them. The config is read only; nothing is written next to it.

Writes <root>/qc/calibration/<timestamp>/ (or --outdir): report.yaml, seams/*.csv and
stitches/*.tif. The last stdout line is `RESULT <json>` (suggestion status and values).
Exit codes: 0 suggestion passes, 2 anything else (fail / inconsistent / unmeasurable), 1 error.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from mercury.calibration import EXPERIMENTAL_WARNING, calibrate_stitching


def _bool(s: str) -> bool:
    if s.lower() in ("true", "1", "yes"):
        return True
    if s.lower() in ("false", "0", "no"):
        return False
    raise argparse.ArgumentTypeError(f"expected true/false, got {s!r}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m mercury.calibration", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, help="processing.yaml to take defaults from (read only)")
    p.add_argument("--root", type=Path, help="experiment folder (imaging.csv, raw_images/)")
    p.add_argument("--raster", action="append", help="test raster (dir name, relative path or suffix); repeatable")
    p.add_argument("--acqui-origin", nargs=2, type=_bool, metavar=("FLIP_COLS", "FLIP_ROWS"))
    p.add_argument("--rotation", type=float, help="starting rotation guess (deg)")
    p.add_argument("--max-residual-px", type=float, default=1.0)
    p.add_argument("--min-inliers", type=int, default=5)
    p.add_argument("--min-inliers-per-direction", type=int, default=3)
    p.add_argument("--max-angle-disagreement-deg", type=float, default=0.2)
    p.add_argument("--n-seams", type=int, default=20)
    p.add_argument("--outdir", type=Path)
    p.add_argument("--no-stitch", action="store_true", help="skip test stitches")
    args = p.parse_args(argv)

    print(f"WARNING: {EXPERIMENTAL_WARNING}", file=sys.stderr)

    cfg = {}
    if args.config:
        cfg = yaml.safe_load(args.config.read_text()) or {}
    st = cfg.get("stitching") or {}
    root = args.root or cfg.get("root")
    rasters = args.raster or st.get("test_rasters")
    if not root or not rasters:
        p.error("need --root and --raster, or a --config with root and stitching.test_rasters")
    acqui = args.acqui_origin or cfg.get("acqui_origin") or [True, False]
    rotation = args.rotation if args.rotation is not None else st.get("rotation")

    try:
        report = calibrate_stitching(
            root, rasters, acqui_origin=acqui, rotation=rotation,
            overlap_by_nosepiece=st.get("overlap_by_nosepiece") or None,
            ff_correction=st.get("ff_correction") or [], method=st.get("method", "cut"),
            max_residual_px=args.max_residual_px, min_inliers=args.min_inliers,
            min_inliers_per_direction=args.min_inliers_per_direction,
            max_angle_disagreement_deg=args.max_angle_disagreement_deg,
            n_seams=args.n_seams, outdir=args.outdir, stitch=not args.no_stitch,
        )
    except Exception as e:  # report and exit 1
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        print("RESULT " + json.dumps({"status": "error", "error": str(e)}))
        return 1

    sug = report["suggestion"]
    print(yaml.safe_dump({"suggestion": sug, "rasters": report["rasters"]}, sort_keys=False, width=120))
    print(f"report: {report['outdir']}/report.yaml")
    print("RESULT " + json.dumps({"status": sug["status"], "rotation": sug["rotation"],
                                  "overlap_by_nosepiece": sug["overlap_by_nosepiece"],
                                  "report": f"{report['outdir']}/report.yaml"}, default=str))
    return 0 if sug["status"] == "pass" else 2


if __name__ == "__main__":
    sys.exit(main())

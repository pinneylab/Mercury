# Mercury
Duncan Muir
Nicholas Freitas
Jonathan Zhang

Credits: Daniel Mohktari and Scott Longwell
___
![BuildStatus](https://github.com/pinneylab/mercury/actions/workflows/ci.yml/badge.svg)
[![License: MIT](https://img.shields.io/badge/License-MIT-purple.svg)](https://opensource.org/licenses/MIT)
[![Coverage Status](https://coveralls.io/repos/github/pinneylab/mercury/badge.svg?branch=main)](https://coveralls.io/github/pinneylab/mercury?branch=main)

## Overview
This is a *WORK IN PROGRESS* package for processing and analysing various assays from the Mercury/HTBAM/HTMEK platform.

## Installation

### Conda Environment Setup

(Recommended) Create a fresh conda environment with python=3.12 using:

```conda create -n mercury python=3.12```

and activate using:

```conda activate mercury```

#### Install Stable Release via Wheel File
Download the latest wheel file from the [Release Page](https://github.com/pinneylab/mercury/releases)

Then, install the package to your conda environment using:

```pip install /path/to/downloaded/wheel.file```

#### For latest code (Not recommended) clone the repo and install locally

1. Clone this repo from the pinneylab Github
2. Change directory to unzipped package path
    - `$ cd /repo-download-dir`
3. pip install the package in place and make editable
    - `$ pip install -e .`

## Processing and Analyzing Data

Our processing and analysis is done in Jupyter notebooks. To get started, download the [latest release](https://github.com/pinneylab/mercury_notebooks/releases/latest) of our notebooks repo.

Then in your conda environment, start the Jupyter server with the command `jupyter notebook`.

### Command-line processing (`mercury-run`)

`mercury-run` runs the standard pipeline (stitch, background subtract, find features, quantify) from one config file and records every parameter it used, so a run can be repeated and audited. It is built to be run by a person or by an agent.

`mercury-run` is installed with the package (`pip install -e .`; reinstall after pulling if the command is missing). `python -m mercury.pipeline` is equivalent.

#### 1. Write a config

```bash
mercury-run template > processing.yaml
```

Edit it for your experiment: `root` (the `scope_data/YYYYMMDD` folder), the `stitching.rotation` to stitch with (required; used exactly as given), one or more `test_rasters` per objective (rasters with visible, non-repeating features, e.g. the device edge, brightfield or button quant), each device's `dims` and `pinlist`, and the series to quantify. Corners are picked by hand once the images are stitched (see `corners` below). Keep `processing.yaml` with your notebook entry, under git.

#### 2. Run the stages

```bash
mercury-run preflight --config processing.yaml   # check inputs before anything runs
mercury-run all --config processing.yaml         # run every stage in order
mercury-run status --config processing.yaml     # what has run, what is next, open requests
```

`all` stops at the first stage that does not pass. It always stops after `teststitch` the first time: open the test stitches in `<root>/qc/test_stitches/`, and if the tiles meet cleanly, approve them yourself in a terminal, then run `all` again:

```bash
mercury-run approve --config processing.yaml     # interactive: a person confirms the test stitches
```

If they don't line up, change `stitching.rotation` (or `overlap_by_nosepiece` / `acqui_origin`) and rerun `teststitch`. Changing any stitching setting, or the Mercury code, voids an approval. To find the value to change them to, use `stitchsweep` (below).

Stages can also be run one at a time:

| Stage | What it does |
|---|---|
| `preflight` | Checks tiles, `imaging.csv`, pinlists, series identifiers, test rasters, and that each image group has exactly one background. Writes no images. |
| `teststitch` | Stitches the test rasters with your rotation and overlaps into `qc/test_stitches/`, then waits (exit 2) for `mercury-run approve`. Estimates nothing. |
| `stitch` | Stitches every raster with the approved rotation and overlaps. Refuses if the settings changed since approval. |
| `bgsub` | Background-subtracts with the matched backgrounds. |
| `corners` | Records each series' corners from `processing.yaml` (`series.<name>.corners.<device>`, else `devices.<device>.corners`) and its reference image. Estimates and checks nothing. If a series/device has no corners it stops (exit 2) with the `pick-corners` command for that reference image. Pick all missing corners in one session with `pick-corners --config processing.yaml` (Prev/Next through every series/device; `--all` to re-check existing ones). Picks save after every click to `processing.corners.yaml`, with one `corners: {d1: [[x, y], ...]}` line per series to paste over that series' `corners: {}`. |
| `reference` | Finds features on the reference image and caches the ROIs. |
| `map` | Quantifies every image in each series and writes `<root>/processed/<output>`. |

A stage skips itself if its inputs (config, upstream outputs and the Mercury code version) are unchanged. Use `--redo` to recompute anyway.

#### Finding rotation and overlap (`stitchsweep`)

`stitchsweep` stitches a grid of rotations and overlaps so you can see which one is right. It is not a stage: it records nothing, decides nothing, and cannot stand in for `approve`. Use it when the test stitches look jagged and you need a value to put in `processing.yaml`.

```bash
mercury-run stitchsweep --config processing.yaml \
    --rotations=0.8:1.0:0.05 --overlaps 0.085,0.09,0.095 --score
```

Each axis takes `a,b,c` or `start:stop:step` (stop included). A negative rotation needs the `=` form — `--rotations=-6.4:-6.2:0.1` — because argparse reads a bare `-6.4` as a flag. An axis you leave out is held at what the config already says, so `--rotations=...` alone sweeps rotation at your current overlap. By default it sweeps every raster in `stitching.test_rasters`; `--raster SPEC` (repeatable) picks others.

Every combination is stitched to `<root>/qc/sweeps/<timestamp>/<raster>__rot<r>_ov<o>.tif`, with an `index.csv` beside them. **Open the images and pick the one whose tiles meet cleanly** — that is what the sweep is for. Sweeps use the same stitching path as the `stitch` stage (same flat-field selection, same `method`), so a sweep image is what you would get from a full run.

`--score` adds seam residuals to the table, which rank the images before you open them. Each raster's seams are registered once and the whole grid is scored against them, so it costs little. Read the two columns separately:

| Column | Driven by | Read it as |
|---|---|---|
| `along_median_abs` | **rotation** | How far tiles slide along the seam. Minimised at the right rotation. |
| `across_median_abs` | **overlap** | Gap (positive) or double-print (negative) across the seam. Minimised at the right overlap. |

Because the drivers are independent, a grid that is wrong on one axis still finds the other — but a single combined number would let a bad overlap bury a sharp rotation minimum, so there isn't one. The residuals come from the same experimental seam code as `mercury.calibration` and can be fooled by repeating chamber features: use them to order candidates, and decide on the images.

A grid larger than 48 stitches is refused (`--max-stitches` raises the cap); each stitch writes a full-size TIF.

For a first guess without a grid, `python -m mercury.calibration --config processing.yaml` tries to fit rotation and overlap from the seams directly. It is experimental and reports `inconsistent` rather than guessing when the seams disagree, which is common on rasters of repeating features — then sweep.

`reference` and `map` take `--series NAME` (repeatable) to run only some series. To re-find one series' features and replace its saved ROIs, then re-quantify it:

```bash
mercury-run reference --config processing.yaml --series cycling_batch_2 --redo
mercury-run map --config processing.yaml --series cycling_batch_2
```

`map` recomputes any series whose features were re-found, even without `--redo`. While some series are still missing features or outputs, `reference` / `map` report `warn` and list them as `pending`.

#### 3. Read the result

Each command's last line is `RESULT {json}`. Exit codes:

- **0**: pass or warn. Continue.
- **2**: needs a person. The result (and `status`) gives a specific request, e.g. review and approve the test stitches, or pick corners for a device with `pick-corners` and add them to `processing.yaml`. Then re-run the stage.
- **1**: error (missing prerequisite, bad input, refused overwrite, or a code error).

Library output goes to `<root>/qc/logs/`. Test stitches, sweeps and the ROI cache go to `<root>/qc/`.

#### Files written next to `processing.yaml`

| File | Written by | Contents |
|---|---|---|
| `processing.yaml` | you | What to process and the QC gates |
| `processing.agent.yaml` | `mercury-run override` | Allowlisted adjustments, each with a reason |
| `processing.resolved.yaml` | `mercury-run` | The lockfile: every value used and its source, QC results, output SHA-256s, Mercury commit |
| `processing.log.jsonl` | `mercury-run` | Append-only history of stages, decisions, escalations and notes |

Commit all four with the notebook entry. Never edit the last three by hand.

#### Overrides and notes

```bash
mercury-run override --config processing.yaml \
    --key series.nadh.reference.pick --value max --reason "standard curve: use highest concentration"
mercury-run note --config processing.yaml --reason "d3 inlet debris near column 1"
```

Only a few keys can be overridden (test rasters and reference image rules). Stitching settings, corners, features, identifiers and background matching can only be changed in `processing.yaml`.

#### Safeguards

- `--overwrite`: required to replace outputs that this record did not make (e.g. an earlier hand-run stitch).
- `--allow-dirty`: required to run with uncommitted changes in Mercury. It is recorded in the resolved file; use it for testing only.

#### Running with an agent

`.claude/skills/htbam-processing/SKILL.md` tells a Claude Code agent how to run the pipeline: stage order, what it may change on its own, when to stop and ask, and what to report. Copy or symlink that folder into the `.claude/skills/` of the repo you run from (e.g. your notebook repo) or into `~/.claude/skills/`. `settings.example.json` beside it has example permissions that block edits to raw data and the record files.


## Roadmap

### Stitching
Done:
1. Stream tiles: read, rotate, trim, paste into a pre-allocated canvas, and drop tiles (~one tile + one canvas peak for FF-off cut).
2. Parallelize stitching across rasters with a memory-aware process pool (`n_workers` on `ImageStitcher.stitch_images`).
3. In-place pasting during cut-stitch (shared `assemble_cut` kernel; no concat stack).
4. Faster tile rotation via `cv2.warpAffine` (`rastering.rotate_image`).

Down the line:
1. Default source of truth for overlap parameter should come from `imaging.csv`, not auto-calculated. Additionally, overlap should really be considered as a per-image parameter (or at least a shared parameter across images taken with the same settings).
2. Prefetch + aggressive release + memmap/tiled writes.

### Processing

#### Current Implementation
- Stamp: a cropped pixel tile, not a mask. The class implemented in the processing module contains the tile data, the slice (the row and column slice that produced the tile in chip coordinates), the index (grid position on the device), and the identifier.
- Feature finding code identifies buttons and/or chambers within stamps. 

1. Parallelize across stamps for chamber/button finding.

2. RoiSet-based mapping (replace mapto hot path)
   - After feature finding / set_reference, build RoiSet:
       slices, indices, ids,
       chamber/button geometry + blank flags,
       boolean masks [N,H,W] (True = inside ROI, same convention as circularSubsection today)
   - quantify(path|memmap, roi) -> DataFrame
       extract stamps [N,H,W];
       vectorized sum/mean/std; median in a loop over N;
       emit same columns as Chamber/Button.summarize (incl. BG-sub, annulus)
       for failures, NaN rows (same as BlankChamber / BlankButton)
   - render_summary(stamps, roi, metrics=None) -> image
       annotate from geometry (+ optional metric text); stitch; no Chamber/Button
       enable annotation of both chamber / button features if 'all' is passed
   - Processor._process_from_reference:
       single crop → quantify → (if save_summary_images) render → free stamps
       do not keep full ChipImage / mapto on this path
   - Keep ChipImage.mapto / summary_image for now; deprecate later
   - v1: serial over images; image-level pool as follow-up
   - Test: legacy mapto+summarize vs quantify; unity scatter (reuse processing_compare)
   - Prefer `processing/roi.py` to prevent bloating of `chip.py`.
   - Down the line: ensure that RoiSet to quantify to render summary is the standard. No need to do this immediately.

3. Enable saving of summary images during parallelized feature mapping (easy fix in theory).

4. Optimize button finding.
    - Remove unused copy of cicularSubsection; cut deepcopy in button search.
    - Vectorize the course grid search
    - Update 110 to the actual shape (100)

5. Abstract `roi.py` and cleanup deprecated functions in `chip.py`
    - Abstract classes. For each geometry, specify headers and metric calculation functions.
    - Feature finding lives in `chip.py`. Geometry transfer, quantification, and storage live in `roi.py`. `Processor` class orchestrates. 
        - Still some overlap in quantification (i.e. `.summarize()` methods and `roi._quantify_*`), summary image saving, and geometry transfer (i.e. deprecated `mapto`) 
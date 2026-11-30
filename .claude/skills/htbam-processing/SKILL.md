---
name: htbam-processing
description: Run HT-BAM image processing (stitch, background-subtract, feature finding, quantification) for one experiment with the mercury-run CLI, recording every decision. Use when asked to process, re-process, or check processing of a scope_data/YYYYMMDD experiment, or to set up a processing.yaml.
---

# HT-BAM processing with mercury-run

Processing is done only by the `mercury-run` CLI (`mercury.pipeline`). Your job is to
run its stages, read their results, make the small adjustments it allows, and hand
anything else to the user. The CLI writes the record; you never write it by hand.

## Files (all in the notebook entry folder, next to each other)

| File | Who writes it | What it is |
|---|---|---|
| `processing.yaml` | the user | Intent: root, devices, series, QC thresholds. **You never edit it** unless the user explicitly asks in their current message. |
| `processing.agent.yaml` | the CLI, via `override` | Your tier-1 adjustments, each with a reason. Never edit by hand. |
| `processing.resolved.yaml` | the CLI | The lockfile: every parameter actually used, with its source, plus QC. |
| `processing.log.jsonl` | the CLI | Append-only history of stages, decisions, escalations, notes. |

Large outputs go under the experiment root: `qc/` (test stitches, logs, ROI cache),
`stitched_images/`, `bgsub_images/`, `summary_images/`, `processed/` (final CSVs).

## Command

```bash
conda run --no-capture-output -n mercury python -m mercury.pipeline <command> --config <entry>/processing.yaml
```
(`mercury-run <command> ...` is equivalent once the package is reinstalled.)

Commands: `preflight`, `teststitch`, `stitch`, `bgsub`, `corners`, `reference`, `map`,
`all` (in order, stops at the first non-pass), `status`, `approve` (people only, see
below), `override`, `note`, `template`.

The last stdout line is always `RESULT {json}`. Exit code: **0** pass/warn, **2** needs a
human, **1** error. Library output goes to `<root>/qc/logs/`, not the terminal. Read
those logs only when diagnosing a failure.

## Procedure

1. **No config yet?** Run `template` and draft `processing.yaml` with the user. Fill in only
   what is in their notebook, their old `process.ipynb`, or the data folder (imaging.csv,
   series_index.json). Do not invent corners, rotation, or which images are references;
   ask. Corners are picked by the user with `pick-corners` after `bgsub`; leave them out of
   a new config unless the user gives them to you. `stitching.rotation` is required and comes from the user (their notebook or a
   previous experiment on the same setup); never pick one yourself. Test rasters should
   have visible, non-repeating features (device edge, brightfield, button quant), one or
   more per objective (nosepiece).
2. `status` to see where things stand.
3. `preflight`. Fix nothing yourself; relay errors (ambiguous backgrounds, unknown
   identifiers, missing pinlist) to the user.
4. **teststitch always stops for the user.** It writes test stitches to
   `<root>/qc/test_stitches/` and exits 2. Give the user the image paths and the request
   verbatim, then stop. Only a person approves, with `mercury-run approve` in their own
   terminal (it refuses without one). Never run `approve`, never try to get around it, and
   do not judge the images yourself in their place. If the user says the stitches look
   wrong, the fix is their edit to `stitching.rotation` / `overlap_by_nosepiece` /
   `acqui_origin`, followed by `teststitch` again.
5. Run the remaining stages one at a time (or `all`). After each, read the `RESULT` line:
   - **pass**: continue.
   - **warn**: continue, and include the warning in your report.
   - **needs_human** (exit 2): stop. Report the escalation's `reason` and `request`
     verbatim (e.g. "Run `pick-corners <image>` and set ..."). Do not work around it.
   - **fail** (exit 1): read `error`. If it is a prerequisite, input, or overwrite problem,
     tell the user. If it is a code error (traceback), report it; do not patch Mercury.
6. **Before `map`:** proceed on your own only if every earlier stage is `pass` (not `warn`)
   and you made no overrides in this session. Otherwise summarize what was decided (see
   Reporting) and ask the user to approve before running `map`.
7. Finish with the report below.

Stages skip themselves when their inputs (including the Mercury code version) are
unchanged; use `--redo` only to recompute deliberately.

`reference` and `map` accept `--series NAME` (repeatable) to work on some series only.
`reference --series NAME --redo` re-finds features and replaces that series' ROI pickles;
do it only when the user asks, and say so in the report. `map` then recomputes that
series by itself. A `warn` with `pending` series after a `--series` run means the other
series still need the stage; list them in the report rather than treating it as done.

## What you may change (tier 1): only via `override`

```bash
... override --config processing.yaml --key <dotted key> --value '<yaml>' --reason "<why>"
```
Allowed keys (the CLI refuses everything else):
- `stitching.test_rasters`: e.g. when a test raster is "unmeasurable" (too dim).
- `series.<name>.reference` / `.reference.pick` / `.reference.by` / `.reference.image`:
  e.g. `pick: max, by: concentration` for a standard curve, `pick: first, by: time_index`
  for kinetics.

Nothing image-derived is estimated by the pipeline. Corners are the user's: the
`corners` stage only records them and, when a series/device has none, stops with the
`pick-corners` command to relay. Never estimate, nudge or "fix" corners yourself, and do
not judge from summary images that corners are fine in the user's place. Stitching
parameters work the same way: rotation and overlaps are the user's, checked by
eye via teststitch. Do not tune them, and do not suggest values from your own analysis.
`python -m mercury.calibration` is an experimental helper the user may run for a first
guess; run it only if they ask, and present its output as a suggestion to check.

Use `note --reason "<text>"` to log any judgement call that is not an override.

## Needs the user (tier 2): ask, never do

- Changing any QC threshold (`qc.*`). **Never relax a gate to make a stage pass.**
- `features`, `coerce_chamber_center`, `identifiers`, `devices`, background matching,
  excluding images or series: anything that changes which data are reported, or how.
- `--overwrite` (replacing outputs not made by this record, e.g. a hand-run stitch).
- Any stitching setting (`stitching.*`, `acqui_origin`) or corners (`devices.<d>.corners`,
  `series.<name>.corners`). The user edits `processing.yaml` for these.
- `--allow-dirty` (running with uncommitted Mercury changes). Acceptable for a test run
  the user asked for; say so in the report.
- Re-running a stage whose outputs were already used downstream in the notebook.

## Never (tier 3)

- Edit, move, or delete anything in `raw_images/`, `stitched_images/`, `bgsub_images/`
  or `processed/` yourself. Only the CLI writes there.
- Edit `processing.resolved.yaml`, `processing.agent.yaml`, or the log by hand.
- Run `mercury-run approve`, or feed it input (pipes, `script`, pseudo-terminals) to
  get past its terminal check.
- Modify Mercury source during a run. If logic needs to change, stop and propose it as a
  separate Mercury change with tests; the run is redone on the new commit.
- Produce final numbers with ad-hoc scripts. Exploration is fine (scratchpad), but final
  outputs come only from `map`.
- Commit or push unless the user asks.

## Reading the QC

- **teststitch**: no numbers to read; it lists the test stitch images (rotation,
  overlap and its source per objective, flat-field) and waits for the user's approval.
  A failed test stitch (e.g. missing tiles) is reported in the escalation.
- **corners**: lists each series/device's corners, their source (`series_config` or
  `device_config`) and the reference image. `needs_human` means some have none; relay the
  `pick-corners` request.
- **bgsub**: `n_without_background` images were subtracted with zeros, which is worth
  reporting.

## Reporting

End with:
1. Stage table (`status` output).
2. Decisions with sources: rotation and overlap per objective (user, approved when/by whom), corners
   per series/device (value and source), reference images and the rule that chose them.
3. Warnings and any open escalations, with the exact request.
4. Outputs: paths, rows, images, sha256 (from the resolved file).
5. Overrides and notes you made, and whether `--allow-dirty` / `--overwrite` were used.
Point to `processing.resolved.yaml` as the record. Commit only if asked.

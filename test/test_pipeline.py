"""Tests for the mercury-run pipeline: config, agent overrides, preflight, CLI plumbing."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from skimage import io

from mercury.pipeline import cli, config as cfgmod, stages
from mercury.pipeline.record import Run


def _make_experiment(root: Path, two_backgrounds: bool = False, drop_tile: bool = False) -> None:
    """Tiny experiment: one series (2 rasters) + one background raster, 2x2 tiles of 32 px."""
    rows = []
    rasters = [
        ("raw_images/2026-01-01_00-00-00_series_A/img_0", "d1"),
        ("raw_images/2026-01-01_00-00-00_series_A/img_1", "d1"),
        ("raw_images/2026-01-01_00-00-01_d1_bg_background", "d1"),
    ]
    if two_backgrounds:
        rasters.append(("raw_images/2026-01-01_00-00-02_d1_bg_background", "d1"))
    for parent, d in rasters:
        for c in range(2):
            for r in range(2):
                p = f"{parent}/Pos-{c:03d}_{r:03d}.tif"
                rows.append({"image_path": p, "image_path_parent": parent, "setup": "S", "dname": d,
                             "raster_width": 2, "raster_height": 2, "raster_overlap": 0.1,
                             "raster_row_index": r, "raster_col_index": c, "lightsource": "uv",
                             "channel": 5, "exposure": 500, "camera_mode": "dr", "binning": "2x2",
                             "nosepiece": 4, "temp": np.nan, "hum": np.nan})
                if drop_tile and parent.endswith("img_1") and c == 1 and r == 1:
                    continue
                (root / p).parent.mkdir(parents=True, exist_ok=True)
                io.imsave(root / p, np.zeros((32, 32), np.uint16), check_contrast=False)
    pd.DataFrame(rows).to_csv(root / "imaging.csv", index=False)
    (root / "pins.csv").write_text("x\n")
    index = [{"identifier": "2026-01-01_00-00-00_series_A", "item_type": "series", "items": [
        {"identifier": "raw_images/2026-01-01_00-00-00_series_A/img_0", "item_type": "image",
         "metadata": {"concentration": 1.0}},
        {"identifier": "raw_images/2026-01-01_00-00-00_series_A/img_1", "item_type": "image",
         "metadata": {"concentration": 5.0}},
    ]}]
    (root / "series_index.json").write_text(json.dumps(index))


def _write_config(path: Path, root: Path, **extra) -> Path:
    cfg = {
        "version": 1, "root": str(root),
        "stitching": {"rotation": 0.9, "test_rasters": ["img_1"]},
        "devices": {"d1": {"setup": "s2", "dims": [4, 5], "pinlist": "pins.csv",
                           "corners": [[1, 2], [30, 2], [1, 40], [30, 40]]}},
        "series": [{"name": "nadh", "identifiers": ["2026-01-01_00-00-00_series_A"],
                    "features": "chamber", "reference": {"pick": "max", "by": "concentration"},
                    "output": "nadh.csv"}],
    }
    for k, v in extra.items():
        cfg[k] = v
    path.write_text(yaml.safe_dump(cfg))
    return path


# --------------------------------------------------------------------------- config

def test_config_defaults_and_validation(tmp_path):
    p = _write_config(tmp_path / "processing.yaml", tmp_path)
    cfg = cfgmod.load_config(p)
    assert cfg["stitching"]["method"] == "cut" and "qc" not in cfg
    assert cfg["series"][0]["coerce_chamber_center"] is False

    bad = yaml.safe_load(p.read_text())
    bad["series"][0]["features"] = "everything"
    bad["series"][0]["reference"] = {"pick": "max"}  # max needs `by`
    bad["devices"]["d1"]["corners"] = [[1, 2]]
    p.write_text(yaml.safe_dump(bad))
    with pytest.raises(cfgmod.ConfigError) as e:
        cfgmod.load_config(p)
    msg = str(e.value)
    assert "features" in msg and "needs reference.by" in msg and "corners" in msg


def test_agent_overrides_are_allowlisted_and_reasoned(tmp_path):
    p = _write_config(tmp_path / "processing.yaml", tmp_path)
    entry = cfgmod.add_override(p, "series.nadh.reference.pick", "brightest", "max picks a saturated image")
    assert entry["reason"]
    assert cfgmod.load_config(p)["series"][0]["reference"]["pick"] == "brightest"
    # user file untouched
    assert yaml.safe_load(p.read_text())["series"][0]["reference"]["pick"] == "max"

    for key in ("qc.corner_max_shift_px", "series.nadh.features", "series.nadh.coerce_chamber_center",
                "series.nadh.identifiers", "background.images", "stitching.rotation"):
        with pytest.raises(cfgmod.ConfigError):
            cfgmod.add_override(p, key, 99, "trying")
    # corners are the user's (picked with pick-corners), never the agent's
    for key in ("devices.d1.corners", "series.nadh.corners.d1"):
        with pytest.raises(cfgmod.ConfigError, match="may not override"):
            cfgmod.add_override(p, key, [[1, 2], [3, 4], [5, 6], [7, 8]], "user said so")
    with pytest.raises(cfgmod.ConfigError):
        cfgmod.add_override(p, "series.nadh.reference.pick", "first", "  ")
    # overrides must still produce a valid config
    with pytest.raises(cfgmod.ConfigError):
        cfgmod.add_override(p, "series.nadh.reference.pick", "bogus", "bad value")


# --------------------------------------------------------------------------- helpers

def test_pick_image_rules(tmp_path):
    paths = []
    for i, val in enumerate([10, 50, 30]):
        f = tmp_path / f"img_{i}.tif"
        io.imsave(f, np.full((64, 64), val, np.uint16), check_contrast=False)
        paths.append(f)
    df = pd.DataFrame({"image_path": paths, "concentration": [1.0, 2.0, 8.0], "time_index": [2, 0, 1]})
    assert stages.pick_image(df, {"pick": "max", "by": "concentration"}, tmp_path)[0] == paths[2]
    assert stages.pick_image(df, {"pick": "first", "by": "time_index"}, tmp_path)[0] == paths[1]
    assert stages.pick_image(df, {"pick": "brightest"}, tmp_path)[0] == paths[1]
    assert stages.pick_image(df, {"pick": "image", "image": "img_0"}, tmp_path)[0] == paths[0]
    with pytest.raises(stages.StageError):
        stages.pick_image(df, {"pick": "max", "by": "nope"}, tmp_path)


def test_is_background():
    assert stages.is_background("x_nadh_background.tif", "*background*")
    assert stages.is_background("x_nadh_background", ["a", "x_nadh_background"])
    assert not stages.is_background("x_signal", "*background*")


# --------------------------------------------------------------------------- preflight

def test_preflight_passes_on_consistent_experiment(tmp_path):
    root = tmp_path / "exp"
    root.mkdir()
    _make_experiment(root)
    run = Run(_write_config(tmp_path / "processing.yaml", root))
    res = stages.preflight(run)
    assert res["status"] == "pass", res
    run.save()
    resolved = yaml.safe_load(run.resolved_path.read_text())
    assert resolved["stages"]["preflight"]["status"] == "pass"
    assert "mercury" in resolved["meta"]


def test_preflight_flags_ambiguous_background_and_missing_tiles(tmp_path):
    root = tmp_path / "exp"
    root.mkdir()
    _make_experiment(root, two_backgrounds=True, drop_tile=True)
    run = Run(_write_config(tmp_path / "processing.yaml", root))
    res = stages.preflight(run)
    assert res["status"] == "needs_human"
    assert any("ambiguous background" in e for e in res["summary"]["errors"])
    assert any("rasters_incomplete" in str(w) for w in res["summary"]["warnings"])
    assert run.resolved["escalations"][-1]["stage"] == "preflight"


def test_preflight_rejects_unknown_identifier_and_test_raster(tmp_path):
    root = tmp_path / "exp"
    root.mkdir()
    _make_experiment(root)
    p = _write_config(tmp_path / "processing.yaml", root,
                      stitching={"rotation": 0.9, "test_rasters": ["does_not_exist"]})
    cfg = yaml.safe_load(p.read_text())
    cfg["series"][0]["identifiers"] = ["nope"]
    p.write_text(yaml.safe_dump(cfg))
    res = stages.preflight(Run(p))
    errs = " ".join(res["summary"]["errors"])
    assert "nope" in errs and "does_not_exist" in errs


# --------------------------------------------------------------------------- CLI

def test_cli_preflight_status_and_refused_override(tmp_path, capsys):
    root = tmp_path / "exp"
    root.mkdir()
    _make_experiment(root)
    p = _write_config(tmp_path / "processing.yaml", root)

    assert cli.main(["preflight", "--config", str(p)]) == 0
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert last.startswith("RESULT ") and json.loads(last[7:])["status"] == "pass"

    assert cli.main(["override", "--config", str(p), "--key", "qc.corner_max_shift_px",
                     "--value", "50", "--reason", "make it pass"]) == 2
    assert "refused" in capsys.readouterr().out

    assert cli.main(["status", "--config", str(p)]) == 0
    status = json.loads(capsys.readouterr().out.strip().splitlines()[-1][7:])
    assert status["stages"]["preflight"] == "pass" and status["next"] == "teststitch"

    log = [json.loads(l) for l in (tmp_path / "processing.log.jsonl").read_text().splitlines()]
    assert {"stage_start", "stage_end"} <= {e["event"] for e in log}


def test_stage_requires_previous_stage(tmp_path):
    root = tmp_path / "exp"
    root.mkdir()
    _make_experiment(root)
    run = Run(_write_config(tmp_path / "processing.yaml", root))
    with pytest.raises(stages.StageError):
        stages.stitch(run)


# --------------------------------------------------------------------------- teststitch / approve

TILE, OV_PX, THETA = 256, 24, 0.9  # cut pitch at overlap 0.1 is 256 - 2*int(12.8) = 232 = TILE - OV_PX
TEST_RASTER = "2026-01-01_00-00-03_d1_test_raster"


def _add_textured_raster(root: Path, tmp: Path, name: str = TEST_RASTER, dims=(3, 3)) -> str:
    """Append a textured 3x3 raster (camera rotated by THETA, 10% overlap) to imaging.csv."""
    from test_stitching_seams import _make_raster

    tmp.mkdir()
    refs = _make_raster(tmp, dims, (True, False), TILE, OV_PX, THETA)
    parent = f"raw_images/{name}"
    (root / parent).mkdir(parents=True)
    rows = []
    for i, ref in enumerate(refs):
        # raster_data sorts tiles by (col, row); keep that order equal to the tile index
        c, r = divmod(i, dims[1])
        p = f"{parent}/Pos-{c:03d}_{r:03d}.tif"
        Path(ref).rename(root / p)
        rows.append({"image_path": p, "image_path_parent": parent, "setup": "S", "dname": "d1",
                     "raster_width": dims[0], "raster_height": dims[1], "raster_overlap": 0.1,
                     "raster_row_index": r, "raster_col_index": c, "lightsource": "uv",
                     "channel": 5, "exposure": 500, "camera_mode": "dr", "binning": "2x2",
                     "nosepiece": 4, "temp": np.nan, "hum": np.nan})
    imaging = pd.concat([pd.read_csv(root / "imaging.csv"), pd.DataFrame(rows)], ignore_index=True)
    imaging.to_csv(root / "imaging.csv", index=False)
    return name


def _textured_experiment(tmp_path, monkeypatch, rotation=THETA):
    """Experiment with the textured test raster; returns the config path."""
    import mercury.stitching as stitching

    monkeypatch.setattr(stitching, "TILE_SIZE", TILE)
    root = tmp_path / "exp"
    root.mkdir()
    _make_experiment(root)
    _add_textured_raster(root, tmp_path / "tiles")
    return _write_config(tmp_path / "processing.yaml", root,
                         stitching={"rotation": rotation, "test_rasters": [TEST_RASTER]})


def _teststitch(cfg_path):
    run = Run(cfg_path)
    assert stages.preflight(run)["status"] in stages.OK
    return run, stages.teststitch(run)


def _set_rotation(cfg_path, rotation):
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["stitching"]["rotation"] = rotation
    cfg_path.write_text(yaml.safe_dump(cfg))


def _fake_stitch_images(monkeypatch):
    """Replace full-experiment stitching with a stub that writes stitched_images.csv."""
    import mercury.stitching as stitching

    def fake(self, **kw):
        out = self.root_path / "stitched_images"
        out.mkdir(exist_ok=True)
        n = self.raster_data["image_path_parent"].nunique()
        pd.DataFrame({"image_path": range(n)}).to_csv(out / "stitched_images.csv", index=False)
        fake.kwargs = kw

    monkeypatch.setattr(stitching.ImageStitcher, "stitch_images", fake)
    return fake


def test_rotation_is_required(tmp_path):
    p = _write_config(tmp_path / "processing.yaml", tmp_path,
                      stitching={"rotation": None, "test_rasters": ["img_1"]})
    with pytest.raises(cfgmod.ConfigError, match="stitching.rotation is required"):
        cfgmod.load_config(p)


def test_teststitch_writes_images_and_waits_for_approval(tmp_path, monkeypatch):
    run, res = _teststitch(_textured_experiment(tmp_path, monkeypatch))
    assert res["status"] == "needs_human"
    (s,) = res["summary"]["test_stitches"]
    assert s["ok"] and s["rotation"] == THETA and s["overlap"] == 0.1
    assert s["overlap_source"] == "imaging_csv" and s["flat_field"] is False
    path = Path(s["path"])
    assert path.parent == run.root / "qc" / "test_stitches" and path.exists()
    assert io.imread(path).shape == (3 * (TILE - OV_PX), 3 * (TILE - OV_PX))
    esc = [e for e in run.resolved["escalations"] if not e["resolved"]]
    assert esc and esc[-1]["stage"] == "teststitch" and "mercury-run approve" in esc[-1]["request"]
    assert run.resolved["stitching"]["rotation"] == {"value": THETA, "source": "user"}
    with pytest.raises(stages.StageError, match="teststitch"):
        stages.stitch(run)


def test_approve_unlocks_stitch_with_user_settings(tmp_path, monkeypatch):
    run, _ = _teststitch(_textured_experiment(tmp_path, monkeypatch))
    approved = stages.approve_teststitch(run, approver="tester")
    assert approved["by"] == "tester" and len(approved["images"]) == 1
    assert run.stage("teststitch")["status"] == "pass"
    assert not [e for e in run.resolved["escalations"] if not e["resolved"]]
    assert stages.approve_teststitch(run) == approved  # idempotent

    fake = _fake_stitch_images(monkeypatch)
    res = stages.stitch(run)
    assert res["status"] == "pass" and fake.kwargs["rotation"] == THETA


def test_settings_change_voids_approval(tmp_path, monkeypatch):
    cfg_path = _textured_experiment(tmp_path, monkeypatch)
    run, first = _teststitch(cfg_path)
    stages.approve_teststitch(run)
    run.save()

    _set_rotation(cfg_path, 1.0)
    run = Run(cfg_path)
    with pytest.raises(stages.StageError, match="changed"):
        stages.approve_teststitch(run)
    _fake_stitch_images(monkeypatch)
    with pytest.raises(stages.StageError, match="changed"):
        stages.stitch(run)

    res = stages.teststitch(run)
    assert res["status"] == "needs_human"
    new = res["summary"]["test_stitches"][0]["path"]
    assert new != first["summary"]["test_stitches"][0]["path"] and Path(new).exists()


# --------------------------------------------------------------------------- stitchsweep

def test_sweep_axis_parses_lists_and_ranges():
    assert stages.sweep_axis("0.9,1.0,1.1", "rotations") == [0.9, 1.0, 1.1]
    assert stages.sweep_axis("0.8:1.0:0.1", "rotations") == [0.8, 0.9, 1.0]  # stop included
    assert stages.sweep_axis("-7:-6.8:0.1", "rotations") == [-7.0, -6.9, -6.8]
    assert stages.sweep_axis(None, "rotations") is None
    for bad in ("1:2", "a,b", "1:2:0", ""):
        with pytest.raises(stages.StageError):
            stages.sweep_axis(bad, "rotations")


def test_stitchsweep_writes_an_image_per_combination(tmp_path, monkeypatch):
    run = Run(_textured_experiment(tmp_path, monkeypatch))
    assert stages.preflight(run)["status"] in stages.OK
    res = stages.stitchsweep(run, rotations=[0.8, 0.9], overlaps=[0.1, 0.11])

    assert res["status"] == "pass" and res["summary"]["n_stitches"] == 4
    outdir = Path(res["summary"]["outdir"])
    assert outdir.parent == run.root / "qc" / "sweeps"
    tifs = sorted(p.name for p in outdir.glob("*.tif"))
    assert len(tifs) == 4 and all(io.imread(outdir / t).size for t in tifs)
    assert {"rot0.8_ov0.1", "rot0.9_ov0.11"} <= {t.split("__")[1][:-4] for t in tifs}
    index = pd.read_csv(outdir / "index.csv")
    assert len(index) == 4 and index["ok"].all()

    # Exploration only: no stage state, and teststitch still has to run and be approved.
    assert run.stage("stitchsweep") == {} and "stitchsweep" not in stages.ORDER
    assert run.stage("teststitch").get("status") is None
    events = [json.loads(l)["event"] for l in run.log_path.read_text().splitlines()]
    assert "stitchsweep" in events


def test_stitchsweep_scoring_finds_the_true_rotation_and_overlap(tmp_path, monkeypatch):
    """The synthetic raster is built at THETA with 10% overlap; the residuals should say so.

    Rotation is judged by the along-seam residual and overlap by the across-seam one, so a
    grid that is wrong on one axis must still identify the other.
    """
    run = Run(_textured_experiment(tmp_path, monkeypatch))
    assert stages.preflight(run)["status"] in stages.OK
    res = stages.stitchsweep(run, rotations=[THETA - 0.4, THETA, THETA + 0.4],
                             overlaps=[0.1, 0.13], score=True)

    best = res["summary"]["best"]
    assert best["rotation"]["value"] == THETA and best["overlap"]["value"] == 0.1
    index = pd.read_csv(Path(res["summary"]["outdir"]) / "index.csv")
    assert len(index) == 6 and index["n_inliers"].gt(0).all()
    # along tracks rotation only, across tracks overlap only
    assert index.groupby("rotation")["along_median_abs"].min().idxmin() == THETA
    assert index.loc[index["overlap"] == 0.13, "across_median_abs"].min() > \
           index.loc[index["overlap"] == 0.1, "across_median_abs"].max()


def test_stitchsweep_defaults_to_the_config_and_refuses_a_huge_grid(tmp_path, monkeypatch):
    run = Run(_textured_experiment(tmp_path, monkeypatch))
    assert stages.preflight(run)["status"] in stages.OK

    res = stages.stitchsweep(run)  # no axes given: the config's own rotation and overlap
    (row,) = pd.read_csv(Path(res["summary"]["outdir"]) / "index.csv").to_dict("records")
    assert row["rotation"] == THETA and row["overlap"] == 0.1

    with pytest.raises(stages.StageError, match="exceeds --max-stitches"):
        stages.stitchsweep(run, rotations=[0.1 * i for i in range(10)], overlaps=[0.1, 0.11], max_stitches=4)


def test_teststitch_is_cached_while_pending(tmp_path, monkeypatch):
    import mercury.stitching as stitching

    run, _ = _teststitch(_textured_experiment(tmp_path, monkeypatch))
    monkeypatch.setattr(stitching, "stitch_single_raster",
                        lambda *a, **k: pytest.fail("cached teststitch must not restitch"))
    res = stages.teststitch(run)
    assert res["status"] == "needs_human" and res["summary"]["cached"]


def test_failed_test_stitch_cannot_be_approved(tmp_path, monkeypatch):
    import mercury.stitching as stitching

    cfg_path = _textured_experiment(tmp_path, monkeypatch)
    monkeypatch.setattr(stitching, "stitch_single_raster",
                        lambda raster, params, out, method="cut": (False, out, "boom"))
    run, res = _teststitch(cfg_path)
    assert res["status"] == "needs_human" and res["summary"]["test_stitches"][0]["error"] == "boom"
    assert "failed" in run.resolved["escalations"][-1]["reason"]
    with pytest.raises(stages.StageError, match="failed"):
        stages.approve_teststitch(run)


def test_cli_approve_needs_a_terminal_and_confirmation(tmp_path, monkeypatch, capsys):
    cfg_path = _textured_experiment(tmp_path, monkeypatch)
    assert cli.main(["preflight", "--config", str(cfg_path)]) == 0
    assert cli.main(["teststitch", "--config", str(cfg_path), "--allow-dirty"]) == 2
    capsys.readouterr()

    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    assert cli.main(["approve", "--config", str(cfg_path)]) == 2
    assert "interactive terminal" in capsys.readouterr().out

    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda prompt="": "no")
    assert cli.main(["approve", "--config", str(cfg_path)]) == 2
    monkeypatch.setattr("builtins.input", lambda prompt="": "approve")
    assert cli.main(["approve", "--config", str(cfg_path)]) == 0
    capsys.readouterr()

    assert cli.main(["status", "--config", str(cfg_path)]) == 0
    status = json.loads(capsys.readouterr().out.strip().splitlines()[-1][7:])
    assert status["stages"]["teststitch"] == "pass" and status["next"] == "stitch"


def test_calibration_report_hash_is_recorded(tmp_path, monkeypatch):
    cfg_path = _textured_experiment(tmp_path, monkeypatch)
    cfg = yaml.safe_load(cfg_path.read_text())
    cfg["stitching"]["calibration_report"] = "qc/calibration/x/report.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    run = Run(cfg_path)
    res = stages.preflight(run)
    assert res["status"] == "needs_human" and "calibration_report" in " ".join(res["summary"]["errors"])

    rep = run.root / "qc" / "calibration" / "x" / "report.yaml"
    rep.parent.mkdir(parents=True)
    rep.write_text("suggestion: {}\n")
    run, _ = _teststitch(cfg_path)
    assert run.resolved["stitching"]["calibration_report"]["sha256"] == stages.file_sha256(rep)


# --------------------------------------------------------------------------- corners (lookup only)

def _corners_run(tmp_path, monkeypatch, device_corners, series_corners=None):
    """Run with bgsub marked done and series_images stubbed (two images, concentration 1 and 5)."""
    root = tmp_path / "exp"
    root.mkdir(parents=True)
    _make_experiment(root)
    p = _write_config(tmp_path / "processing.yaml", root)
    cfg = yaml.safe_load(p.read_text())
    cfg["devices"]["d1"]["corners"] = device_corners
    if series_corners:
        cfg["series"][0]["corners"] = {"d1": series_corners}
    p.write_text(yaml.safe_dump(cfg))
    imgs = [root / "raw_images/2026-01-01_00-00-00_series_A/img_0.tif",
            root / "raw_images/2026-01-01_00-00-00_series_A/img_1.tif"]
    for i in imgs:
        i.touch()
    calls = []

    def fake_series_images(run, s):
        calls.append(s["name"])
        return pd.DataFrame({"dname": ["d1", "d1"], "image_path": [str(i) for i in imgs],
                             "concentration": [1.0, 5.0]})

    monkeypatch.setattr(stages, "series_images", fake_series_images)
    run = Run(p)
    run.set_stage("bgsub", "pass")
    return run, p, imgs, calls


CORNERS = [[1, 2], [30, 2], [1, 40], [30, 40]]


def test_corners_use_device_default_and_series_override(tmp_path, monkeypatch):
    run, _, imgs, _ = _corners_run(tmp_path, monkeypatch, CORNERS)
    res = stages.corners(run)
    assert res["status"] == "pass"
    rec = run.series_record("nadh")["devices"]["d1"]
    assert rec["corners"] == {"value": CORNERS, "source": "device_config"}
    assert rec["image"]["path"] == str(imgs[1])  # reference rule: max concentration

    override = [[2, 3], [31, 3], [2, 41], [31, 41]]
    run, _, _, _ = _corners_run(tmp_path / "b", monkeypatch, CORNERS, override)
    stages.corners(run)
    assert run.series_record("nadh")["devices"]["d1"]["corners"] == {"value": override, "source": "series_config"}


def test_missing_corners_ask_for_pick_corners_on_the_reference_image(tmp_path, monkeypatch):
    run, p, imgs, calls = _corners_run(tmp_path, monkeypatch, None)
    res = stages.corners(run)
    assert res["status"] == "needs_human"
    esc = run.resolved["escalations"][-1]
    assert esc["item"] == "nadh/d1" and f"pick-corners {imgs[1]}" in esc["request"]
    with pytest.raises(stages.StageError):
        stages.reference(run)
    run.save()

    cfg = yaml.safe_load(p.read_text())
    cfg["devices"]["d1"]["corners"] = CORNERS
    p.write_text(yaml.safe_dump(cfg))
    run = Run(p)
    assert stages.corners(run)["status"] == "pass"
    assert not [e for e in run.resolved["escalations"] if not e["resolved"]]
    assert calls == ["nadh"]  # reference image reused, not re-picked


# --------------------------------------------------------------------------- reference / map --series

class _FakeProcessor:
    """Counts feature finding; each find yields different ROIs so pickles differ."""
    finds: list = []

    def __init__(self, experiment, image_data, features):
        self.image_data = image_data
        self.reference_rois = {}

    def set_corners(self, d, corners):
        pass

    def set_reference(self, image, save_summary_images=True, coerce_chamber_center=False):
        _FakeProcessor.finds.append(Path(image).name)
        self.reference_rois = {"d1": {"find": len(_FakeProcessor.finds)}}

    def process(self, use_reference=True, save_summary_images=False, **kw):
        return pd.DataFrame({"rois": [str(self.reference_rois)]})


def _two_series_run(tmp_path, monkeypatch):
    """Corners done for two referenced series (nadh, nadh2); Processor and experiment stubbed."""
    import mercury.processing

    run, p, _, _ = _corners_run(tmp_path, monkeypatch, CORNERS)
    cfg = yaml.safe_load(p.read_text())
    cfg["series"].append({**cfg["series"][0], "name": "nadh2", "output": "nadh2.csv"})
    p.write_text(yaml.safe_dump(cfg))
    run = Run(p)
    run.set_stage("bgsub", "pass")
    assert stages.corners(run)["status"] == "pass"
    _FakeProcessor.finds = []
    monkeypatch.setattr(mercury.processing, "Processor", _FakeProcessor)
    monkeypatch.setattr(stages, "build_experiment", lambda run: None)
    return run


def _roi(run, name):
    return run.series_record(name)["devices"]["d1"]["roi_cache"]


def test_reference_series_subset_then_rest(tmp_path, monkeypatch):
    run = _two_series_run(tmp_path, monkeypatch)
    res = stages.reference(run, series=["nadh2"])
    assert res["status"] == "warn" and res["summary"]["pending"] == ["nadh/d1"]
    assert len(_FakeProcessor.finds) == 1 and "roi_cache" not in run.series_record("nadh")["devices"]["d1"]

    res = stages.reference(run)
    assert res["status"] == "pass" and len(_FakeProcessor.finds) == 2  # nadh2 reused
    assert _roi(run, "nadh2")["reused"] and not _roi(run, "nadh")["reused"]

    with pytest.raises(stages.StageError, match="unknown series"):
        stages.reference(run, series=["nope"])


def test_redo_refinds_one_series_and_map_follows(tmp_path, monkeypatch):
    run = _two_series_run(tmp_path, monkeypatch)
    stages.reference(run)
    assert stages.map_(run)["status"] == "pass"
    first = {n: run.series_record(n)["output"]["sha256"] for n in ("nadh", "nadh2")}
    assert all(r.get("cached") for r in stages.map_(run)["summary"]["outputs"])

    old = _roi(run, "nadh")["sha256"]
    res = stages.reference(run, series=["nadh"], redo=True)
    assert res["summary"]["references"][0]["replaced"] and len(_FakeProcessor.finds) == 3
    new = _roi(run, "nadh")
    assert new["sha256"] != old and Path(new["path"]).exists()  # same file, replaced
    log = [json.loads(l) for l in run.log_path.read_text().splitlines()]
    assert any(e["event"] == "reference" and e.get("replaced_sha256") == old for e in log)

    rows = {r["series"]: r for r in stages.map_(run)["summary"]["outputs"]}
    assert not rows["nadh"].get("cached") and rows["nadh2"].get("cached")
    assert run.series_record("nadh")["output"]["sha256"] != first["nadh"]


def test_map_series_subset_requires_current_features(tmp_path, monkeypatch):
    run = _two_series_run(tmp_path, monkeypatch)
    stages.reference(run, series=["nadh"])
    with pytest.raises(stages.StageError, match="reference --series nadh2"):
        stages.map_(run, series=["nadh2"])
    res = stages.map_(run, series=["nadh"])
    assert res["status"] == "warn" and res["summary"]["pending"] == ["nadh2"]
    assert [r["series"] for r in res["summary"]["outputs"]] == ["nadh"]


def test_cli_series_only_for_reference_and_map(tmp_path):
    root = tmp_path / "exp"
    root.mkdir()
    _make_experiment(root)
    p = _write_config(tmp_path / "processing.yaml", root)
    for cmd in ("stitch", "all"):
        with pytest.raises(SystemExit):
            cli.main([cmd, "--config", str(p), "--series", "nadh"])

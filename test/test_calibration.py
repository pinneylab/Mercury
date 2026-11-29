"""Tests for the experimental stitching calibration tool (mercury.calibration)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from mercury.calibration import __main__ as calib_cli
from mercury.calibration import calibrate_stitching
from test_pipeline import OV_PX, TEST_RASTER, THETA, TILE, _textured_experiment


@pytest.fixture
def exp(tmp_path, monkeypatch):
    """(root, config path) of a tiny experiment with one textured 3x3 test raster at THETA."""
    cfg_path = _textured_experiment(tmp_path, monkeypatch)
    return Path(yaml.safe_load(cfg_path.read_text())["root"]), cfg_path


def _run(root, tmp_path, **kw):
    return calibrate_stitching(root, [TEST_RASTER], outdir=tmp_path / "calib", **kw)


def test_good_guess_is_kept_and_both_directions_agree(exp, tmp_path):
    root, _ = exp
    rep = _run(root, tmp_path, rotation=THETA)
    sug = rep["suggestion"]
    assert sug["status"] == "pass", sug
    assert sug["rotation"] == {"value": THETA, "source": "guess"}
    assert sug["overlap_by_nosepiece"]["4"] == {"value": 0.1, "source": "imaging_csv"}
    (r,) = rep["rasters"]
    assert r["problem"] is None and r["n_inliers_H"] >= 3 and r["n_inliers_V"] >= 3
    assert r["theta_H"] == pytest.approx(THETA, abs=0.05) and r["theta_V"] == pytest.approx(THETA, abs=0.05)
    (s,) = rep["test_stitches"]
    assert s["ok"] and Path(s["path"]).exists()
    assert (tmp_path / "calib" / "report.yaml").exists()
    assert (tmp_path / "calib" / "seams" / f"{TEST_RASTER}.csv").exists()
    assert not (root / "qc" / "seams").exists()  # report folder only


def test_bad_or_missing_guess_is_estimated(exp, tmp_path):
    root, _ = exp
    for guess in (0.0, None):
        sug = _run(root, tmp_path, rotation=guess)["suggestion"]
        assert sug["status"] == "pass", sug
        assert sug["rotation"]["source"] == "estimate"
        assert sug["rotation"]["value"] == pytest.approx(THETA, abs=0.05)


def test_wrong_acqui_origin_is_reported_not_fitted(exp, tmp_path):
    root, _ = exp
    rep = _run(root, tmp_path, rotation=THETA, acqui_origin=(False, False))
    sug = rep["suggestion"]
    assert sug["status"] in ("inconsistent", "unmeasurable")
    assert sug["rotation"] is None and TEST_RASTER in sug["excluded"]
    # no suggestion: the test stitch falls back to the guess, for eyeballing
    (s,) = rep["test_stitches"]
    assert s["rotation"] == THETA


def test_cli_reads_config_without_writing_next_to_it(exp, tmp_path, capsys):
    root, cfg_path = exp
    before = sorted(p.name for p in cfg_path.parent.iterdir())
    outdir = tmp_path / "exp" / "qc" / "calib_cli"  # under root, not next to the config
    code = calib_cli.main(["--config", str(cfg_path), "--outdir", str(outdir), "--no-stitch"])
    out = capsys.readouterr()
    assert code == 0 and "EXPERIMENTAL" in out.err
    res = json.loads(out.out.strip().splitlines()[-1][7:])
    assert res["status"] == "pass" and res["rotation"]["value"] == THETA
    assert sorted(p.name for p in cfg_path.parent.iterdir()) == before

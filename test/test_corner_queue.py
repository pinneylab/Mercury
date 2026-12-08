"""Tests for pick-corners' queue and output (mercury.pipeline.corner_queue)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from mercury.pipeline import config as cfgmod
from mercury.pipeline import corner_queue as cq
from mercury.scripts import run_corner_picker

UL_UR_BL_BR = [[515, 446], [6745, 464], [502, 6764], [6728, 6789]]


def _config(tmp_path: Path) -> Path:
    """Two devices; s_both has d1 corners set, s_d1 is d1-only with none."""
    cfg = {
        "version": 1, "root": str(tmp_path), "stitching": {"rotation": 0.98, "test_rasters": ["x"]},
        "devices": {d: {"setup": "s2", "dims": [32, 56], "pinlist": "p.csv"} for d in ("d1", "d2")},
        "series": [
            {"name": "s_both", "identifiers": ["a"], "corners": {"d1": UL_UR_BL_BR}, "output": "a.csv"},
            {"name": "s_d1", "identifiers": ["b"], "devices": ["d1"], "output": "b.csv"},
        ],
    }
    p = tmp_path / "processing.yaml"
    p.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return p


def _record(config_path: Path, items) -> None:
    series = {}
    for s, d in items:
        series.setdefault(s, {"devices": {}})["devices"][d] = {"image": {"path": f"/img/{s}_{d}.tif"}}
    cfgmod.resolved_path(config_path).write_text(yaml.safe_dump({"series": series}))


def test_to_point_rounds_to_int():
    assert cq.to_point(514.6, 446.4) == [515, 446]
    assert all(type(v) is int for v in cq.to_point(1.5, 2.0))


def test_device_from_name():
    assert cq.device_from_name("/x/2026-12-02_14-33-50_d2_aura_cyan_2_5_sensitivity_2x2_1_button_quant.tif") == "d2"
    assert cq.device_from_name("/x/2026-12-03_13-42-46_d1_aura_UV340_standard_curve_NADH_0.tif") == "d1"
    assert cq.device_from_name("/x/stitched.tif") is None


def test_queue_from_config_lists_only_missing_corners(tmp_path):
    p = _config(tmp_path)
    _record(p, [("s_both", "d1"), ("s_both", "d2"), ("s_d1", "d1")])
    q = cq.queue_from_config(p)
    assert [it["label"] for it in q] == ["s_both/d2", "s_d1/d1"]
    assert q[0]["image"] == "/img/s_both_d2.tif"

    q_all = cq.queue_from_config(p, include_all=True)
    assert [it["label"] for it in q_all] == ["s_both/d1", "s_both/d2", "s_d1/d1"]
    assert cq.initial_picks(q_all)["s_both/d1"] == UL_UR_BL_BR  # existing corners come along


def test_queue_from_config_needs_the_corners_stage_record(tmp_path):
    p = _config(tmp_path)
    _record(p, [("s_both", "d2")])
    with pytest.raises(cq.CornerQueueError, match="s_d1/d1.*mercury-run corners"):
        cq.queue_from_config(p)


def test_missing_record_names_the_stages_still_to_run(tmp_path):
    p = _config(tmp_path)
    rpath = cfgmod.resolved_path(p)
    rpath.write_text(yaml.safe_dump({"stages": {"stitch": {"status": "pass"}}}))
    with pytest.raises(cq.CornerQueueError, match="mercury-run bgsub.*then `mercury-run corners"):
        cq.queue_from_config(p)
    rpath.write_text(yaml.safe_dump({"stages": {"bgsub": {"status": "pass"}, "corners": {"status": "needs_human"}}}))
    with pytest.raises(cq.CornerQueueError) as e:
        cq.queue_from_config(p)
    assert "mercury-run corners" in str(e.value) and "bgsub --config" not in str(e.value)


def test_output_pastes_into_config_and_validates(tmp_path):
    p = _config(tmp_path)
    _record(p, [("s_both", "d1"), ("s_both", "d2"), ("s_d1", "d1")])
    q = cq.queue_from_config(p, include_all=True)
    picks = cq.initial_picks(q)
    picks["s_both/d2"] = [[471, 538], [6647, 553], [452, 6798], [6632, 6827]]
    picks["s_d1/d1"] = [[1, 2], None, [3, 4], None]
    text = cq.format_picks(q, picks)

    # each series' `corners:` line is one flow-style line holding integer points
    lines = [ln.strip() for ln in text.splitlines() if ln.strip().startswith("corners:")]
    assert lines == ["corners: {d1: [[515, 446], [6745, 464], [502, 6764], [6728, 6789]], "
                     "d2: [[471, 538], [6647, 553], [452, 6798], [6632, 6827]]}"]

    # pasting it over `corners: {}` gives a config that validates
    cfg_text = p.read_text()
    pasted = yaml.safe_load(cfg_text)
    pasted["series"][0]["corners"] = yaml.safe_load(lines[0])["corners"]
    p.write_text(yaml.safe_dump(pasted, sort_keys=False))
    cfg = cfgmod.load_config(p)
    assert cfg["series"][0]["corners"]["d2"] == picks["s_both/d2"]

    # incomplete picks are kept for resume but not offered for pasting
    data = yaml.safe_load(text)
    assert "s_d1" not in data
    assert data[cq.INCOMPLETE_KEY] == {"s_d1/d1": [[1, 2], None, [3, 4], None]}


def test_sidecar_round_trip_and_resume(tmp_path):
    imgs = [tmp_path / "2026_d1_button_quant.tif", tmp_path / "2026_d2_button_quant.tif"]
    q = cq.queue_from_images(imgs)
    picks = cq.initial_picks(q)
    picks[q[0]["label"]] = UL_UR_BL_BR
    picks[q[1]["label"]][0] = [10, 20]
    side = tmp_path / "corners.picked.yaml"
    cq.write_picks(side, q, picks)
    assert cq.load_picks(side) == {q[0]["label"]: UL_UR_BL_BR, q[1]["label"]: [[10, 20], None, None, None]}
    assert cq.initial_picks(q, side) == picks


def test_launcher_builds_queue_and_default_sidecar(tmp_path):
    p = _config(tmp_path)
    _record(p, [("s_both", "d1"), ("s_both", "d2"), ("s_d1", "d1")])
    args = SimpleNamespace(images=[], config=str(p), all=False, out=None)
    with pytest.raises(cq.CornerQueueError, match="not found"):  # recorded images do not exist here
        run_corner_picker.build(args)

    img = tmp_path / "x_d1_y.tif"
    img.write_bytes(b"")
    q, out = run_corner_picker.build(SimpleNamespace(images=[str(img)], config=None, all=False, out=None))
    assert [it["label"] for it in q] == ["x_d1_y/d1"] and out.name == "corners.picked.yaml"
    assert cq.sidecar_path(p) == tmp_path / "processing.corners.yaml"
    with pytest.raises(cq.CornerQueueError):
        run_corner_picker.build(SimpleNamespace(images=[str(img)], config=str(p), all=False, out=None))

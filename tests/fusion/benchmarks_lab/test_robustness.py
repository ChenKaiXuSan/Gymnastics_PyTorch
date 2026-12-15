"""Summary of the laboratory robustness analyses (pure functions, small synthetic files)."""

from __future__ import annotations

import json

import pytest

from fusion.benchmarks.lab import robustness


def _payload(errors_by_fold):
    return {"folds": [{"fold": f"fold_{i:02d}", "per_subject": {s: {"pa_mpjpe": mm / 1000.0} for s, mm in errors.items()}} for i, errors in enumerate(errors_by_fold, 1)]}


def test_participant_errors_average_over_the_models_that_predicted_a_participant():
    # leave-one-out: one model per participant; transfer: every model predicts everybody
    assert robustness.participant_errors(_payload([{"9001": 20.0}, {"9002": 24.0}])) == pytest.approx({"9001": 20.0, "9002": 24.0})
    assert robustness.participant_errors(_payload([{"9001": 20.0, "9002": 24.0}, {"9001": 22.0, "9002": 26.0}])) == pytest.approx({"9001": 21.0, "9002": 25.0})


def test_paired_difference_reports_the_t_interval_and_the_direction():
    result = robustness.paired_difference({"a": 3.0, "b": 5.0, "c": 4.0}, {"a": 1.0, "b": 2.0, "c": 4.5})
    assert result["estimate"] == pytest.approx(1.5) and result["participants_positive"] == 2 and result["participants"] == 3
    # sd of (2, 3, -0.5) = 1.8028, t(0.975, 2) = 4.3027 -> half width 4.478
    assert result["ci95"] == pytest.approx([1.5 - 4.4783, 1.5 + 4.4783], abs=1e-3)
    assert "ci95" not in robustness.paired_difference({"a": 1.0}, {"a": 0.5}) and robustness.paired_difference({}, {}) is None


def test_sweep_and_failures_read_the_evaluation_files(tmp_path):
    run = "run"
    (tmp_path / "corruption" / run).mkdir(parents=True)
    for level, model, rule in ((0.0, 22.0, 22.0), (2.0, 30.0, 33.0)):
        (tmp_path / "corruption" / run / f"level_{level:g}_model.json").write_text(json.dumps(_payload([{"9001": model}, {"9002": model + 2}])))
        (tmp_path / "corruption" / run / f"level_{level:g}_rule.json").write_text(json.dumps(_payload([{"9001": rule}, {"9002": rule + 3}])))
    rows = robustness.sweep(run, root=tmp_path)
    assert [row["level"] for row in rows] == [0.0, 2.0]  # levels without files are skipped
    assert rows[1]["model"]["mean_mm"] == pytest.approx(31.0) and rows[1]["difference_rule_minus_model"]["estimate"] == pytest.approx(3.5)
    assert rows[1]["difference_rule_minus_model"]["participants_positive"] == 2

    (tmp_path / "analysis" / run).mkdir(parents=True)
    strata = [
        {"stratum": "view_disagreement", "level": "0-50 %", "frames": 60, "diff_mm": 0.0, "per_subject": {"9001": {"frames": 30, "diff_mm": 0.1}, "9002": {"frames": 30, "diff_mm": -0.1}}},
        {"stratum": "view_disagreement", "level": "99-100 %", "frames": 40, "diff_mm": 1.0, "per_subject": {"9001": {"frames": 35, "diff_mm": 1.0}, "9002": {"frames": 5, "diff_mm": 1.0}}},
    ]
    (tmp_path / "analysis" / run / "failures.json").write_text(json.dumps({"frames": 100, "strata": strata}))
    table = {row["row"]: row for row in robustness.failures(run, root=tmp_path)}
    assert table["All frames"]["diff_mm"] == pytest.approx(0.4) and table["All frames"]["frame_share"] == pytest.approx(1.0)
    top = table["View disagreement, top 1%"]
    assert top["frames"] == 40 and top["participants"]["participants"] == 1  # 9002 has fewer than ten frames there
    assert table["Both views: limb > 60 deg off"]["frames"] == 0 and "diff_mm" not in table["Both views: limb > 60 deg off"]
    assert robustness.failures("missing", root=tmp_path) is None
    # five models per frame: counts are distinct frames and the ten-frame rule applies to them
    pooled = {row["row"]: row for row in robustness.failures(run, root=tmp_path, models_per_frame=5)}
    assert pooled["View disagreement, top 1%"]["frames"] == 8 and pooled["View disagreement, top 1%"]["participants"] is None
    # 9001 has 65 counted frames (13 distinct), 9002 has 35 (7 distinct)
    assert pooled["All frames"]["frame_share"] == pytest.approx(1.0) and list(pooled["All frames"]["participants"]["values"]) == ["9001"]

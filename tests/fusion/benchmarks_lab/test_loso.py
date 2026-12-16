"""Leave-one-participant-out folds, recipe and report of the laboratory takes."""
import json

import numpy as np
import pytest

from common.paths import PROJECT_ROOT
from fusion.benchmarks.lab import loso
from fusion.benchmarks.lab.takes import standard_subjects


def _folds():
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted((PROJECT_ROOT / loso.FOLDS_DIR).glob("fold_*.json"))]


def test_folds_test_every_standard_participant_once_with_three_training_participants():
    folds = _folds()
    assert len(folds) == 5
    assert sorted(fold["test"][0] for fold in folds) == sorted(standard_subjects())
    assert sorted(fold["val"][0] for fold in folds) == sorted(standard_subjects())
    for fold in folds:
        assert len(fold["train"]) == 3 and len(fold["val"]) == 1 and len(fold["test"]) == 1
        assert not set(fold["train"]) & set(fold["val"] + fold["test"]) and fold["val"] != fold["test"]
        assert set(fold["train"] + fold["val"] + fold["test"]) == set(standard_subjects())


@pytest.mark.skipif(not loso.RECIPE.is_file(), reason="the private fold run's configuration is not on this machine")
def test_recipe_changes_only_the_data_source_and_the_declared_settings():
    from omegaconf import OmegaConf

    private = OmegaConf.to_container(OmegaConf.load(loso.RECIPE), resolve=True)
    label_free = OmegaConf.to_container(loso.recipe_config("label_free", "fold_02"), resolve=True)
    for block in ("model", "loss", "optimizer", "trainer", "corruption", "seed"):
        assert label_free[block] == private[block], block
    same = {key: value for key, value in label_free["data"].items() if key not in ("name", "options", "cache_dir", "fold_json", "split")}
    assert same == {key: private["data"][key] for key in same}
    assert label_free["data"]["name"] == "lab" and label_free["data"]["fold_json"].endswith("folds/lab/fold_02.json")
    assert label_free["run_name"] == "lab_v1_1_equal_reliability_loso_seed0/fold_02"
    refsup = OmegaConf.to_container(loso.recipe_config("refsup", "fold_02"), resolve=True)
    assert refsup["run_name"] == "lab_v1_2_refsup_loso_seed0/fold_02"
    assert not refsup["model"]["reliability"]["enabled"] and refsup["data"]["train_with_reference"] and refsup["loss"]["recovery"]["target"] == "reference"
    refsup["data"]["train_with_reference"], refsup["loss"]["recovery"]["target"] = False, "pseudo"
    assert {k: v for k, v in refsup.items() if k != "run_name"} == {k: v for k, v in label_free.items() if k != "run_name"}
    matched = OmegaConf.to_container(loso.recipe_config("label_free_matched", "fold_02"), resolve=True)
    assert matched["trainer"]["max_epochs"] == 600 and matched["optimizer"] == private["optimizer"]
    for source in ("a", "b"):
        recipe = loso.VARIANTS[f"only_{source}"]["recipe"]
        if recipe.is_file():
            control = OmegaConf.to_container(loso.recipe_config(f"only_{source}", "fold_02"), resolve=True)
            stored = OmegaConf.to_container(OmegaConf.load(recipe), resolve=True)
            assert control["data"]["single_source"] == source and control["data"]["name"] == "lab"
            assert control["model"] == stored["model"] and control["loss"] == stored["loss"] and control["trainer"] == stored["trainer"]
    with pytest.raises(ValueError):
        loso.recipe_config("tuned", "fold_02")


def test_supervised_recorder_joins_cycle_trials_in_time_order():
    from fusion.external.published.mhformer import RecordingTransform

    recorder = RecordingTransform(source=None)
    for trial, first, value in (("cycle_001", 50, 2.0), ("cycle_000", 10, 1.0)):
        recorder.views[("9001", trial)] = [{"view": name, "pose2d": np.full((3, 17, 2), value, dtype=np.float32), "valid2d": np.ones((3, 17), dtype=bool), "rotation": np.eye(3), "size": (1080, 1920)} for name in ("a", "b")]
        recorder.first_frame[("9001", trial)] = first
    joined = recorder.joined("9001")
    assert [entry["view"] for entry in joined] == ["a", "b"]
    assert joined[0]["pose2d"].shape == (6, 17, 2) and joined[0]["pose2d"][0, 0, 0] == 1.0 and joined[0]["pose2d"][-1, 0, 0] == 2.0
    assert recorder.joined("9002") is None


def test_report_pairs_every_row_with_the_full_model(tmp_path, monkeypatch):
    def summary(values):
        return {"folds": [{"fold": f"fold_{i + 1:02d}", "pa_mpjpe": v / 1000.0, "test_subjects": [s]} for i, (s, v) in enumerate(zip(standard_subjects(), values))], "method": {"name": "x"}}

    files = {"model": [20.0, 22.0, 21.0, 19.0, 25.0], "mhformer": [24.0, 28.0, 26.0, 24.0, 30.0], "canonpose": [30.0, 33.0, 30.0, 29.0, 36.0]}
    rows = {}
    for key, values in files.items():
        path = tmp_path / f"{key}.json"
        path.write_text(json.dumps(summary(values)), encoding="utf-8")
        rows[key] = (loso.ROWS[key][0], loso.ROWS[key][1], path, loso.ROWS[key][3])
    monkeypatch.setattr(loso, "ROWS", rows)
    monkeypatch.setattr(loso, "PROJECT_ROOT", tmp_path)
    transfer = {"methods": {"model": {"participants_mm": dict(zip(standard_subjects(), [19.5, 23.2, 20.6, 20.1, 26.5]))}}}
    result = loso.collect(transfer)
    assert result["rows"]["model"]["mean_mm"] == pytest.approx(21.4) and result["rows"]["model"]["transfer_mean_mm"] == pytest.approx(21.98)
    assert "transfer_mean_mm" not in result["rows"]["mhformer"]
    difference = loso.paired(result, "mhformer", "model")
    assert difference["estimate"] == pytest.approx(5.0) and difference["participants_with_lower_second"] == 5
    lines = loso.table(result).splitlines()
    assert "Ours (A+B)" in lines[2] and "reference row" in lines[2] and "22.0" in lines[2] and "21.4 ± 2.1" in lines[2]  # population SD over the folds
    assert "MHFormer" in lines[3] and "| yes |" in lines[3] and "5/5" in lines[3] and "no private-fold weights" in lines[3]

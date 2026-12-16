"""Summary of the laboratory module ablations (pure functions, small synthetic files)."""

from __future__ import annotations

import json

import pytest

from fusion.benchmarks.lab import ablation, paper_tables


def _payload(errors_by_fold):
    return {"folds": [{"fold": f"fold_{i:02d}", "per_subject": {s: {"pa_mpjpe": mm / 1000.0} for s, mm in errors.items()}} for i, errors in enumerate(errors_by_fold, 1)]}


def _write(root, run, level, variant, errors_by_fold):
    path = root / "corruption" / run / f"level_{level:g}_{variant}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_payload(errors_by_fold)))


def test_collect_pairs_every_ablation_with_the_full_model_of_its_weights(tmp_path):
    _, full, pattern = ablation.SETS["loso"]
    for level, base in ((0.0, 22.0), (1.0, 24.0), (2.0, 30.0)):
        _write(tmp_path, full, level, "model", [{"9001": base}, {"9002": base + 2.0}])
        _write(tmp_path, full, level, "rule", [{"9001": base + level}, {"9002": base + 2.0 + level}])
        _write(tmp_path, pattern.format(preset="no_film"), level, "model", [{"9001": base + 0.5 * level}, {"9002": base + 2.0 - 0.1}])
    result = ablation.collect(root=tmp_path, allow_partial=True)
    assert list(result["sets"]) == ["loso"]  # the private-fold set has no files and is left out
    block = result["sets"]["loso"]
    assert [row["row"] for row in block["rows"]] == ["Residual", "FiLM conditioning"]  # ablations without files are skipped
    assert block["full_model"]["2"]["mean_mm"] == pytest.approx(31.0)
    residual, film = block["rows"]
    assert residual["levels"]["2"]["difference"]["estimate"] == pytest.approx(2.0) and residual["levels"]["0"]["difference"]["estimate"] == pytest.approx(0.0)
    assert film["levels"]["2"]["difference"]["values"] == pytest.approx({"9001": 1.0, "9002": -0.1})
    assert film["levels"]["2"]["difference"]["participants_positive"] == 1
    assert "FiLM conditioning" in ablation.table(result)
    assert paper_tables.ablation_cells(result) == {"Final model (mm)": ["23.0", "31.0"], "Residual": ["+0.00", "+2.00"], "FiLM conditioning": ["-0.05", "+0.45"]}
    rows = paper_tables.ablation_rows(result, zh=False).splitlines()
    assert rows[0] == "\\midrule" and rows[1] == "\\multicolumn{5}{l}{\\textit{Laboratory, 5 participants, leave-one-participant-out models (95\\% interval)}}\\\\"
    # change (participants with the lower final-model error) and the 95 % interval, clean then level 2
    assert rows[2].startswith("Residual & $+0.00$ (0) & [") and rows[3].startswith("FiLM conditioning & $-0.05$ (0) & [$-0.69$, $+0.59$] & $+0.45$ (1) & [")
    assert rows[3].endswith("\\\\") and rows[3].count("&") == 4
    assert paper_tables.ablation_rows(result, zh=True).splitlines()[3].startswith("FiLM 条件调制 & ")


def test_a_set_without_its_full_model_is_left_out(tmp_path):
    _, _, pattern = ablation.SETS["transfer"]
    _write(tmp_path, pattern.format(preset="no_phase"), 0.0, "model", [{"9001": 22.0}])
    assert ablation.collect(root=tmp_path, allow_partial=True)["sets"] == {}


def test_private_transfer_uses_validation_weights_without_overwriting_auto(tmp_path, monkeypatch):
    from fusion import cli
    from fusion.external.published import corruption_sweep, model_rows

    def evaluate(dataset, run, **kwargs):
        assert dataset == "lab" and kwargs["which"] == "best"
        return {"method": {"checkpoint": kwargs["which"]}, "summary": {"pa_mpjpe_mean": .02, "pa_mpjpe_sd": .001}}

    monkeypatch.setattr(model_rows, "evaluate_run", evaluate)
    monkeypatch.setattr(corruption_sweep, "PROJECT_ROOT", tmp_path)
    run = tmp_path / "lab_transfer_gymnastics_v1_2_no_film_5fold_seed0"
    auto = corruption_sweep.output_root(run)
    assert auto.name == run.name
    cli.main(["external-published", "corruption", "--dataset", "lab", "--run", str(run), "--levels", "2", "--variants", "model", "--checkpoint", "best"])
    target = auto.parent / ablation.SETS["transfer"][2].format(preset="no_film")
    assert not auto.exists()
    assert json.loads((target / "level_2_model.json").read_text())["method"]["checkpoint"] == "best"


def test_publication_requires_all_sweeps(tmp_path):
    with pytest.raises(FileNotFoundError) as missing:
        ablation.collect(root=tmp_path)
    assert "level_0_rule.json" in str(missing.value)
    assert "no_phase_5fold_seed0_best" in str(missing.value)
    folds = [{subject: 20.0} for subject in ablation.PARTICIPANTS]
    for _, full, pattern in ablation.SETS.values():
        for level in ablation.LEVELS:
            for variant in ("model", "rule"):
                _write(tmp_path, full, level, variant, folds)
            for preset in ablation.ROWS:
                _write(tmp_path, pattern.format(preset=preset), level, "model", folds)
    result = ablation.collect(root=tmp_path)
    result["sets"]["transfer"]["rows"].pop()
    with pytest.raises(ValueError, match="transfer"):
        ablation.validate_summary(result)
    _write(tmp_path, full, 1, "rule", folds[:-1])
    with pytest.raises(ValueError, match="five paired"):
        ablation.collect(root=tmp_path)

"""LaTeX tables of the laboratory validation."""

from __future__ import annotations

import pytest

from fusion.benchmarks.lab import paper_tables


def test_markdown_tables_become_booktabs_tabulars():
    markdown = "Intro\n\n| Descriptor | Source | Bias |\n|---|---|---|\n| ROM (deg) | Prior | -9.89 |\n| ROM (deg) | Full model | 5.27 to 26.66 |\n| Log jerk | View A | 95% |\n"
    ((header, rows),) = paper_tables.parse_tables(markdown)
    assert header == ["Descriptor", "Source", "Bias"] and len(rows) == 3
    text = paper_tables.tabular(header, rows, rules=paper_tables._group_rules(rows), repeat_first=False)
    lines = text.splitlines()
    assert lines[0] == "\\begin{tabular}{llr}" and lines[-1] == "\\end{tabular}"
    assert "ROM ($^\\circ$) & Prior alone & $-$9.89\\\\" in lines  # label of the paper, typographic minus
    assert " & Full model & 5.27 to 26.66\\\\" in lines  # the repeated descriptor is left out
    assert lines.count("\\midrule") == 2 and "Log jerk & View A & 95\\%\\\\" in lines
    chinese = paper_tables.tabular(header, rows, zh=True)
    assert "描述指标 & 姿态来源 & 偏差\\\\" in chinese and "完整模型 & 5.27 至 26.66" in chinese
    # A label that is first rewritten for the paper must still be translated.
    method = paper_tables.tabular(["Method", "Mean"], [["Kalman-RTS fusion", "26.8"]], zh=True)
    assert "Kalman--RTS 融合 & 26.8" in method and "fusion" not in method


def test_main_table_cells_and_same_view_rows(tmp_path):
    rows = {key: {"mean_mm": 30.0 + i, "fold_sd_mm": 1.0} for i, key in enumerate(paper_tables.BLOCKS[0] + paper_tables.BLOCKS[1])}
    rows["model"]["mean_mm"], rows["mhformer"]["mean_mm"] = 21.96, 20.04
    cells = paper_tables.main_cells({"rows": rows})
    assert cells["model"] == "\\textbf{22.0 $\\pm$ 1.0}" and cells["mhformer"] == "\\textbf{20.0 $\\pm$ 1.0}" and cells["view_a"] == "30.0 $\\pm$ 1.0"
    source = tmp_path / "same_view_main.tex"
    source.write_text("".join(f"Row {i} & no & 1 & 2 & 3\\\\\n" for i in range(4)), encoding="utf-8")
    extended = paper_tables.same_view_rows(source, cells).splitlines()
    assert extended[0] == f"Row 0 & no & 1 & 2 & 3 & {cells['same_aa_frozen']}\\\\" and len(extended) == 4
    source.write_text("Row & no & 1\\\\\n", encoding="utf-8")
    with pytest.raises(ValueError):
        paper_tables.same_view_rows(source, cells)


def test_measurement_table_gains_the_laboratory_block(tmp_path):
    source = tmp_path / "native_measurement_main.tex"
    source.write_text("\\caption{\\textbf{Error [95\\% subject-bootstrap CI].} Cycles: Fit3D 1496/1526. No equivalence or clinical tolerance is assumed.}\n\\begin{tabular}{llrrr}\nFit3D (8) & Full model & 1 & 2 & 3\\\\\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")
    stats = {"error_mean_of_participants": 11.672, "error_participants": {"9001": 2.891, "9002": 24.557}}
    native = {"cycles": 63, "sources": {name: {metric: stats for metric in ("rom_deg", "speed_p95_deg_s", "log_jerk")} for name in ("face", "side", "rule", "model")}}
    text = paper_tables.measurement_table(source, native, zh=False)
    assert "Fit3D 1496/1526; Laboratory 63/63." in text and "range over the five participants.}" in text
    assert "[95\\% subject-bootstrap CI; laboratory: range].}" in text and "[95\\% subject-bootstrap CI].}" not in text  # laboratory brackets are ranges
    assert "Laboratory (5) & View A & $11.67$ [2.89, 24.56] & $11.67$ [2.89, 24.56] & $11.67$ [2.89, 24.56]\\\\" in text
    assert text.index("\\midrule") < text.index("Laboratory (5)") < text.index("\\bottomrule")
    chinese = tmp_path / "native_measurement_main_zh.tex"
    chinese.write_text("\\caption{\\textbf{误差 [95\\% 受试者 bootstrap CI]。}周期：Fit3D 1496/1526。未假设任何等价性或临床容差。}\n\\bottomrule\n", encoding="utf-8")
    assert "[95\\% 受试者 bootstrap CI；实验室为范围]。}" in paper_tables.measurement_table(chinese, native, zh=True)
    source.write_text("\\caption{changed}\n\\bottomrule\n", encoding="utf-8")
    with pytest.raises(ValueError):
        paper_tables.measurement_table(source, native, zh=False)


def test_robustness_tables_have_signed_differences_and_translated_strata():
    difference = {"estimate": 1.5, "ci95": [-0.25, 3.25], "participants": 5, "participants_positive": 4, "values": {}}
    result = {
        "sweeps": {"loso": {"label": "Leave-one-participant-out", "rows": [
            {"level": 0.0, "model": {"mean_mm": 22.14, "sd_mm": 2.64}, "rule": {"mean_mm": 22.03, "sd_mm": 2.59}, "difference_rule_minus_model": {**difference, "estimate": -0.11}},
            {"level": 2.0, "model": {"mean_mm": 30.0, "sd_mm": 3.0}, "rule": {"mean_mm": 31.5, "sd_mm": 3.1}, "difference_rule_minus_model": difference}]}},
        "failures": {"loso": {"label": "Leave-one-participant-out", "rows": [
            {"row": "All frames", "frames": 100, "frame_share": 1.0, "diff_mm": -0.1, "participants": difference},
            {"row": "Both views: limb > 60 deg off", "frames": 0, "frame_share": 0.0}]}},
    }
    sweep, failures = paper_tables.robustness_tables(result, zh=False)
    assert "Leave-one-participant-out & 0 & 22.1 $\\pm$ 2.6 & 22.0 $\\pm$ 2.6 & $-$0.11 [$-$0.25, +3.25] & 4/5\\\\" in sweep
    assert " & 2 & 30.0 $\\pm$ 3.0 & 31.5 $\\pm$ 3.1 & +1.50 [$-$0.25, +3.25] & 4/5\\\\" in sweep  # the repeated weights label is left out
    assert "Leave-one-participant-out & All frames & 100.0\\% & $-$0.10 & 5 & +1.50 [$-$0.25, +3.25] & 4/5\\\\" in failures
    assert " & Both views: limb $>$ 60$^\\circ$ off & 0.0\\% & no such frames & 0 & n/a & n/a\\\\" in failures
    chinese_sweep, chinese_failures = paper_tables.robustness_tables(result, zh=True)
    assert "留一参与者 & 0 & 22.1" in chinese_sweep and "受损等级" in chinese_sweep
    assert " & 两个视角：肢段偏离超过 60$^\\circ$ & 0.0\\% & 无此类帧 & 0 & -- & --" in chinese_failures


def test_alpha_curves_report_the_lowest_point_and_the_change_from_the_plain_average(tmp_path):
    import json

    for name, errors in (("calibration_comparison12.json", [27.0, 22.0, 23.0]), ("calibration_comparison12_samesource.json", [24.0, 15.0, 14.0])):
        (tmp_path / name).write_text(json.dumps({"dataset_table": {"curves": {"alphas": [0.0, 0.8, 0.98], "global_mm": errors}}}))
    curves = paper_tables.alpha_curves(tmp_path)
    assert curves["10-camera reference"]["best_alpha"] == 0.8 and curves["Two-view reference"]["best_alpha"] == 0.98
    assert curves["Two-view reference"]["change_percent"]["0.8"] == pytest.approx(-37.5)
    text = paper_tables.alpha_table(curves, zh=False)
    assert "Scored against & 0 & 0.8 & 0.98 & Lowest at\\\\" in text and "10-camera reference & 27.0 & 22.0 & 23.0 & 0.8\\\\" in text
    assert "双视角参考 & 24.0 & 15.0 & 14.0 & 0.98" in paper_tables.alpha_table(curves, zh=True)
    assert paper_tables.alpha_curves(tmp_path / "missing") is None

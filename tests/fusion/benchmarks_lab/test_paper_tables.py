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
    source.write_text("\\caption{Cycles: Fit3D 1496/1526. No equivalence or clinical tolerance is assumed.}\n\\begin{tabular}{llrrr}\nFit3D (8) & Full model & 1 & 2 & 3\\\\\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8")
    stats = {"error_mean_of_participants": 11.672, "error_participants": {"9001": 2.891, "9002": 24.557}}
    native = {"cycles": 63, "sources": {name: {metric: stats for metric in ("rom_deg", "speed_p95_deg_s", "log_jerk")} for name in ("face", "side", "rule", "model")}}
    text = paper_tables.measurement_table(source, native, zh=False)
    assert "Fit3D 1496/1526; Laboratory 63/63." in text and "range over the five participants.}" in text
    assert "Laboratory (5) & View A & $11.67$ [2.89, 24.56] & $11.67$ [2.89, 24.56] & $11.67$ [2.89, 24.56]\\\\" in text
    assert text.index("\\midrule") < text.index("Laboratory (5)") < text.index("\\bottomrule")
    source.write_text("\\caption{changed}\n\\bottomrule\n", encoding="utf-8")
    with pytest.raises(ValueError):
        paper_tables.measurement_table(source, native, zh=False)

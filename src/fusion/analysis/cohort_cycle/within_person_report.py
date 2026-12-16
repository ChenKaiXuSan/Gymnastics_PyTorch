"""Within-person numbers for the cohort section (2026-12-15; Supplementary Table S19b).

Collects, for the eight descriptors of our model's out-of-fold poses:
the change from the first to the last cycle in each cohort (the
prespecified mixed model refitted with each cohort as reference, so the
cycle-position term is that cohort's slope), the cohort-by-position
interaction, the cycle-to-cycle median absolute deviation (MAD) per cohort
with its permutation test, and the per-cohort ICC(1,1). Everything except
the per-cohort slopes is read from the existing statistics outputs.

Run: PYTHONPATH=src python -m fusion.analysis.cohort_cycle.within_person_report
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .cohorts import sha256_file
from .features import CORE_OUTCOMES
from .statistics import fit_mixed_effect

RUN_ROOT = Path("local/runs/cohort_cycle/v1_2")
STATS = RUN_ROOT / "statistics"
CYCLES = RUN_ROOT / "features_fused" / "cycle_features.csv"


def main(output: Path = RUN_ROOT / "within_person") -> None:
    if output.exists():
        raise FileExistsError(f"output exists: {output}")
    core = pd.read_csv(STATS / "core_mixed_models.csv").set_index("outcome")
    variability = pd.read_csv(STATS / "variability_results.csv").set_index("outcome")
    icc = pd.read_csv(STATS / "icc_by_cohort.csv")
    cycles = pd.read_csv(CYCLES)
    cycles = cycles.loc[cycles["eligible"].astype(bool)].copy()
    swapped = cycles.copy()
    swapped["cohort"] = swapped["cohort"].map(
        {"elderly": "student", "student": "elderly"}
    )
    rows = []
    for outcome in CORE_OUTCOMES:
        log_transform = core.loc[outcome, "transform"] == "log"
        student_fit = fit_mixed_effect(cycles, outcome, log_transform=log_transform)
        # With labels swapped, the reference level holds the older adults.
        elderly_fit = fit_mixed_effect(swapped, outcome, log_transform=log_transform)
        if not np.isclose(
            student_fit["cohort_effect"], core.loc[outcome, "cohort_effect"]
        ):
            raise ValueError(f"{outcome}: refit does not reproduce the core model")
        row = {"outcome": outcome, "transform": student_fit["transform"]}
        for cohort, fit in (("elderly", elderly_fit), ("student", student_fit)):
            row[f"{cohort}_change"] = fit["cycle_effect"]
            row[f"{cohort}_change_ci_low"] = fit["cycle_ci_low"]
            row[f"{cohort}_change_ci_high"] = fit["cycle_ci_high"]
            row[f"{cohort}_change_p"] = fit["cycle_p_value"]
            row[f"{cohort}_random_structure"] = fit["random_structure"]
            part = icc.loc[(icc["outcome"] == outcome) & (icc["cohort"] == cohort)]
            row[f"{cohort}_icc"] = float(part["icc_1_1"].iloc[0])
            row[f"{cohort}_icc_ci_low"] = float(part["icc_ci_low"].iloc[0])
            row[f"{cohort}_icc_ci_high"] = float(part["icc_ci_high"].iloc[0])
        row["interaction_effect"] = core.loc[outcome, "interaction_effect"]
        row["interaction_p"] = core.loc[outcome, "interaction_p_value"]
        row["interaction_p_holm"] = core.loc[outcome, "interaction_p_holm"]
        row["elderly_mad_median"] = variability.loc[outcome, "elderly_median"]
        row["student_mad_median"] = variability.loc[outcome, "student_median"]
        row["mad_p"] = variability.loc[outcome, "p_value"]
        row["mad_p_holm"] = variability.loc[outcome, "p_holm"]
        rows.append(row)
    staging = output.with_name(output.name + ".tmp")
    staging.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(staging / "within_person.csv", index=False)
    inputs = [CYCLES, STATS / "core_mixed_models.csv",
              STATS / "variability_results.csv", STATS / "icc_by_cohort.csv"]
    manifest = {
        "purpose": "within-person results for the cohort section and Supplementary Table S7",
        "date": "2026-12-15",
        "note": "cycle position runs from 0 (first cycle) to 1 (last); change = first to last cycle",
        "inputs": {str(path): sha256_file(path) for path in inputs},
        "outputs": {"within_person.csv": sha256_file(staging / "within_person.csv")},
    }
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=1))
    staging.rename(output)


LABELS = {
    "trunk_axial_rotation_rom": ("Axial rotation range ($^{\\circ}$)", "轴向旋转范围（$^{\\circ}$）"),
    "angular_speed_p95": ("Angular speed, P95 ($^{\\circ}$/s)", "角速度，P95（$^{\\circ}$/s）"),
    "peak_rotation_phase": ("Phase of peak rotation$^{\\dagger}$", "旋转峰值相位$^{\\dagger}$"),
    "trunk_tilt_p95": ("Trunk tilt, P95 ($^{\\circ}$)", "躯干倾斜，P95（$^{\\circ}$）"),
    "wrist_lead_p95": ("Wrist lead, P95 (rad)$^{\\dagger}$", "腕部领先，P95（rad）$^{\\dagger}$"),
    "cycle_duration": ("Cycle duration (s)", "周期时长（s）"),
    "log_dimensionless_angular_jerk": ("Log dimensionless jerk", "对数无量纲急动度"),
    "whole_body_repeatability": ("Whole-body repeatability", "全身可重复性"),
}
DEGREES = {"trunk_axial_rotation_rom", "trunk_tilt_p95"}
DEGREES_MAD = DEGREES | {"angular_speed_p95"}


def _num(value: float, digits: int) -> str:
    text = f"{value:.{digits}f}"
    return "0" if float(text) == 0 else text.replace("-", "$-$")


def _signed(value: float, digits: int) -> str:
    text = f"{value:+.{digits}f}"
    if float(text) == 0:
        text = f"{0:.{digits}f}"
    return text.replace("-", "$-$").replace("+", "$+$")


def _p(value: float) -> str:
    if value >= 0.995:
        return "1.00"
    if value >= 0.01:
        return f"{value:.2f}"
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"${mantissa}\\times10^{{{int(exponent)}}}$"


def _change(row: pd.Series, cohort: str) -> str:
    values = [row[f"{cohort}_change{suffix}"] for suffix in ("", "_ci_low", "_ci_high")]
    if row["transform"] == "log":
        values = [100.0 * np.expm1(value) for value in values]
        digits, unit = 1, "\\%"
    elif row["outcome"] in DEGREES:
        values = [np.degrees(value) for value in values]
        digits, unit = 2, ""
    else:
        digits, unit = 3, ""
    low, high = (_num(value, digits) for value in values[1:])
    return f"\\makecell{{{_signed(values[0], digits)}{unit}\\\\[-1pt][{low}, {high}]}}"


def _mad(row: pd.Series, cohort: str) -> str:
    value = row[f"{cohort}_mad_median"]
    if row["outcome"] in DEGREES_MAD:
        value = np.degrees(value)
    return _num(value, 2 if row["outcome"] in DEGREES_MAD else 3)


def _icc(row: pd.Series, cohort: str) -> str:
    values = [row[f"{cohort}_icc{suffix}"] for suffix in ("", "_ci_low", "_ci_high")]
    return "\\makecell{{{}\\\\[-1pt][{}, {}]}}".format(*(_num(v, 2) for v in values))


def write_tables(output: Path = RUN_ROOT / "within_person") -> None:
    """Write the within-person panel, now Supplementary Table S19b (EN and ZH rows).

    The file and manifest names keep the numbering of 2026-12-15, when this
    was panel (b) of Supplementary Table S7.
    """
    table = pd.read_csv(output / "within_person.csv")
    for language, index in (("en", 0), ("zh", 1)):
        lines = []
        for _, row in table.iterrows():
            cells = [
                LABELS[row["outcome"]][index],
                _change(row, "elderly"),
                _change(row, "student"),
                _p(row["interaction_p_holm"]),
                _mad(row, "elderly"),
                _mad(row, "student"),
                _p(row["mad_p_holm"]),
                _icc(row, "elderly"),
                _icc(row, "student"),
            ]
            lines.append(" & ".join(cells) + "\\\\")
        (output / f"table_s7_within_rows_{language}.tex").write_text(
            "% generated by fusion.analysis.cohort_cycle.within_person_report\n"
            + "\n".join(lines)
            + "\n"
        )


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["tables"]:
        write_tables()
    else:
        main()

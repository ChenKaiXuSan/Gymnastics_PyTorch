"""Measurement checks for the cohort assessment (2026-12-15).

Now Supplementary Tables S19c and S20b; file and manifest names keep the
numbering of 2026-12-15 (S7c and S8b).

1. Between-group check against the private two-view reference (called the
   same-source reference until 2026-12-16): the
   prespecified cohort mixed model is refitted on the descriptors of our
   model and of the reference over the same native-time cycles, and each
   pose source's per-participant bias (prediction minus reference, mean
   over cycles) is compared between the cohorts (difference of cohort
   means, person-bootstrap 95% CI, person-label permutation p).
2. Within-person precision of our model's descriptors: standard error of
   measurement (pooled within-participant SD across cycles), MDC95 for one
   cycle and for the mean of seven cycles, and the number of cycles for an
   ICC of 0.8 by the Spearman-Brown formula.
3. Cohort effects of the primary analysis in physical units.

Run: PYTHONPATH=src python -m fusion.analysis.cohort_cycle.assessment_report
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .cohorts import sha256_file
from .statistics import COHORT_TERM, fit_mixed_effect

RUN_ROOT = Path("local/runs/cohort_cycle/v1_2")
MEASUREMENT = Path(
    "local/runs/paper_revision/scientific_reports_20261031/gymnastics/"
    "native_measurement/cycles.csv"
)
PERSONS = RUN_ROOT / "features_fused" / "person_features.csv"
CYCLES = RUN_ROOT / "features_fused" / "cycle_features.csv"
CORE = RUN_ROOT / "statistics" / "core_mixed_models.csv"
WITHIN = RUN_ROOT / "within_person" / "within_person.csv"
OUTPUT = RUN_ROOT / "assessment"

# measurement descriptor -> (cohort-analysis outcome, log scale)
MEASURED = {
    "rom_deg": ("trunk_axial_rotation_rom", False),
    "speed_p95_deg_s": ("angular_speed_p95", True),
    "log_jerk": ("log_dimensionless_angular_jerk", False),
}
SOURCES = ("model", "face", "side", "rule")
PRECISION = {
    "trunk_axial_rotation_rom": np.degrees,
    "angular_speed_p95": np.degrees,
    "trunk_tilt_p95": np.degrees,
    "log_dimensionless_angular_jerk": lambda values: values,
}
PERMUTATIONS = 10_000
BOOTSTRAP = 10_000
SEED = 20261215


def _effect_in_units(effect: float, log_scale: bool, to_units=None) -> float:
    if log_scale:
        return 100.0 * float(np.expm1(effect))
    return float(to_units(effect)) if to_units else float(effect)


def _measurement_cycles() -> pd.DataFrame:
    cycles = pd.read_csv(MEASUREMENT)
    cycles = cycles.loc[cycles["protocol"] == "native"].copy()
    persons = pd.read_csv(PERSONS).set_index("person_id")
    cycles["person_id"] = cycles["subject"].astype(int)
    cycles["cohort"] = cycles["person_id"].map(persons["cohort"])
    cycles["outer_fold"] = cycles["person_id"].map(persons["outer_fold"])
    if cycles[["cohort", "outer_fold"]].isna().any().any():
        raise ValueError("measurement cycles without cohort or fold")
    order = cycles.groupby("person_id")["cycle"].rank(method="dense") - 1
    count = cycles.groupby("person_id")["cycle"].transform("nunique")
    cycles["normalized_cycle_position"] = np.where(count > 1, order / (count - 1), 0.0)
    return cycles


def group_versus_reference(cycles: pd.DataFrame) -> pd.DataFrame:
    rows = []
    model = cycles.loc[cycles["variant"] == "model"]
    for descriptor, (outcome, log_scale) in MEASURED.items():
        for label, column in (("model", descriptor), ("reference", f"{descriptor}_reference")):
            table = model.rename(columns={column: "_value"})[
                ["person_id", "cohort", "outer_fold", "normalized_cycle_position", "_value"]
            ]
            fit = fit_mixed_effect(table, "_value", log_transform=log_scale)
            rows.append(
                {
                    "descriptor": descriptor,
                    "source": label,
                    "unit": "percent" if log_scale else descriptor.split("_")[-1],
                    "effect": _effect_in_units(fit["cohort_effect"], log_scale),
                    "ci_low": _effect_in_units(fit["cohort_ci_low"], log_scale),
                    "ci_high": _effect_in_units(fit["cohort_ci_high"], log_scale),
                    "p_value": fit["cohort_p_value"],
                    "standardized": fit["cohort_effect_standardized"],
                    "random_structure": fit["random_structure"],
                    "n_people": fit["n_people"],
                    "n_cycles": fit["n_cycles"],
                }
            )
    return pd.DataFrame(rows)


def differential_bias(cycles: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for descriptor in MEASURED:
        for source in SOURCES:
            part = cycles.loc[cycles["variant"] == source]
            people = part.groupby(["person_id", "cohort"])[f"{descriptor}_bias"].mean().reset_index()
            values = people[f"{descriptor}_bias"].to_numpy()
            labels = people["cohort"].to_numpy()
            elderly, student = values[labels == "elderly"], values[labels == "student"]
            observed = elderly.mean() - student.mean()
            exceed = 0
            for _ in range(PERMUTATIONS):
                shuffled = rng.permutation(labels)
                difference = values[shuffled == "elderly"].mean() - values[shuffled == "student"].mean()
                exceed += abs(difference) >= abs(observed)
            boot = np.array(
                [
                    rng.choice(elderly, len(elderly)).mean() - rng.choice(student, len(student)).mean()
                    for _ in range(BOOTSTRAP)
                ]
            )
            low, high = np.quantile(boot, [0.025, 0.975])
            rows.append(
                {
                    "descriptor": descriptor,
                    "source": source,
                    "elderly_bias": elderly.mean(),
                    "student_bias": student.mean(),
                    "difference": observed,
                    "ci_low": low,
                    "ci_high": high,
                    "p_value": (exceed + 1) / (PERMUTATIONS + 1),
                    "n_elderly": len(elderly),
                    "n_student": len(student),
                }
            )
    return pd.DataFrame(rows)


def precision() -> pd.DataFrame:
    cycles = pd.read_csv(CYCLES)
    cycles = cycles.loc[cycles["eligible"].astype(bool)]
    within = pd.read_csv(WITHIN).set_index("outcome")
    rows = []
    for outcome, to_units in PRECISION.items():
        values = cycles.assign(_v=to_units(cycles[outcome].to_numpy(dtype=float)))
        squares = values.groupby("person_id")["_v"].apply(lambda s: float(((s - s.mean()) ** 2).sum())).sum()
        sem = float(np.sqrt(squares / (len(values) - values["person_id"].nunique())))
        mdc = 1.96 * np.sqrt(2.0) * sem
        row = {"outcome": outcome, "sem": sem, "mdc95_one_cycle": mdc, "mdc95_mean_of_seven": mdc / np.sqrt(7.0)}
        for cohort in ("elderly", "student"):
            icc = float(within.loc[outcome, f"{cohort}_icc"])
            row[f"{cohort}_icc"] = icc
            row[f"{cohort}_cycles_for_icc_0_8"] = int(np.ceil(0.8 * (1 - icc) / (icc * 0.2)))
        rows.append(row)
    return pd.DataFrame(rows)


def physical_effects() -> pd.DataFrame:
    core = pd.read_csv(CORE).set_index("outcome")
    rows = []
    for outcome in core.index:
        log_scale = core.loc[outcome, "transform"] == "log"
        to_units = np.degrees if outcome in ("trunk_axial_rotation_rom", "trunk_tilt_p95") else None
        rows.append(
            {
                "outcome": outcome,
                "unit": "percent" if log_scale else ("deg" if to_units else "native"),
                **{
                    key: _effect_in_units(core.loc[outcome, column], log_scale, to_units)
                    for key, column in (("effect", "cohort_effect"), ("ci_low", "cohort_ci_low"), ("ci_high", "cohort_ci_high"))
                },
                "standardized": core.loc[outcome, "cohort_effect_standardized"],
                "p_holm": core.loc[outcome, "cohort_p_holm"],
            }
        )
    return pd.DataFrame(rows)


def main(output: Path = OUTPUT) -> None:
    if output.exists():
        raise FileExistsError(f"output exists: {output}")
    cycles = _measurement_cycles()
    staging = output.with_name(output.name + ".tmp")
    staging.mkdir(parents=True)
    tables = {
        "group_vs_reference.csv": group_versus_reference(cycles),
        "differential_bias.csv": differential_bias(cycles),
        "precision.csv": precision(),
        "physical_effects.csv": physical_effects(),
    }
    for name, table in tables.items():
        table.to_csv(staging / name, index=False)
    inputs = [MEASUREMENT, PERSONS, CYCLES, CORE, WITHIN]
    manifest = {
        "purpose": "measurement checks for the cohort assessment (Supplementary Tables S7c and S8b)",
        "date": "2026-12-15",
        "permutations": PERMUTATIONS,
        "bootstrap": BOOTSTRAP,
        "seed": SEED,
        "reference": "private same-source reference (triangulated from the two input videos)",
        "inputs": {str(path): sha256_file(path) for path in inputs},
        "outputs": {name: sha256_file(staging / name) for name in tables},
    }
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=1))
    staging.rename(output)


def _fmt(value: float, digits: int, signed: bool = True) -> str:
    text = f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"
    if float(text) == 0:
        text = f"{0:.{digits}f}"
    return text.replace("-", "$-$").replace("+", "$+$")


def _cell(value: float, low: float, high: float, digits: int, unit: str = "") -> str:
    return (
        f"\\makecell{{{_fmt(value, digits)}{unit}\\\\[-1pt]"
        f"[{_fmt(low, digits, False)}, {_fmt(high, digits, False)}]}}"
    )


LABELS_S8 = {
    "rom_deg": ("Axial rotation range ($^{\\circ}$)", "轴向旋转范围（$^{\\circ}$）"),
    "speed_p95_deg_s": ("Angular speed, P95$^{\\ddagger}$", "角速度，P95$^{\\ddagger}$"),
    "log_jerk": ("Log dimensionless jerk", "对数无量纲急动度"),
}
LABELS_S7C = {
    "trunk_axial_rotation_rom": ("Axial rotation range ($^{\\circ}$)", "轴向旋转范围（$^{\\circ}$）"),
    "angular_speed_p95": ("Angular speed, P95 ($^{\\circ}$/s)", "角速度，P95（$^{\\circ}$/s）"),
    "trunk_tilt_p95": ("Trunk tilt, P95 ($^{\\circ}$)", "躯干倾斜，P95（$^{\\circ}$）"),
    "log_dimensionless_angular_jerk": ("Log dimensionless jerk", "对数无量纲急动度"),
}


def write_tables(output: Path = OUTPUT) -> None:
    """Write the rows of Supplementary Tables S19(c) and S20(b) in both languages (files named S7c, S8b)."""
    group = pd.read_csv(output / "group_vs_reference.csv").set_index(["descriptor", "source"])
    bias = pd.read_csv(output / "differential_bias.csv").set_index(["descriptor", "source"])
    prec = pd.read_csv(output / "precision.csv").set_index("outcome")
    header = "% generated by fusion.analysis.cohort_cycle.assessment_report\n"
    for language, index in (("en", 0), ("zh", 1)):
        rows = []
        for descriptor in MEASURED:
            percent = descriptor == "speed_p95_deg_s"
            digits = 1 if percent else 2
            cells = [LABELS_S8[descriptor][index]]
            for source in ("model", "reference"):
                r = group.loc[(descriptor, source)]
                cells.append(_cell(r["effect"], r["ci_low"], r["ci_high"], digits, "\\%" if percent else ""))
            for source in SOURCES:
                r = bias.loc[(descriptor, source)]
                cells.append(_cell(r["difference"], r["ci_low"], r["ci_high"], 2))
            rows.append(" & ".join(cells) + "\\\\")
        (output / f"table_s8b_rows_{language}.tex").write_text(header + "\n".join(rows) + "\n")
        rows = []
        for outcome, labels in LABELS_S7C.items():
            r = prec.loc[outcome]
            cells = [
                labels[index],
                _fmt(r["sem"], 2, False),
                _fmt(r["mdc95_one_cycle"], 2, False),
                _fmt(r["mdc95_mean_of_seven"], 2, False),
                str(int(r["elderly_cycles_for_icc_0_8"])),
                str(int(r["student_cycles_for_icc_0_8"])),
            ]
            rows.append(" & ".join(cells) + "\\\\")
        (output / f"table_s7c_rows_{language}.tex").write_text(header + "\n".join(rows) + "\n")


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["tables"]:
        write_tables()
    else:
        main()

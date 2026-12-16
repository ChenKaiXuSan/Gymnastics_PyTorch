"""Cohort comparison by side-camera layout (post-hoc sensitivity, 2026-12-15).

Not reported in the manuscript (author decision of 2026-12-15); kept so the
overlap of cohort and camera layout can be examined.

The side camera stood on the participant's left for all older adults and
14 students (layout 0) and on the right for the other 43 students
(layout 1), so cohort and layout overlap. This refits the prespecified
cycle-level mixed models

1. on layout 0 only (80 older adults versus 14 students), and
2. on all participants with layout as an extra fixed effect,

for each pose source, with Holm correction over the eight descriptors
within each source. Transforms follow the primary analysis.

Run: PYTHONPATH=src python -m fusion.analysis.cohort_cycle.layout_sensitivity
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .cohorts import sha256_file
from .features import CORE_OUTCOMES
from .multiplicity import holm_adjust
from .statistics import (
    COHORT_TERM,
    CYCLE_TERM,
    _fit_model,
    fit_mixed_effect,
)

RUN_ROOT = Path("local/runs/cohort_cycle/v1_2")
EXTRINSICS = Path("local/runs/analysis/extrinsics/estimated_extrinsics.json")
SESSIONS = Path("local/runs/analysis/calibration_check_20261215/sessions.json")
SOURCES = {
    "ours": "features_fused",
    "face": "features_face",
    "side": "features_side",
    "deterministic": "features_deterministic",
}
LAYOUT_TERM = "C(layout)[T.1]"


def _layouts() -> pd.Series:
    persons = json.loads(EXTRINSICS.read_text())["persons"]
    layout = pd.Series(
        {int(key): int(value["rig_cluster"]) for key, value in persons.items()},
        name="layout",
    )
    sessions = json.loads(SESSIONS.read_text())
    check = pd.Series(
        {int(key): int(value["rig_cluster"]) for key, value in sessions.items()}
    )
    common = layout.index.intersection(check.index)
    if not (layout[common] == check[common]).all():
        raise ValueError("layout labels disagree between extrinsics and sessions")
    return layout


def _log_outcomes() -> set[str]:
    core = pd.read_csv(RUN_ROOT / "statistics" / "core_mixed_models.csv")
    return set(core.loc[core["transform"] == "log", "outcome"])


def _fit_layout_adjusted(
    cycles: pd.DataFrame, outcome: str, log_transform: bool
) -> dict[str, object]:
    data = cycles[
        ["person_id", "cohort", "normalized_cycle_position", "outer_fold",
         "layout", outcome]
    ].dropna().copy()
    data[CYCLE_TERM] = data["normalized_cycle_position"].astype(float) - 0.5
    values = data[outcome].astype(float)
    data["_model_outcome"] = np.log(values) if log_transform else values
    formula = (
        "_model_outcome ~ C(cohort, Treatment(reference='student'))"
        f" * {CYCLE_TERM} + C(outer_fold) + C(layout)"
    )
    random_structure = "random_intercept_slope"
    try:
        result = _fit_model(data, formula, re_formula=f"~{CYCLE_TERM}")
        covariance = np.asarray(result.cov_re)
        if (
            not bool(result.converged)
            or np.min(np.linalg.eigvalsh(covariance)) <= 1e-8
        ):
            raise ValueError("singular or unconverged")
    except (ValueError, np.linalg.LinAlgError):
        result = _fit_model(data, formula, re_formula="1")
        random_structure = "random_intercept"
    confidence = result.conf_int()
    sd = float(data["_model_outcome"].std(ddof=1))
    effect = float(result.params[COHORT_TERM])
    return {
        "outcome": outcome,
        "transform": "log" if log_transform else "identity",
        "formula": formula,
        "random_structure": random_structure,
        "converged": bool(result.converged),
        "n_people": int(data["person_id"].nunique()),
        "n_cycles": int(len(data)),
        "cohort_effect": effect,
        "cohort_effect_standardized": effect / sd if sd > 0 else float("nan"),
        "cohort_ci_low": float(confidence.loc[COHORT_TERM, 0]),
        "cohort_ci_high": float(confidence.loc[COHORT_TERM, 1]),
        "cohort_p_value": float(result.pvalues[COHORT_TERM]),
        "layout_effect": float(result.params[LAYOUT_TERM]),
        "layout_ci_low": float(confidence.loc[LAYOUT_TERM, 0]),
        "layout_ci_high": float(confidence.loc[LAYOUT_TERM, 1]),
        "layout_p_value": float(result.pvalues[LAYOUT_TERM]),
        "model_outcome_sd": sd,
    }


def _holm(rows: list[dict[str, object]], key: str, out: str) -> None:
    adjusted = holm_adjust(np.asarray([float(row[key]) for row in rows]))
    for row, value in zip(rows, adjusted, strict=True):
        row[out] = float(value)


def main(output: Path = RUN_ROOT / "layout_sensitivity") -> None:
    if output.exists():
        raise FileExistsError(f"output exists: {output}")
    layout = _layouts()
    log_set = _log_outcomes()
    left_rows: list[dict[str, object]] = []
    adjusted_rows: list[dict[str, object]] = []
    medians: list[pd.DataFrame] = []
    inputs: dict[str, str] = {}
    for source, folder in SOURCES.items():
        path = RUN_ROOT / folder / "cycle_features.csv"
        inputs[str(path)] = sha256_file(path)
        cycles = pd.read_csv(path)
        cycles = cycles.loc[cycles["eligible"].astype(bool)].copy()
        cycles["layout"] = cycles["person_id"].map(layout)
        if cycles["layout"].isna().any():
            raise ValueError(f"{source}: participants without a layout label")
        left = cycles.loc[cycles["layout"] == 0]
        source_left, source_adjusted = [], []
        for outcome in CORE_OUTCOMES:
            row = fit_mixed_effect(
                left, outcome, log_transform=outcome in log_set
            )
            source_left.append({"source": source, "subset": "layout0", **row})
            source_adjusted.append(
                {
                    "source": source,
                    "subset": "all_layout_adjusted",
                    **_fit_layout_adjusted(cycles, outcome, outcome in log_set),
                }
            )
        _holm(source_left, "cohort_p_value", "cohort_p_holm_within_source")
        _holm(source_adjusted, "cohort_p_value", "cohort_p_holm_within_source")
        left_rows += source_left
        adjusted_rows += source_adjusted
        person = (
            cycles.groupby(["person_id", "cohort", "layout"])[list(CORE_OUTCOMES)]
            .median()
            .groupby(["cohort", "layout"])
            .median()
            .reset_index()
        )
        person.insert(0, "source", source)
        person.insert(
            3,
            "n_people",
            cycles.groupby(["cohort", "layout"])["person_id"].nunique().values,
        )
        medians.append(person)
    staging = output.with_name(output.name + ".tmp")
    staging.mkdir(parents=True)
    pd.DataFrame(left_rows).to_csv(staging / "layout0_mixed_models.csv", index=False)
    pd.DataFrame(adjusted_rows).to_csv(
        staging / "layout_adjusted_mixed_models.csv", index=False
    )
    pd.concat(medians).to_csv(staging / "person_medians_by_layout.csv", index=False)
    manifest = {
        "purpose": "post-hoc sensitivity of the cohort comparison to side-camera layout",
        "date": "2026-12-15",
        "layout_source": str(EXTRINSICS),
        "layout_check": str(SESSIONS),
        "log_outcomes": sorted(log_set),
        "inputs": inputs,
        "outputs": {
            name: sha256_file(staging / name)
            for name in sorted(p.name for p in staging.iterdir())
        },
    }
    (staging / "manifest.json").write_text(json.dumps(manifest, indent=1))
    staging.rename(output)


if __name__ == "__main__":
    main()

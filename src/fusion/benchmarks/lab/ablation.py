"""Module ablations of the paper's Table 3 on the laboratory takes (post hoc).

Protocol: ``docs/research/lab_validation_protocol_2026-12-14.md``, item 27.
Nothing is trained or scored here. The module collects the corruption sweeps
(``external-published corruption --dataset lab``, levels 0, 1 and 2) of the
six ablations and of the full model for two sets of weights:

* leave-one-participant-out: ``benchmark-lab loso train --variant
  ablation_<preset>`` (the saved configuration of the private ablation run,
  about 450 updates), compared with the label-free laboratory model;
* private-fold weights: the five fold models of each private ablation run
  predict every participant without retraining, compared with the private
  fold models of the full model.

Each row is the ablation minus the full model of the same set of weights on
the same corrupted windows (positive = the component helps), per participant,
with the mean, its 95 % t interval and the number of participants with the
lower full-model error. The residual row is the optical-axis prior alone
minus the full model (item 23). Five participants allow no test.

    python -m fusion external-published corruption --dataset lab --checkpoint best \
        --run local/runs/cycle_aware/lab_transfer_gymnastics_v1_2_no_film_5fold_seed0 \
        --folds-dir src/configs/fusion/folds/lab_transfer --variants model
    python -m fusion benchmark-lab ablation
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from common.paths import PROJECT_ROOT

from .robustness import PARTICIPANTS, PUBLISHED, _interval, paired_difference, participant_errors

OUTPUT = PROJECT_ROOT / "local" / "runs" / "lab_validation" / "results" / "ablation"
LEVELS = (0.0, 1.0, 2.0)
#: Preset -> row label of the paper's Table 3, in its order.
ROWS = {
    "pose_only": "Motion branches and FiLM", "no_film": "FiLM conditioning", "no_cross_view": "Cross-view attention",
    "no_long_motion": "Long-motion branch", "no_short_motion": "Short-motion branch", "no_phase": "Phase encoding",
}
RESIDUAL = "Residual"
#: key: (label, run of the full model, run of an ablation) below ``external_published/corruption``.
SETS = {
    "loso": ("Leave-one-participant-out", "lab_v1_1_equal_reliability_loso_seed0", "lab_v1_2_{preset}_loso_seed0"),
    "transfer": ("Private-fold weights", "lab_transfer_gymnastics_v1_1_equal_reliability_5fold_seed0", "lab_transfer_gymnastics_v1_2_{preset}_5fold_seed0_best"),
}


def level_errors(run: str, level: float, variant: str = "model", *, root: Path = PUBLISHED) -> dict[str, float] | None:
    """Error (mm) per participant of one run at one corruption level, or ``None`` when it was not scored."""
    path = root / "corruption" / run / f"level_{level:g}_{variant}.json"
    return participant_errors(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else None


def validate_summary(result: Mapping[str, Any], levels: Sequence[float] = LEVELS) -> None:
    """Reject incomplete or stale summaries before exporting either language."""
    expected = {RESIDUAL, *ROWS.values()}
    for key, (_, full_run, pattern) in SETS.items():
        block = result["sets"].get(key, {})
        rows = block.get("rows", [])
        if {row["row"] for row in rows} != expected or len(rows) != len(expected):
            raise ValueError(f"{key}: expected the residual and all six ablations")
        for row in rows:
            run = full_run if row["row"] == RESIDUAL else pattern.format(preset=row["preset"])
            if row["run"] != run:
                raise ValueError(f"{key}: expected {run}, got {row['run']}")
            for level in levels:
                diff = row["levels"].get(f"{level:g}", {}).get("difference")
                if not diff or set(diff["values"]) != set(PARTICIPANTS):
                    raise ValueError(f"{run} level {level:g}: expected all five paired participants")


def collect(*, root: Path = PUBLISHED, levels: Sequence[float] = LEVELS, allow_partial: bool = False) -> dict[str, Any]:
    """Both sets of weights: the full model per level and one paired difference per row and level."""
    result: dict[str, Any] = {"levels": list(levels), "difference": "ablation minus full model (mm); positive = the component helps", "sets": {}}
    missing = []
    if not allow_partial:
        for _, full_run, pattern in SETS.values():
            runs = [(full_run, "model"), (full_run, "rule")]
            runs.extend((pattern.format(preset=p), "model") for p in ROWS)
            for run, variant in runs:
                for level in levels:
                    path = root / "corruption" / run / f"level_{level:g}_{variant}.json"
                    if not path.is_file():
                        missing.append(str(path))
        if missing:
            raise FileNotFoundError("Missing ablation inputs:\n" + "\n".join(missing))
    for key, (label, full_run, pattern) in SETS.items():
        full = {level: level_errors(full_run, level, root=root) for level in levels}
        if any(errors is None for errors in full.values()):
            continue
        block: dict[str, Any] = {"label": label, "full_model_run": full_run, "rows": [],
                                 "full_model": {f"{level:g}": {"participants_mm": errors, "mean_mm": float(np.mean(list(errors.values()))), "sd_mm": float(np.std(list(errors.values())))} for level, errors in full.items()}}
        candidates = [(RESIDUAL, None, full_run, "rule"), *[(row, preset, pattern.format(preset=preset), "model") for preset, row in ROWS.items()]]
        for row, preset, run, variant in candidates:
            removed = {level: level_errors(run, level, variant, root=root) for level in levels}
            if any(errors is None for errors in removed.values()):
                continue
            block["rows"].append({"row": row, "preset": preset, "run": run, "levels": {
                f"{level:g}": {"mean_mm": float(np.mean(list(removed[level].values()))), "difference": paired_difference(removed[level], full[level])} for level in levels}})
        result["sets"][key] = block
    if not allow_partial:
        validate_summary(result, levels)
    return result


def table(result: Mapping[str, Any]) -> str:
    """Markdown table: per set of weights the full model and every removed component at each level."""
    levels = [f"{level:g}" for level in result["levels"]]
    header = "| Weights | Removed | " + " | ".join(f"Level {level}: change [95% CI] | Model lower" for level in levels) + " | Participants at level 2 (" + ", ".join(PARTICIPANTS.values()) + ") |"
    lines = ["Module ablations on the laboratory takes (PA-MPJPE, 12 joints, mm; ablation minus full model, positive = the component helps).", "", header, "|---|---|" + "---|---|" * len(levels) + "---|"]
    for block in result["sets"].values():
        lines.append(f"| {block['label']} | Final model (mm) | " + " | ".join(f"{block['full_model'][level]['mean_mm']:.1f} ± {block['full_model'][level]['sd_mm']:.1f} | " for level in levels) + " | |")
        for row in block["rows"]:
            cells = []
            for level in levels:
                difference = row["levels"][level]["difference"]
                cells.append(f"{_interval(difference)} | {difference['participants_positive']}/{difference['participants']}")
            last = row["levels"][levels[-1]]["difference"]["values"]
            lines.append(f"| {block['label']} | {row['row']} | " + " | ".join(cells) + " | " + ", ".join(f"{last.get(subject, float('nan')):+.2f}" for subject in PARTICIPANTS) + " |")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(list(argv) if argv is not None else None)
    result = collect()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (args.output / "table.md").write_text(table(result), encoding="utf-8")
    print(table(result))
    print(f"[lab/ablation] {args.output / 'summary.json'}")
    return 0

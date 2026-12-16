"""Robustness analyses of the paper's Fig. 2b and 2c on the laboratory takes (post hoc).

The figure was Fig. 3 until 2026-12-16; the protocol and the results document
of that time call the two analyses Fig. 3a-c and Fig. 3d (later 3e).

Protocol: ``docs/research/lab_validation_protocol_2026-12-14.md``, item 23.
Both analyses evaluate finished models; nothing is trained here.

* Synthetic corruption (Fig. 2b): ``external-published corruption`` at the
  levels 0, 0.5, 1 and 2 for the full model and for the optical-axis prior
  alone (variant ``rule``), with three sets of weights: the
  leave-one-participant-out models (primary), their 600-epoch versions and the
  private fold models (every model predicts all five participants; errors are
  averaged over the models).
* Real estimator failures (Fig. 2c): ``external-published analysis --what
  failures`` with the same three sets of weights (item 25 of the protocol
  added the second and the third).

Five participants allow no test: every row gives the participants' values, the
mean paired difference (prior alone minus full model; positive = the residual
helps) with its 95 % t interval, and the participants with the lower model
error.

    python -m fusion benchmark-lab robustness
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from common.paths import PROJECT_ROOT

PUBLISHED = PROJECT_ROOT / "local" / "runs" / "external_published"
OUTPUT = PROJECT_ROOT / "local" / "runs" / "lab_validation" / "results" / "robustness"
LEVELS = (0.0, 0.5, 1.0, 2.0)
PARTICIPANTS = {"9001": "P01", "9002": "P02", "9003": "P03", "9004": "P04", "9005": "P05"}
# key: (label, run directory under local/runs/external_published/{corruption,analysis})
SETS = {
    "loso": ("Leave-one-participant-out", "lab_v1_1_equal_reliability_loso_seed0"),
    "matched": ("Leave-one-participant-out, 600 epochs", "lab_v1_1_equal_reliability_loso_matched_seed0"),
    "transfer": ("Private-fold weights", "lab_transfer_gymnastics_v1_1_equal_reliability_5fold_seed0"),
}
# Rows of Fig. 2c: label -> strata pooled by frames.
FAILURE_ROWS = (
    ("All frames", (("view_disagreement", "0-50 %"), ("view_disagreement", "50-90 %"), ("view_disagreement", "90-99 %"), ("view_disagreement", "99-100 %"))),
    ("View disagreement, top 1%", (("view_disagreement", "99-100 %"),)),
    ("One view: limb > 60 deg off", (("gross_limb", "face"), ("gross_limb", "side"))),
    ("Worse view > 2x better", (("view_ratio", "> 2x"),)),
    ("Both views: limb > 60 deg off", (("gross_limb", "both"),)),
)
MIN_FRAMES = 10  # participants with fewer frames in a row are left out of its paired difference
MODELS_PER_FRAME = {"transfer": 5}  # every private fold model predicts every frame, so its frames count five times


def participant_errors(payload: Mapping[str, Any]) -> dict[str, float]:
    """Error (mm) per participant, averaged over the fold models that predicted the participant."""
    values: dict[str, list[float]] = defaultdict(list)
    for fold in payload["folds"]:
        for subject, row in fold["per_subject"].items():
            values[subject].append(1000.0 * row["pa_mpjpe"])
    return {subject: float(np.mean(v)) for subject, v in sorted(values.items())}


def paired_difference(first: Mapping[str, float], second: Mapping[str, float]) -> dict[str, Any] | None:
    """``first - second`` over the shared participants with the 95 % t interval of the mean."""
    from scipy import stats

    shared = sorted(set(first) & set(second))
    differences = np.array([first[s] - second[s] for s in shared], dtype=float)
    if len(differences) == 0:
        return None
    result: dict[str, Any] = {"estimate": float(differences.mean()), "participants": int(len(differences)), "participants_positive": int((differences > 0).sum()), "values": {s: float(d) for s, d in zip(shared, differences)}}
    if len(differences) >= 2:
        half = float(stats.t.ppf(0.975, len(differences) - 1) * differences.std(ddof=1) / np.sqrt(len(differences)))
        result["ci95"] = [float(differences.mean() - half), float(differences.mean() + half)]
    return result


def sweep(run: str, *, root: Path = PUBLISHED, levels: Sequence[float] = LEVELS) -> list[dict[str, Any]]:
    """One row per corruption level: both variants per participant and their paired difference."""
    rows = []
    for level in levels:
        files = {variant: root / "corruption" / run / f"level_{level:g}_{variant}.json" for variant in ("model", "rule")}
        if not all(path.exists() for path in files.values()):
            continue
        errors = {variant: participant_errors(json.loads(path.read_text(encoding="utf-8"))) for variant, path in files.items()}
        row: dict[str, Any] = {"level": level, "difference_rule_minus_model": paired_difference(errors["rule"], errors["model"])}
        for variant, values in errors.items():
            numbers = np.array(list(values.values()))
            row[variant] = {"participants_mm": values, "mean_mm": float(numbers.mean()), "sd_mm": float(numbers.std())}
        rows.append(row)
    return rows


def failures(run: str, *, root: Path = PUBLISHED, models_per_frame: int = 1) -> list[dict[str, Any]] | None:
    """Rows of Fig. 2c for one run: frame share, frame-mean difference and the participants' paired difference.

    ``models_per_frame``: how many models predicted every frame; frame counts and
    the ``MIN_FRAMES`` rule refer to distinct frames.
    """
    path = root / "analysis" / run / "failures.json"
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    strata = {(s["stratum"], s["level"]): s for s in payload["strata"]}
    rows = []
    for label, keys in FAILURE_ROWS:
        members = [strata[key] for key in keys if key in strata]
        frames = sum(m["frames"] for m in members)
        row: dict[str, Any] = {"row": label, "frames": int(frames // models_per_frame), "frame_share": float(frames / payload["frames"]) if payload["frames"] else 0.0}
        if frames:
            row["diff_mm"] = float(sum(m["diff_mm"] * m["frames"] for m in members) / frames)
            totals: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
            for m in members:
                for subject, values in m.get("per_subject", {}).items():
                    totals[subject][0] += values["diff_mm"] * values["frames"]
                    totals[subject][1] += values["frames"]
            means = {subject: total / count for subject, (total, count) in totals.items() if count >= MIN_FRAMES * models_per_frame}
            row["participants"] = paired_difference(means, {subject: 0.0 for subject in means})
        rows.append(row)
    return rows


def collect(*, root: Path = PUBLISHED) -> dict[str, Any]:
    result: dict[str, Any] = {"levels": list(LEVELS), "difference": "prior alone minus full model (mm); positive = the residual helps", "sweeps": {}, "failures": {}}
    for key, (label, run) in SETS.items():
        rows = sweep(run, root=root)
        if rows:
            result["sweeps"][key] = {"label": label, "run": run, "rows": rows}
    for key, (label, run) in SETS.items():
        rows = failures(run, root=root, models_per_frame=MODELS_PER_FRAME.get(key, 1))
        if rows is not None:
            result["failures"][key] = {"label": label, "run": run, "rows": rows}
    return result


def _interval(difference: Mapping[str, Any] | None) -> str:
    if not difference:
        return "n/a"
    if "ci95" not in difference:
        return f"{difference['estimate']:+.2f}"
    return f"{difference['estimate']:+.2f} [{difference['ci95'][0]:+.2f}, {difference['ci95'][1]:+.2f}]"


def table(result: Mapping[str, Any]) -> str:
    """Markdown tables of both analyses."""
    lines = ["Error under test-time corruption (PA-MPJPE, 12 joints, mm; mean and SD over the five participants).", "",
             "| Weights | Level | Full model | Prior alone | Prior minus model [95% CI] | Model lower | " + " | ".join(PARTICIPANTS.values()) + " |", "|---|---|---|---|---|---|" + "---|" * len(PARTICIPANTS)]
    for block in result["sweeps"].values():
        for row in block["rows"]:
            difference = row["difference_rule_minus_model"]
            values = " | ".join(f"{difference['values'].get(subject, float('nan')):+.2f}" for subject in PARTICIPANTS)
            lines.append(f"| {block['label']} | {row['level']:g} | {row['model']['mean_mm']:.1f} ± {row['model']['sd_mm']:.1f} | {row['rule']['mean_mm']:.1f} ± {row['rule']['sd_mm']:.1f} | {_interval(difference)} | {difference['participants_positive']}/{difference['participants']} | {values} |")
    if result.get("failures"):
        lines += ["", "Real estimator failures on uncorrupted frames (participants: those with at least 10 such frames).", "",
                  "| Weights | Frames | Share of frames | Prior minus model, frame mean (mm) | Participants | Participant mean [95% CI] | Model lower |", "|---|---|---|---|---|---|---|"]
        for block in result["failures"].values():
            for row in block["rows"]:
                if not row["frames"]:
                    lines.append(f"| {block['label']} | {row['row']} | 0.0% | no such frames | 0 | n/a | n/a |")
                    continue
                people = row.get("participants")
                lines.append(f"| {block['label']} | {row['row']} | {100 * row['frame_share']:.1f}% | {row['diff_mm']:+.2f} | {people['participants'] if people else 0} | {_interval(people)} | {str(people['participants_positive']) + '/' + str(people['participants']) if people else 'n/a'} |")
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
    print(f"[lab/robustness] {args.output / 'summary.json'}")
    return 0

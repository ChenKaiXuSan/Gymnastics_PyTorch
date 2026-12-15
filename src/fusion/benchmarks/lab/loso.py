"""Leave-one-participant-out training on the laboratory takes.

Post hoc addition to the frozen protocol (deviations log, 20). The primary
analysis and the comparators score models trained on the private recordings
(transfer). Here the laboratory takes are a dataset of their own
(``data=lab``, :mod:`fusion.data.lab`) with the split every other dataset of
the paper has: five participant-disjoint folds, test = one participant,
validation = the next one, training = the other three. Every method is
trained per fold with the recipe it has on the other datasets and scored by
the commands that produce the other columns of the main table:

    python -m fusion benchmark-lab loso train --variant label_free --fold fold_01
    python -m fusion external-published model --dataset lab --run <sweep> --joints comparison12
    python -m fusion external-published canonpose --dataset lab --stage all --mode canonical_average --joints comparison12
    python -m fusion external-published mhformer|mdvpose|videopose3d-trained --dataset lab --stage all --mode procrustes_average --joints comparison12
    python -m fusion deterministic-protocol --dataset lab --joints comparison12
    python -m fusion benchmark-lab loso report

The full model is trained with the saved configuration of the private fold
runs; only the data block names the laboratory takes. The reference-supervised
variant differs from it in the three settings in which the paper's
reference-supervised runs differ from its label-free runs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from common.paths import PROJECT_ROOT

from .takes import BY_SUBJECT

#: Saved configuration of the paper's private fold runs (identical across the folds apart from the fold file).
RECIPE = PROJECT_ROOT / "local/runs/cycle_aware/gymnastics_v1_1_equal_reliability_5fold_seed0/fold_01/config.yaml"
OUTPUT_ROOT = "local/runs/cycle_aware"
FOLDS_DIR = "src/configs/fusion/folds/lab"
#: Variant -> (sweep name, settings that differ from the label-free recipe).
VARIANTS: dict[str, tuple[str, dict[str, Any]]] = {
    "label_free": ("lab_v1_1_equal_reliability_loso_seed0", {}),
    "refsup": ("lab_v1_1_refsup_loso_seed0", {"model": {"reliability": {"enabled": True}}, "data": {"train_with_reference": True}, "loss": {"recovery": {"target": "reference"}}}),
    # Sensitivity: the private fold runs make about 5,400 updates in 50 epochs (108 batches each); three
    # laboratory participants give 9 batches, so 600 epochs make the same number of updates.
    "label_free_matched": ("lab_v1_1_equal_reliability_loso_matched_seed0", {"trainer": {"max_epochs": 600}}),
}
EXTERNAL = PROJECT_ROOT / "local/runs/external_published"
#: Row -> (label, 3D targets, summary file, key of the transfer table or None).
ROWS: dict[str, tuple[str, bool, Path, str | None]] = {
    "view_a": ("Single view A", False, PROJECT_ROOT / "local/runs/fuse_depthaware/lab/summary_view_a_12joints.json", "view_a"),
    "view_b": ("Single view B", False, PROJECT_ROOT / "local/runs/fuse_depthaware/lab/summary_view_b_12joints.json", "view_b"),
    "avg_body_current": ("Body-frame average", False, PROJECT_ROOT / "local/runs/fuse_depthaware/lab/summary_avg_body_current_12joints.json", "avg_body_current"),
    "kalman_rts_body_fusion": ("Kalman-RTS fusion", False, PROJECT_ROOT / "local/runs/fuse_depthaware/lab/summary_kalman_rts_body_fusion_12joints.json", "kalman_rts_body_fusion"),
    "jitter_weighted_body_average": ("Jitter-weighted fusion", False, PROJECT_ROOT / "local/runs/fuse_depthaware/lab/summary_jitter_weighted_body_average_12joints.json", "jitter_weighted_body_average"),
    "canonpose": ("CanonPose", False, EXTERNAL / "canonpose/lab/summary_canonical_average_12joints.json", "canonpose"),
    "metapose_s1": ("MetaPose (stage 1)", False, EXTERNAL / "metapose/lab/summary_s1_12joints.json", "metapose_s1"),
    "prior": ("Optical-axis prior alone", False, EXTERNAL / f"internal/{VARIANTS['label_free'][0]}/summary_rule_12joints.json", "prior"),
    "model": ("Ours (A+B)", False, EXTERNAL / f"model/{VARIANTS['label_free'][0]}/summary_model_12joints.json", "model"),
    "model_matched": ("Ours (A+B), as many updates as a private fold run (sensitivity)", False, EXTERNAL / f"model/{VARIANTS['label_free_matched'][0]}/summary_model_12joints.json", "model"),
    "mdvpose": ("MDVPose", True, EXTERNAL / "mdvpose/lab/summary_procrustes_average_12joints.json", None),
    "mhformer": ("MHFormer", True, EXTERNAL / "mhformer/lab/summary_procrustes_average_12joints.json", None),
    "videopose3d_trained": ("VideoPose3D", True, EXTERNAL / "videopose3d_trained/lab/summary_procrustes_average_12joints.json", None),
    "model_refsup": ("Ours, reference-supervised", True, EXTERNAL / f"model/{VARIANTS['refsup'][0]}/summary_model_12joints.json", None),
}


def fold_file(fold: str) -> Path:
    path = PROJECT_ROOT / FOLDS_DIR / f"{fold}.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def recipe_config(variant: str, fold: str, *, recipe: Path = RECIPE):
    """The private fold run's configuration with the laboratory takes as its data."""
    from omegaconf import OmegaConf

    from fusion.train import compose_config

    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {tuple(VARIANTS)}")
    sweep, changes = VARIANTS[variant]
    cfg = OmegaConf.load(recipe)
    lab = OmegaConf.to_container(compose_config(["data=lab"]).data, resolve=True)
    data = OmegaConf.to_container(cfg.data, resolve=True)
    data.update({"name": "lab", "options": lab["options"], "cache_dir": None, "fold_json": str(Path(FOLDS_DIR) / f"{fold_file(fold).stem}.json"), "split": {"train": [], "val": [], "test": []}})
    cfg.data = OmegaConf.create(data)
    return OmegaConf.merge(cfg, OmegaConf.create(changes), OmegaConf.create({"run_name": f"{sweep}/{fold}", "output_root": OUTPUT_ROOT, "checkpoint": None, "test_only": False, "folds_dir": None, "fold_ids": None}))


def train(variant: str, fold: str) -> dict[str, Any]:
    """Train and test one fold (``fusion.train.run`` on the recipe)."""
    from fusion.train import run

    return run(recipe_config(variant, fold))


def collect(transfer: dict | None = None) -> dict[str, Any]:
    """Per-fold errors of every row whose summary exists, next to the transfer value of the same participant."""
    rows: dict[str, Any] = {}
    for key, (label, targets, path, transfer_key) in ROWS.items():
        if not path.is_file():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        per_participant = {}
        for fold in payload["folds"]:
            subjects = [str(s) for s in fold["test_subjects"]]
            if len(subjects) != 1:
                raise ValueError(f"{path}: a fold must test one participant, found {subjects}")
            per_participant[subjects[0]] = 1000.0 * float(fold["pa_mpjpe"])
        values = np.array([per_participant[s] for s in sorted(per_participant)])
        row = {"label": label, "targets_3d": targets, "participants_mm": per_participant, "mean_mm": float(values.mean()), "sd_mm": float(values.std(ddof=1)) if len(values) > 1 else float("nan"), "folds": int(len(values)), "summary": str(path.relative_to(PROJECT_ROOT)), "method": payload.get("method")}
        if transfer is not None and transfer_key in transfer.get("methods", {}):
            moved = transfer["methods"][transfer_key]["participants_mm"]
            row["transfer_participants_mm"] = {s: float(moved[s]) for s in per_participant if s in moved}
            row["transfer_mean_mm"] = float(np.mean(list(row["transfer_participants_mm"].values())))
        rows[key] = row
    return {"folds_dir": FOLDS_DIR, "joints": "comparison12", "rows": rows}


def paired(result: dict[str, Any], first: str, second: str) -> dict[str, Any] | None:
    """``first - second`` per participant with the participant-mean t interval."""
    from scipy import stats

    rows = result["rows"]
    if first not in rows or second not in rows:
        return None
    shared = sorted(set(rows[first]["participants_mm"]) & set(rows[second]["participants_mm"]))
    differences = np.array([rows[first]["participants_mm"][s] - rows[second]["participants_mm"][s] for s in shared])
    if len(differences) < 2:
        return None
    half = float(stats.t.ppf(0.975, len(differences) - 1) * differences.std(ddof=1) / np.sqrt(len(differences)))
    return {"estimate": float(differences.mean()), "ci95": [float(differences.mean() - half), float(differences.mean() + half)], "participants_with_lower_second": int((differences > 0).sum()), "participants": int(len(differences))}


def table(result: dict[str, Any]) -> str:
    """Markdown table of the leave-one-participant-out errors."""
    rows = result["rows"]
    subjects = sorted({s for row in rows.values() for s in row["participants_mm"]})
    names = [BY_SUBJECT[s].participant if s in BY_SUBJECT else s for s in subjects]
    lines = ["| " + " | ".join(["Method", "3D targets", "PA-MPJPE (mm, mean ± SD over the five folds)", *names, "Minus full model (mm, 95 % t interval)", "Folds with lower model error", "Private-fold weights (transfer, mm)"]) + " |", "|" + "---|" * (6 + len(names))]
    for key, row in rows.items():
        difference = None if key == "model" else paired(result, key, "model")
        cells = [row["label"], "yes" if row["targets_3d"] else "no", f"{row['mean_mm']:.1f} ± {row['sd_mm']:.1f}", *[f"{row['participants_mm'][s]:.1f}" if s in row["participants_mm"] else "n/a" for s in subjects]]
        cells += ["reference row", ""] if key == "model" else (["n/a", ""] if difference is None else [f"{difference['estimate']:.2f} [{difference['ci95'][0]:.2f}, {difference['ci95'][1]:.2f}]", f"{difference['participants_with_lower_second']}/{difference['participants']}"])
        cells.append(f"{row['transfer_mean_mm']:.1f}" if "transfer_mean_mm" in row else ("no private-fold weights" if row["targets_3d"] else "n/a"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def report(output: Path) -> dict[str, Any]:
    """Collect the summaries and write ``results/loso/summary.json`` and ``table.md``."""
    transfer_path = Path(output) / "results" / "comparators" / "summary.json"
    transfer = json.loads(transfer_path.read_text(encoding="utf-8")) if transfer_path.is_file() else None
    result = collect(transfer)
    target = Path(output) / "results" / "loso"
    target.mkdir(parents=True, exist_ok=True)
    (target / "summary.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (target / "table.md").write_text(table(result), encoding="utf-8")
    return result


def main(argv: Sequence[str] | None = None, *, output: Path) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m fusion benchmark-lab loso", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    fit = sub.add_parser("train", help="train and test one fold")
    fit.add_argument("--variant", required=True, choices=tuple(VARIANTS))
    fit.add_argument("--fold", required=True)
    sub.add_parser("report", help="collect every finished row into results/loso")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.action == "train":
        result = train(args.variant, args.fold)
        print(f"[lab/loso] {args.variant} {args.fold}: {result['run_dir']}", flush=True)
    else:
        print(table(report(output)), flush=True)
    return 0

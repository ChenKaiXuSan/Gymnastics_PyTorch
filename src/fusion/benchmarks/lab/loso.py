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

RUNS = PROJECT_ROOT / "local/runs/cycle_aware"
#: Saved configuration of the paper's private fold runs (identical across the folds apart from the fold file).
RECIPE = RUNS / "gymnastics_v1_1_equal_reliability_5fold_seed0/fold_01/config.yaml"
OUTPUT_ROOT = "local/runs/cycle_aware"
FOLDS_DIR = "src/configs/fusion/folds/lab"
#: Variant -> sweep name, settings that differ from its recipe, and the recipe (default: the label-free private runs).
VARIANTS: dict[str, dict[str, Any]] = {
    "label_free": {"sweep": "lab_v1_1_equal_reliability_loso_seed0", "changes": {}},
    "refsup": {"sweep": "lab_v1_1_refsup_loso_seed0", "changes": {"model": {"reliability": {"enabled": True}}, "data": {"train_with_reference": True}, "loss": {"recovery": {"target": "reference"}}}},
    # Sensitivity: the private fold runs make about 5,400 updates in 50 epochs (108 batches each); three
    # laboratory participants give 9 batches, so 600 epochs make the same number of updates.
    "label_free_matched": {"sweep": "lab_v1_1_equal_reliability_loso_matched_seed0", "changes": {"trainer": {"max_epochs": 600}}},
    # Same-view controls retrained on one stream: the saved configurations of the private control runs.
    "only_a": {"sweep": "lab_v1_2_only_a_loso_seed0", "changes": {}, "recipe": RUNS / "gymnastics_v1_2_only_a_5fold_seed0/fold_01/config.yaml"},
    "only_b": {"sweep": "lab_v1_2_only_b_loso_seed0", "changes": {}, "recipe": RUNS / "gymnastics_v1_2_only_b_5fold_seed0/fold_01/config.yaml"},
}
#: Module ablations of the paper's Table 3 (protocol item 27): the saved configurations of the private ablation runs.
ABLATIONS = ("pose_only", "no_film", "no_cross_view", "no_long_motion", "no_short_motion", "no_phase")
VARIANTS.update({f"ablation_{preset}": {"sweep": f"lab_v1_2_{preset}_loso_seed0", "changes": {}, "recipe": RUNS / f"gymnastics_v1_2_{preset}_5fold_seed0/fold_01/config.yaml"} for preset in ABLATIONS})
EXTERNAL = PROJECT_ROOT / "local/runs/external_published"
RULES = PROJECT_ROOT / "local/runs/fuse_depthaware/lab"
SAME_VIEW_ROOT = EXTERNAL / "same_view/lab"
#: Row -> (label, 3D targets, summary file, key of the transfer table or None); the order of the paper's main table.
ROWS: dict[str, tuple[str, bool, Path, str | None]] = {
    "view_a": ("Single view A", False, RULES / "summary_view_a_12joints.json", "view_a"),
    "view_b": ("Single view B", False, RULES / "summary_view_b_12joints.json", "view_b"),
    "same_aa_frozen": ("Ours (A+A, frozen)", False, SAME_VIEW_ROOT / "summary_same_aa_frozen_12joints.json", "same_aa_frozen"),
    "same_bb_frozen": ("Ours (B+B, frozen)", False, SAME_VIEW_ROOT / "summary_same_bb_frozen_12joints.json", "same_bb_frozen"),
    "same_aa_retrained": ("Ours (A+A, retrained)", False, SAME_VIEW_ROOT / "summary_same_aa_retrained_12joints.json", "same_aa_retrained"),
    "same_bb_retrained": ("Ours (B+B, retrained)", False, SAME_VIEW_ROOT / "summary_same_bb_retrained_12joints.json", "same_bb_retrained"),
    "avg_body_current": ("Body-frame average", False, RULES / "summary_avg_body_current_12joints.json", "avg_body_current"),
    "kalman_rts_body_fusion": ("Kalman-RTS fusion", False, RULES / "summary_kalman_rts_body_fusion_12joints.json", "kalman_rts_body_fusion"),
    "jitter_weighted_body_average": ("Jitter-weighted fusion", False, RULES / "summary_jitter_weighted_body_average_12joints.json", "jitter_weighted_body_average"),
    "canonpose": ("CanonPose", False, EXTERNAL / "canonpose/lab/summary_canonical_average_12joints.json", "canonpose"),
    "metapose_s1": ("MetaPose (stage 1)", False, EXTERNAL / "metapose/lab/summary_s1_12joints.json", "metapose_s1"),
    "prior": ("Optical-axis prior alone", False, EXTERNAL / f"internal/{VARIANTS['label_free']['sweep']}/summary_rule_12joints.json", "prior"),
    "model": ("Ours (A+B)", False, EXTERNAL / f"model/{VARIANTS['label_free']['sweep']}/summary_model_12joints.json", "model"),
    "model_matched": ("Ours (A+B), as many updates as a private fold run (sensitivity)", False, EXTERNAL / f"model/{VARIANTS['label_free_matched']['sweep']}/summary_model_12joints.json", "model"),
    "mdvpose": ("MDVPose", True, EXTERNAL / "mdvpose/lab/summary_procrustes_average_12joints.json", None),
    "mhformer": ("MHFormer", True, EXTERNAL / "mhformer/lab/summary_procrustes_average_12joints.json", None),
    "videopose3d_trained": ("VideoPose3D", True, EXTERNAL / "videopose3d_trained/lab/summary_procrustes_average_12joints.json", None),
    "model_refsup": ("Ours, reference-supervised", True, EXTERNAL / f"model/{VARIANTS['refsup']['sweep']}/summary_model_12joints.json", None),
}
#: Rows without training: their errors do not depend on the fold models.
TRAINING_FREE = ("view_a", "view_b", "avg_body_current", "kalman_rts_body_fusion", "jitter_weighted_body_average", "metapose_s1", "prior")
#: Data override that scores against the same-source reference of the laboratory takes (analysis B, cut into the cycles).
SAME_SOURCE_OVERRIDE = "data.options.reference_root=local/runs/lab_validation/comparators/reference_same_source/estimated"
#: Key of ``fusion.analysis.same_view.predictions`` -> row.
SAME_VIEW_ROWS = {"AA": "same_aa_frozen", "BB": "same_bb_frozen", "Train-A": "same_aa_retrained", "Train-B": "same_bb_retrained"}


def fold_file(fold: str) -> Path:
    path = PROJECT_ROOT / FOLDS_DIR / f"{fold}.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def recipe_config(variant: str, fold: str):
    """The variant's private recipe with the laboratory takes as its data."""
    from omegaconf import OmegaConf

    from fusion.train import compose_config

    if variant not in VARIANTS:
        raise ValueError(f"variant must be one of {tuple(VARIANTS)}")
    spec = VARIANTS[variant]
    cfg = OmegaConf.load(spec.get("recipe", RECIPE))
    lab = OmegaConf.to_container(compose_config(["data=lab"]).data, resolve=True)
    data = OmegaConf.to_container(cfg.data, resolve=True)
    data.update({"name": "lab", "options": lab["options"], "cache_dir": None, "fold_json": str(Path(FOLDS_DIR) / f"{fold_file(fold).stem}.json"), "split": {"train": [], "val": [], "test": []}})
    cfg.data = OmegaConf.create(data)
    return OmegaConf.merge(cfg, OmegaConf.create(spec["changes"]), OmegaConf.create({"run_name": f"{spec['sweep']}/{fold}", "output_root": OUTPUT_ROOT, "checkpoint": None, "test_only": False, "folds_dir": None, "fold_ids": None}))


def loso_models(variant: str = "label_free", *, which: str = "auto") -> list[dict[str, Any]]:
    """One model per fold, each predicting the takes of its held-out participant into one shared directory."""
    import hashlib

    from fusion.external.published.model_rows import fold_checkpoint

    from .takes import TAKES

    by_participant: dict[str, list[str]] = {}
    for take in TAKES:
        by_participant.setdefault(take.participant, []).append(take.subject_id)
    models = []
    for path in sorted((PROJECT_ROOT / FOLDS_DIR).glob("fold_*.json")):
        fold = json.loads(path.read_text(encoding="utf-8"))
        (tested,) = fold["test"]
        checkpoint = fold_checkpoint(RUNS / VARIANTS[variant]["sweep"], path.stem, which=which)
        models.append({"fold": path.stem, "fold_json": path, "checkpoint": checkpoint, "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(), "epoch_zero_based": None, "directory": "fold_loso", "subjects": by_participant[BY_SUBJECT[str(tested)].participant], "trained_on": [str(s) for s in fold["train"]], "validated_on": [str(s) for s in fold["val"]]})
    return models


def score_same_view(*, device: str = "cpu", which: str = "auto", same_source: bool = False) -> dict[str, Path]:
    """The four same-view controls with the leave-one-participant-out models, one summary per row.

    The frozen rows feed one stream twice to the fold's label-free model; the
    retrained rows use the fold's models trained on that stream alone
    (``fusion.analysis.same_view``, as for the other datasets).
    """
    import torch
    from omegaconf import OmegaConf

    from fusion.analysis import same_view
    from fusion.data import build_datamodule
    from fusion.external.published.evaluate import COMPARISON_JOINTS, data_overrides, fold_files, write_summary
    from fusion.external.published.model_rows import fold_checkpoint, load_module
    from fusion.train import compose_config

    from .comparators import _accumulate, _finish, _subset

    folds: dict[str, list[dict[str, Any]]] = {}
    for fold in fold_files("lab"):
        cfg = compose_config(data_overrides("lab", fold, [SAME_SOURCE_OVERRIDE] if same_source else []))
        datamodule = build_datamodule(OmegaConf.to_container(cfg.data, resolve=True))
        datamodule.setup("test")
        subset = _subset(datamodule, COMPARISON_JOINTS)
        sums: dict[str, dict[str, list[float]]] = {}
        files = {"AB": fold_checkpoint(RUNS / VARIANTS["label_free"]["sweep"], fold.stem, which=which), "Train-A": fold_checkpoint(RUNS / VARIANTS["only_a"]["sweep"], fold.stem, which=which), "Train-B": fold_checkpoint(RUNS / VARIANTS["only_b"]["sweep"], fold.stem, which=which)}
        for names in (("AB",), ("Train-A", "Train-B")):
            modules = {name: load_module(files[name], device) for name in names}
            with torch.inference_mode():
                for batch in datamodule.test_dataloader():
                    scored = batch["reference_valid"] & batch["frame_mask"][..., None] & subset
                    for name, pose, support in same_view.predictions(batch, modules, device):
                        _accumulate(sums.setdefault(name, {}), batch, pose.float(), scored & support)
        for name, row in SAME_VIEW_ROWS.items():
            per_subject = _finish(sums[name])
            (subject,) = per_subject
            folds.setdefault(row, []).append({"fold": fold.stem, "pa_mpjpe": per_subject[subject]["pa_mpjpe"], "test_subjects": [subject], "entries": per_subject[subject]["entries"], "checkpoints": {key: str(files[key].relative_to(PROJECT_ROOT)) for key in (("AB",) if name in ("AA", "BB") else (name,))}})
        print(f"[lab/loso] same-view controls {fold.stem}: scored", flush=True)
    written = {}
    for row, results in folds.items():
        values = [r["pa_mpjpe"] for r in results]
        payload = {"dataset": "lab", "folds": results, "summary": {"pa_mpjpe_mean": float(np.mean(values)), "pa_mpjpe_sd": float(np.std(values)), "folds": len(values), "joint_names": list(COMPARISON_JOINTS)}, "method": {"name": row, "checkpoint": which}}
        written[row] = write_summary(SAME_VIEW_ROOT / f"summary_{row}_12joints{'_samesource' if same_source else ''}.json", payload)
    return written


def train(variant: str, fold: str) -> dict[str, Any]:
    """Train and test one fold (``fusion.train.run`` on the recipe)."""
    from fusion.train import run

    return run(recipe_config(variant, fold))


def _per_participant(path: Path) -> tuple[dict[str, float], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    values = {}
    for fold in payload["folds"]:
        subjects = [str(s) for s in fold["test_subjects"]]
        if len(subjects) != 1:
            raise ValueError(f"{path}: a fold must test one participant, found {subjects}")
        values[subjects[0]] = 1000.0 * float(fold["pa_mpjpe"])
    return values, payload


def collect(transfer: dict | None = None, transfer_same_source: dict | None = None) -> dict[str, Any]:
    """Per-fold errors of every row whose summary exists.

    Next to each row: the transfer value of the same participants (private-fold
    weights) and the error against the same-source reference. Rows without
    training take the latter from the transfer analysis, where it is the same
    number; trained rows need their own ``*_samesource.json`` summary.
    """
    rows: dict[str, Any] = {}
    for key, (label, targets, path, transfer_key) in ROWS.items():
        if not path.is_file():
            continue
        per_participant, payload = _per_participant(path)
        values = np.array([per_participant[s] for s in sorted(per_participant)])
        # ``fold_sd_mm`` is the SD the paper's tables print (population SD over the folds); ``sd_mm`` the sample SD.
        row = {"label": label, "targets_3d": targets, "participants_mm": per_participant, "mean_mm": float(values.mean()), "sd_mm": float(values.std(ddof=1)) if len(values) > 1 else float("nan"), "fold_sd_mm": float(values.std()), "folds": int(len(values)), "summary": str(path.relative_to(PROJECT_ROOT)), "method": payload.get("method")}
        if transfer is not None and transfer_key in transfer.get("methods", {}):
            moved = transfer["methods"][transfer_key]["participants_mm"]
            row["transfer_participants_mm"] = {s: float(moved[s]) for s in per_participant if s in moved}
            row["transfer_mean_mm"] = float(np.mean(list(row["transfer_participants_mm"].values())))
        same_source = path.with_name(path.stem + "_samesource.json")
        if same_source.is_file():
            row["same_source_participants_mm"] = _per_participant(same_source)[0]
        elif key in TRAINING_FREE and transfer_same_source is not None and transfer_key in transfer_same_source.get("methods", {}):
            moved = transfer_same_source["methods"][transfer_key]["participants_mm"]
            row["same_source_participants_mm"] = {s: float(moved[s]) for s in per_participant if s in moved}
        if row.get("same_source_participants_mm"):
            row["same_source_mean_mm"] = float(np.mean(list(row["same_source_participants_mm"].values())))
        rows[key] = row
    return {"folds_dir": FOLDS_DIR, "joints": "comparison12", "rows": rows}


def paired(result: dict[str, Any], first: str, second: str, *, field: str = "participants_mm") -> dict[str, Any] | None:
    """``first - second`` per participant with the participant-mean t interval."""
    from scipy import stats

    rows = result["rows"]
    if first not in rows or second not in rows or field not in rows[first] or field not in rows[second]:
        return None
    shared = sorted(set(rows[first][field]) & set(rows[second][field]))
    differences = np.array([rows[first][field][s] - rows[second][field][s] for s in shared])
    if len(differences) < 2:
        return None
    half = float(stats.t.ppf(0.975, len(differences) - 1) * differences.std(ddof=1) / np.sqrt(len(differences)))
    return {"estimate": float(differences.mean()), "ci95": [float(differences.mean() - half), float(differences.mean() + half)], "participants_with_lower_second": int((differences > 0).sum()), "participants": int(len(differences))}


def table(result: dict[str, Any]) -> str:
    """Markdown table of the leave-one-participant-out errors."""
    rows = result["rows"]
    subjects = sorted({s for row in rows.values() for s in row["participants_mm"]})
    names = [BY_SUBJECT[s].participant if s in BY_SUBJECT else s for s in subjects]
    lines = ["| " + " | ".join(["Method", "3D targets", "PA-MPJPE (mm, mean ± SD over the five folds, as in the main table)", *names, "Minus full model (mm, 95 % t interval)", "Folds with lower model error", "Private-fold weights (transfer, mm)", "Against the same-source reference (mm)", "Minus full model against that reference (mm)"]) + " |", "|" + "---|" * (8 + len(names))]
    for key, row in rows.items():
        difference = None if key == "model" else paired(result, key, "model")
        cells = [row["label"], "yes" if row["targets_3d"] else "no", f"{row['mean_mm']:.1f} ± {row['fold_sd_mm']:.1f}", *[f"{row['participants_mm'][s]:.1f}" if s in row["participants_mm"] else "n/a" for s in subjects]]
        cells += ["reference row", ""] if key == "model" else (["n/a", ""] if difference is None else [f"{difference['estimate']:.2f} [{difference['ci95'][0]:.2f}, {difference['ci95'][1]:.2f}]", f"{difference['participants_with_lower_second']}/{difference['participants']}"])
        cells.append(f"{row['transfer_mean_mm']:.1f}" if "transfer_mean_mm" in row else ("no private-fold weights" if row["targets_3d"] else "n/a"))
        other = None if key == "model" else paired(result, key, "model", field="same_source_participants_mm")
        cells.append(f"{row['same_source_mean_mm']:.1f}" if "same_source_mean_mm" in row else "n/a")
        cells.append("" if other is None else f"{other['estimate']:.1f} ({other['participants_with_lower_second']}/{other['participants']})")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def report(output: Path) -> dict[str, Any]:
    """Collect the summaries and write ``results/loso/summary.json`` and ``table.md``."""
    transfer_path = Path(output) / "results" / "comparators" / "summary.json"
    transfer = json.loads(transfer_path.read_text(encoding="utf-8")) if transfer_path.is_file() else None
    other_path = transfer_path.with_name("summary_same_source_estimated.json")
    result = collect(transfer, json.loads(other_path.read_text(encoding="utf-8")) if other_path.is_file() else None)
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
    same = sub.add_parser("same-view", help="score the four same-view controls with the leave-one-participant-out models")
    same.add_argument("--device", default="cpu")
    same.add_argument("--same-source", action="store_true", help="score against the same-source reference instead of the 10-camera reference")
    sub.add_parser("report", help="collect every finished row into results/loso")
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.action == "train":
        result = train(args.variant, args.fold)
        print(f"[lab/loso] {args.variant} {args.fold}: {result['run_dir']}", flush=True)
    elif args.action == "same-view":
        for row, path in score_same_view(device=args.device, same_source=args.same_source).items():
            print(f"[lab/loso] {row}: {path}", flush=True)
    else:
        print(table(report(output)), flush=True)
    return 0

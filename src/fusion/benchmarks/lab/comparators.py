"""Per-frame pose error of the paper's label-free comparators on the laboratory takes.

Post hoc addition to the frozen protocol (deviations log, 18). The rows of the
main table that need no 3D target are evaluated on the laboratory takes with
exactly what they use on the private recordings:

- the two single views (a check: they must reproduce the errors of the
  primary analysis);
- the three classical fusion rules (no training);
- CanonPose with the five lifters trained on the private folds;
- MetaPose stage 1 (an optimisation; initialised by the released VideoPose3D
  lifter);
- the optical-axis prior and the full model (a check: they must reproduce
  the primary analysis);
- the four same-view controls of ``fusion.analysis.same_view`` (the frozen
  two-view model fed one stream twice, and the models retrained on one
  stream). They are skipped when that module is not in the tree.

Every method replaces the poses of a trial through the trial transform the
private evaluation uses, and the windows are scored like
``fusion.external.published.evaluate.evaluate_fold``: Procrustes-aligned
error on the 12 comparison joints, joint-frame weighted per participant.
The same rows are also scored against the same-source reference of analysis
B (the private recipe applied to the two input views), to see how much of the
order of the methods on the private recordings belongs to that reference.
Methods trained with 3D targets have no private-fold weights and are not
evaluated.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from common.paths import LAB_VALIDATION_ROOT, PROJECT_ROOT

from .takes import BY_SUBJECT, LabTake, load_frame_mapping

#: Upright input frame of both trunk cameras (width, height).
FRAME_SIZE = (1080, 1920)
CLASSICAL = {"avg_body_current": "Body-frame average", "kalman_rts_body_fusion": "Kalman-RTS fusion", "jitter_weighted_body_average": "Jitter-weighted fusion"}
VIEWS = {"view_a": "Single view A", "view_b": "Single view B"}
#: The four controls of ``fusion.analysis.same_view.predictions``: its key -> (method key, label).
SAME_VIEW = {"AA": ("same_aa_frozen", "Ours (A+A, frozen)"), "BB": ("same_bb_frozen", "Ours (B+B, frozen)"), "Train-A": ("same_aa_retrained", "Ours (A+A, retrained)"), "Train-B": ("same_bb_retrained", "Ours (B+B, retrained)")}
#: Rows the same-view loop also yields; they must equal the rows scored here.
SAME_VIEW_CHECKS = {"A": "view_a", "B": "view_b", "Prior": "prior", "AB": "model"}
MODEL_ROWS = {"prior": ("rule", "Optical-axis prior alone"), "model": ("model", "Ours (A+B)")}
LABELS = {**VIEWS, **CLASSICAL, "canonpose": "CanonPose", "metapose_s1": "MetaPose (stage 1)", **{key: label for key, label in SAME_VIEW.values()}, **{key: label for key, (_, label) in MODEL_ROWS.items()}}
#: Order of the report: the order of the paper's main table.
TABLE_ORDER = ("view_a", "view_b", "same_aa_frozen", "same_bb_frozen", "same_aa_retrained", "same_bb_retrained", "avg_body_current", "kalman_rts_body_fusion", "jitter_weighted_body_average", "canonpose", "metapose_s1", "prior", "model")
CANONPOSE_ROOT = PROJECT_ROOT / "local" / "runs" / "external_published" / "canonpose" / "gymnastics"
#: Reference -> (label, file of the summary under ``results/comparators``).
REFERENCES = {"gt": ("10-camera reference", "summary.json"), "same_source_estimated": ("same-source reference (private recipe)", "summary_same_source_estimated.json")}


class LabViewSource:
    """2D keypoints of both input views of a lab take, indexed by mapping row."""

    def __init__(self, input_root: Path, *, cache_dir: Path | None = None, root: Path = LAB_VALIDATION_ROOT) -> None:
        self.input_root, self.cache_dir, self.root = Path(input_root), cache_dir, root
        self._views: dict[tuple[str, str], Any] = {}

    def view(self, subject: str, view: str):
        from fusion.external.published.keypoints2d import View2D, load_view, save_view

        from .same_source import load_keypoints_2d

        key = (str(subject), view)
        if key not in self._views:
            name = f"lab/{subject}/{view}"
            path = None if self.cache_dir is None else Path(self.cache_dir) / f"subject_{subject}" / f"{view}.npz"
            if path is not None and path.is_file():
                self._views[key] = load_view(path, name=name)
            else:
                take = BY_SUBJECT[str(subject)]
                rows = len(load_frame_mapping(take, self.root)["seconds"])
                points = load_keypoints_2d(self.input_root, take, view, rows)
                valid = np.isfinite(points).all(axis=-1)
                loaded = View2D(frame_ids=np.arange(rows, dtype=np.int64), points=np.where(valid[..., None], points, 0.0).astype(np.float32), valid=valid, width=FRAME_SIZE[0], height=FRAME_SIZE[1], name=name)
                if path is not None:
                    save_view(path, loaded)
                self._views[key] = loaded
        return self._views[key]

    def views(self, trial):
        return self.view(trial.person_id, "face"), self.view(trial.person_id, "side")

    def rotations(self, trial):
        """World-to-camera rotations of the two upright input views (calibration of the package).

        Only the supervised methods use them, to express the reference in the
        camera frame of their training targets; no evaluation does.
        """
        from .same_source import upright_camera

        return tuple(np.asarray(upright_camera(view, self.root)["R"], dtype=np.float64) for view in ("face", "side"))


def _accumulate(per_subject: dict[str, list[float]], batch, pose, usable) -> None:
    """Add one batch to the per-participant sums (Procrustes error over the usable joint-frames)."""
    import torch

    from fusion.metrics import per_joint_error

    errors, mask = per_joint_error(pose, batch["reference"], usable, align="procrustes")
    window_sum = torch.where(mask, errors, torch.zeros_like(errors)).sum(dim=(1, 2))
    window_count = mask.sum(dim=(1, 2))
    for subject, error_sum, count in zip(batch["subject_id"], window_sum.tolist(), window_count.tolist()):
        entry = per_subject.setdefault(str(subject), [0.0, 0.0, 0])
        entry[0] += float(error_sum)
        entry[1] += float(count)
        entry[2] += 1


def _finish(per_subject: dict[str, list[float]]) -> dict[str, Any]:
    return {subject: {"pa_mpjpe": entry[0] / entry[1], "entries": int(entry[1]), "windows": entry[2]} for subject, entry in sorted(per_subject.items()) if entry[1] > 0}


def _subset(datamodule, joints: Sequence[str] | None):
    import torch

    if joints is None:
        return None
    names = list(datamodule.skeleton.joint_names)
    subset = torch.zeros(len(names), dtype=torch.bool)
    subset[[names.index(name) for name in joints]] = True
    return subset


def score_model(output: Path, takes: Sequence[LabTake], *, device: str = "cpu", joints: Sequence[str] | None = None, reference: Path | None = None) -> dict[str, dict[str, Any]]:
    """The prior and the full model of every fold: ``{method: {fold: per-participant}}``."""
    from fusion.external.published.model_rows import load_module, model_predictor

    from .predict import fold_models

    scored: dict[str, dict[str, Any]] = {method: {} for method in MODEL_ROWS}
    for model in fold_models():
        module = load_module(model["checkpoint"], device)
        datamodule = _datamodule(output, takes, Path(model["fold_json"]), None, reference)
        for method, (variant, _) in MODEL_ROWS.items():
            scored[method][model["fold"]] = score_datamodule(datamodule, model_predictor(module, device, variant), joints)
    return scored


def score_same_view(output: Path, takes: Sequence[LabTake], *, device: str = "cpu", joints: Sequence[str] | None = None, reference: Path | None = None) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """The same-view controls on the lab takes, and the rows that loop shares with this module.

    Returns ``(controls, checks)``, both ``{method: {fold: per-participant}}``.
    """
    import torch

    from fusion.analysis import same_view
    from fusion.external.published.model_rows import load_module

    from .predict import fold_models

    controls: dict[str, dict[str, Any]] = {}
    checks: dict[str, dict[str, Any]] = {}
    for model in fold_models():
        fold_json = Path(model["fold_json"])
        datamodule = _datamodule(output, takes, fold_json, None, reference)
        subset = _subset(datamodule, joints)
        sums: dict[str, dict[str, list[float]]] = {}
        for kind in ("frozen", "trained"):
            modules = {key: load_module(path, device) for key, path in same_view.checkpoints("gymnastics", fold_json, kind).items()}
            with torch.inference_mode():
                for batch in datamodule.test_dataloader():
                    scored = batch["reference_valid"] & batch["frame_mask"][..., None]
                    if subset is not None:
                        scored = scored & subset
                    for name, pose, support in same_view.predictions(batch, modules, device):
                        _accumulate(sums.setdefault(name, {}), batch, pose.float(), scored & support)
        for name, per_subject in sums.items():
            target, key = (controls, SAME_VIEW[name][0]) if name in SAME_VIEW else (checks, SAME_VIEW_CHECKS[name])
            target.setdefault(key, {})[fold_json.stem] = _finish(per_subject)
        print(f"[lab/comparators] same-view loop {fold_json.stem}: scored", flush=True)
    return controls, checks


def largest_difference(first: dict[str, dict[str, Any]], second: dict[str, dict[str, Any]]) -> float:
    """Largest per-participant difference (mm) between two scorings of the same rows, averaged over their runs."""
    worst = 0.0
    for method in set(first) & set(second):
        mean = [{s: float(np.mean([run[s]["pa_mpjpe"] for run in runs.values()])) for s in next(iter(runs.values()))} for runs in (first[method], second[method])]
        worst = max([worst, *[1000.0 * abs(mean[0][s] - mean[1][s]) for s in mean[0]]])
    return worst


def summarize_scores(scored: dict[str, dict[str, dict[str, Any]]], groups: dict[str, Sequence[str]], *, reference_method: str = "model") -> dict[str, Any]:
    """Participant errors averaged over a method's runs, group means and the paired difference to the full model.

    The difference is ``method - model`` per participant with the
    participant-mean t interval (descriptive, like the rest of the analysis).
    """
    from scipy import stats

    methods: dict[str, Any] = {}
    for method, runs in scored.items():
        subjects = sorted(next(iter(runs.values())))
        per_run = {run: {s: 1000.0 * values[s]["pa_mpjpe"] for s in subjects} for run, values in runs.items()}
        methods[method] = {
            "label": LABELS.get(method, method),
            "runs": len(per_run),
            "participants_mm": {s: float(np.mean([values[s] for values in per_run.values()])) for s in subjects},
            "run_sd_mm": {s: float(np.std([values[s] for values in per_run.values()], ddof=1)) if len(per_run) > 1 else 0.0 for s in subjects},
            "entries": {s: int(next(iter(runs.values()))[s]["entries"]) for s in subjects},
        }
    summary: dict[str, Any] = {"order": [m for m in TABLE_ORDER if m in methods] + [m for m in methods if m not in TABLE_ORDER], "methods": methods, "groups": {}}
    ours = methods.get(reference_method, {}).get("participants_mm")
    for group, members in groups.items():
        if not members:
            continue
        block = {}
        for method, entry in methods.items():
            values = np.array([entry["participants_mm"][s] for s in members if s in entry["participants_mm"]])
            block[method] = {"mean_of_participants_mm": float(values.mean()), "sd_of_participants_mm": float(values.std(ddof=1)) if len(values) > 1 else float("nan"), "participants": int(len(values))}
            if ours is None or method == reference_method:
                continue
            differences = np.array([entry["participants_mm"][s] - ours[s] for s in members if s in entry["participants_mm"] and s in ours])
            half = float(stats.t.ppf(0.975, len(differences) - 1) * differences.std(ddof=1) / np.sqrt(len(differences))) if len(differences) > 1 else float("nan")
            block[method]["minus_model_mm"] = {"estimate": float(differences.mean()), "ci95": [float(differences.mean() - half), float(differences.mean() + half)], "participants_with_lower_model_error": int((differences > 0).sum()), "participants": int(len(differences))}
        summary["groups"][group] = block
    return summary


def score_datamodule(datamodule, predictor: Callable | None = None, joints: Sequence[str] | None = None) -> dict[str, Any]:
    """Per-participant PA-MPJPE of a prediction over the test windows (the loop of ``evaluate_fold``)."""
    import torch

    from fusion.external.published.evaluate import view_a_predictor

    predict = predictor or view_a_predictor
    subset = _subset(datamodule, joints)
    per_subject: dict[str, list[float]] = {}
    with torch.no_grad():
        for batch in datamodule.test_dataloader():
            pose, valid = predict(batch)
            usable = batch["reference_valid"] & valid & batch["frame_mask"][..., None]
            if subset is not None:
                usable = usable & subset
            _accumulate(per_subject, batch, pose, usable)
    return _finish(per_subject)


def reference_root(output: Path, takes: Sequence[LabTake], reference: str = "gt") -> Path:
    """Per-cycle reference root: the 10-camera reference, or a same-source reference of analysis B cut into the cycles."""
    if reference == "gt":
        return output / "reference_gt"
    if reference not in REFERENCES:
        raise ValueError(f"unknown reference {reference!r}")
    from .reference import write_reference_from_rows

    kind = reference.removeprefix("same_source_")
    stored, target = output / "reference_same_source" / kind, output / "comparators" / "reference_same_source" / kind
    if not all((target / f"person_{take.subject_id}").is_dir() for take in takes):
        points = {take.subject_id: np.load(stored / f"person_{take.subject_id}.npz")["points"] for take in takes}
        write_reference_from_rows(takes, output / "cycles", target, points, source=f"same-source reference ({kind})")
    return target


def _datamodule(output: Path, takes: Sequence[LabTake], fold_json: Path, transform, reference: Path | None = None):
    from .predict import lab_datamodule

    return lab_datamodule(fold_json, [take.subject_id for take in takes], output / "inputs_field", output / "cycles", output / "reference_gt" if reference is None else reference, trial_transform=transform)


def prepare_metapose(output: Path, takes: Sequence[LabTake], fold_json: Path, source: LabViewSource, *, device: str = "cpu") -> Path:
    """MetaPose inputs of every lab trial and the stage-1 optimum (``inputs.npz``, ``s1.npz``)."""
    from fusion.external.published.metapose_pipeline import RecordingTransform, run_stage1
    from fusion.external.published.transform import LiftedTrialTransform
    from fusion.external.published.videopose3d import VideoPose3DLifter

    directory = output / "comparators" / "metapose"
    if not (directory / "s1.npz").is_file():
        lifter = VideoPose3DLifter(None, device)
        recorder = RecordingTransform(LiftedTrialTransform(lifter.lift, source, cache_dir=output / "comparators" / "lifted", method="videopose3d"), source)
        _datamodule(output, takes, fold_json, recorder)
        recorder.save(directory)
        run_stage1(directory)
    return directory


def run_comparators(output: Path, takes: Sequence[LabTake], *, device: str = "cpu", methods: Sequence[str] | None = None, reference: str = "gt") -> dict[str, Any]:
    """Score every label-free comparator on the lab takes against one reference and write its summary under ``results/comparators``."""
    import importlib.util

    from fusion.baselines.model_protocol import DeterministicTrialTransform
    from fusion.external.published.canonpose import CanonPoseTrialTransform
    from fusion.external.published.evaluate import COMPARISON_JOINTS
    from fusion.external.published.metapose_pipeline import MetaPoseTrialTransform

    from .analyses import _groups
    from .predict import fold_models

    wanted = list(methods or [*VIEWS, *CLASSICAL, "canonpose", "metapose_s1", "model", "same_view"])
    models = fold_models()
    first = Path(models[0]["fold_json"])
    source = LabViewSource(output / "inputs_field", cache_dir=output / "comparators" / "keypoints2d")
    target = reference_root(output, takes, reference)
    scored: dict[str, dict[str, dict[str, Any]]] = {}
    checks: dict[str, Any] = {}
    for method in wanted:
        if method in VIEWS or method in CLASSICAL:
            scored[method] = {"all": score_datamodule(_datamodule(output, takes, first, DeterministicTrialTransform(method), target), joints=COMPARISON_JOINTS)}
        elif method == "canonpose":
            scored[method] = {}
            for model in models:
                transform = CanonPoseTrialTransform(CANONPOSE_ROOT / model["fold"] / "lifter.pt", source, mode="canonical_average", device=device)
                scored[method][model["fold"]] = score_datamodule(_datamodule(output, takes, Path(model["fold_json"]), transform, target), joints=COMPARISON_JOINTS)
        elif method == "metapose_s1":
            directory = prepare_metapose(output, takes, first, source, device=device)
            scored[method] = {"all": score_datamodule(_datamodule(output, takes, first, MetaPoseTrialTransform(directory, "s1"), target), joints=COMPARISON_JOINTS)}
        elif method == "model":
            scored.update(score_model(output, takes, device=device, joints=COMPARISON_JOINTS, reference=target))
        elif method == "same_view":
            if importlib.util.find_spec("fusion.analysis.same_view") is None:
                print("[lab/comparators] fusion.analysis.same_view is not in this tree: same-view controls skipped", flush=True)
                continue
            controls, shared = score_same_view(output, takes, device=device, joints=COMPARISON_JOINTS, reference=target)
            scored.update(controls)
            checks["same_view_loop_max_abs_difference_mm"] = largest_difference(shared, scored)
        else:
            raise ValueError(f"unknown comparator {method!r}")
        print(f"[lab/comparators] {reference} {method}: scored", flush=True)
    result = {"reference": reference, "reference_label": REFERENCES[reference][0], "joints": list(COMPARISON_JOINTS), "metric": "Procrustes-aligned error on the comparison joints, joint-frame weighted per participant, mean over a method's runs", "checks": checks, **summarize_scores(scored, _groups(takes))}
    primary = output / "results" / "field" / "summary.json"
    if reference == "gt" and primary.is_file():
        table = json.loads(primary.read_text(encoding="utf-8"))["groups"]["standard"]["procrustes_mm"]["comparison12"]
        pairs = {"view_a": "face", "view_b": "side", "prior": "rule", "model": "model"}
        standard = result["groups"].get("standard", {})
        result["checks"]["primary_analysis_max_abs_difference_mm"] = max([abs(standard[m]["mean_of_participants_mm"] - table[k]["mean_of_participants"]) for m, k in pairs.items() if m in standard], default=float("nan"))
    path = output / "results" / "comparators" / REFERENCES[reference][1]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result

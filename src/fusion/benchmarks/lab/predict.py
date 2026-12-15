"""Out-of-sample predictions of the private fold models on the laboratory takes.

Inference and scoring are separated. This module runs each fold checkpoint
exactly as :func:`fusion.analysis.native_measurement.evaluate_native` does
(phase-normalised windows, residuals averaged over overlapping windows and
interpolated back to the native frames) and stores, per fold and take, the
four pose sources on the native frames in the canonical body frame:

    face   view A                 side   view B
    rule   the model's closed-form base rule with equal weights (no residual)
    model  the full model

The references are compared with these files afterwards
(:mod:`fusion.benchmarks.lab.evaluate`), so several references can be scored
against one set of predictions. When a reference is attached it is used only
for the per-frame Procrustes error of the model protocol's evaluator, after
the forward pass.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from common.paths import LAB_VALIDATION_ROOT, PROJECT_ROOT

from .cycles import load_view_rows, record_path
from .takes import BY_SUBJECT, load_frame_mapping

RUN_DIR = Path("local/runs/cycle_aware/gymnastics_v1_1_equal_reliability_5fold_seed0")
MANIFEST = Path("local/runs/paper_revision/scientific_reports_20261031/manifest.json")
VARIANTS = ("face", "side", "rule", "model")
JOINT_SETS = ("comparison12", "major20")


def lab_trial_loader(input_root: Path, cycle_root: Path, *, side_shift: int = 0, root: Path = LAB_VALIDATION_ROOT) -> Callable[[str], list]:
    """Cycle trials of a lab take, paired by mapping row.

    Unlike the private raw loader, which stacks the frames that exist, rows
    are addressed by index and a missing row is an invalid (NaN) frame, so a
    gap in one view cannot shift the pairing of the frames after it.

    Args:
        input_root: SAM3D input root (private layout).
        cycle_root: Root of the ``alignment_record`` files.
        side_shift: The side view is read ``side_shift`` rows later than the
            face view (0 = hardware synchronisation); used by the
            synchronisation-sensitivity analysis.
        root: Package root.
    """
    from fusion.keypoints.config import load_skeleton_spec
    from fusion.keypoints.schema import PosePairTrial, valid_from_points
    from common.paths import CONFIG_ROOT

    spec = load_skeleton_spec(CONFIG_ROOT / "shared" / "skeleton_mhr70.yaml")

    def load(person_id: str) -> list:
        take = BY_SUBJECT[str(person_id)]
        rows = len(load_frame_mapping(take, root)["seconds"])
        face, _ = load_view_rows(input_root, take, "face", rows)
        side, _ = load_view_rows(input_root, take, "side", rows)
        path = record_path(cycle_root, take.subject_id)
        record = json.loads(path.read_text(encoding="utf-8"))
        fps = float(record["metadata"]["fps"])
        trials = []
        for position, cycle in enumerate(record["cycles"]):
            frames = cycle["face_video_frames"]
            face_rows = np.arange(int(frames["start"]), int(frames["end"]), dtype=np.int32)
            side_rows = face_rows + int(side_shift)
            if side_rows[0] < 0 or side_rows[-1] >= rows:
                raise ValueError(f"{take.subject_id}: cycle {position} leaves the recording with side shift {side_shift}")
            cycle_face = face[face_rows].astype(np.float32)
            cycle_side = side[side_rows].astype(np.float32)
            index = int(cycle.get("cycle_index", position))
            trials.append(
                PosePairTrial(
                    face=cycle_face,
                    side=cycle_side,
                    valid_face=valid_from_points(cycle_face),
                    valid_side=valid_from_points(cycle_side),
                    timestamps=np.arange(len(face_rows), dtype=np.float64) / fps,
                    face_map=face_rows,
                    side_map=side_rows,
                    joint_names=spec.joint_names,
                    person_id=take.subject_id,
                    trial_id=f"cycle_{index:03d}",
                    fps=fps,
                    source_metadata={"alignment_record": str(path), "offset_side_to_face": int(side_shift), "fps": fps, "person_id": take.subject_id, "cycle_index": index},
                )
            )
        return trials

    return load


def lab_reference_loader(reference_root: Path | None, *, side_shift: int = 0):
    """``(person_id, cycle_id) -> (joints, pairs)`` from a per-cycle reference root (``None`` = no reference)."""

    def load(person_id: str, cycle_id: str):
        if reference_root is None:
            return None
        from fusion.analysis.compare_fused_triangulated import load_triangulated_sequence

        cycle_root = Path(reference_root) / f"person_{person_id}" / cycle_id
        if not (cycle_root / "joints_3d_sequence.npz").is_file():
            return None
        joints, pairs = load_triangulated_sequence(cycle_root)
        return joints, [(face, side + int(side_shift)) for face, side in pairs]

    return load


def lab_datamodule(fold_json: Path, subjects: Sequence[str], input_root: Path, cycle_root: Path, reference_root: Path | None, *, side_shift: int = 0, trial_transform=None):
    """The gymnastics data module with the lab takes as its test split (the fold's data settings otherwise)."""
    from omegaconf import OmegaConf

    from fusion.data.gymnastics import GymnasticsDataModule
    from fusion.external.published.evaluate import data_overrides
    from fusion.train import compose_config

    listed = ",".join(f"'{subject}'" for subject in subjects)
    extra = ["data.options.source=raw", f"data.options.split_cycle_root={cycle_root}", f"data.options.persons=[{listed}]", f"data.split.test=[{listed}]"]
    cfg = compose_config(data_overrides("gymnastics", fold_json, extra))
    datamodule = GymnasticsDataModule(
        OmegaConf.to_container(cfg.data, resolve=True),
        trial_loader=lab_trial_loader(input_root, cycle_root, side_shift=side_shift),
        reference_loader=lab_reference_loader(reference_root, side_shift=side_shift),
        trial_transform=trial_transform,
    )
    datamodule.setup("test")
    return datamodule


def _joint_subsets(names: Sequence[str]):
    import torch

    from fusion.external.published.evaluate import COMPARISON_JOINTS

    names = list(names)
    comparison = torch.zeros(len(names), dtype=torch.bool)
    comparison[[names.index(name) for name in COMPARISON_JOINTS]] = True
    return {"comparison12": comparison, "major20": torch.ones(len(names), dtype=torch.bool)}


def predict_samples(datamodule, module, device: str = "cpu") -> list[dict[str, Any]]:
    """The four pose sources of every test sample on its native frames.

    Returns one dict per sample: ``subject``, ``timestamps`` ``[T]``,
    ``cycle_bounds`` ``[C, 2]``, per source ``<name>`` ``[T, 70, 3]`` and
    ``<name>_valid`` ``[T, 70]`` (canonical MHR70 layout), the attached
    reference (``reference`` / ``reference_valid``, native frame, 70-joint
    layout, restricted to the model skeleton) when there is one, and
    ``pa`` = ``{joint_set: {source: [error_sum, entries]}}`` from the
    window-level Procrustes evaluator.
    """
    import torch

    from fusion.analysis.cohort_cycle.model_export import _to_mhr70
    from fusion.analysis.native_measurement import interpolate_cycle_residual
    from fusion.metrics import per_joint_error

    target = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
    windows = datamodule.dataset("test")
    subsets = _joint_subsets(datamodule.skeleton.joint_names)
    accumulated: dict[Any, list] = {}
    procrustes: dict[str, dict[str, dict[str, list[float]]]] = {}
    cursor = 0
    for batch in datamodule.test_dataloader():
        inputs = {k: (v.to(target) if torch.is_tensor(v) else v) for k, v in batch.items() if not k.startswith("reference")}
        with torch.no_grad():
            prediction = module(inputs)
            frame_mask = inputs["frame_mask"][..., None]
            half = torch.full_like(inputs["pose_a"][..., :1], 0.5)
            rule = module.model.fuse_base(inputs["pose_a"], inputs["pose_b"], half, half, inputs["valid_a"] & frame_mask, inputs["valid_b"] & frame_mask, inputs.get("depth_a"), inputs.get("depth_b"))
            rule = rule[0] if isinstance(rule, tuple) else rule
        delta = prediction.delta_pose.float().cpu().numpy()
        valid = prediction.valid.cpu().numpy()
        sources = {
            "face": (batch["pose_a"], batch["valid_a"]),
            "side": (batch["pose_b"], batch["valid_b"]),
            "rule": (rule.float().cpu(), prediction.valid.cpu()),
            "model": (prediction.pose.float().cpu(), prediction.valid.cpu()),
        }
        window_errors = {}
        if bool(batch["reference_valid"].any()):
            for set_name, subset in subsets.items():
                for source, (pose, pose_valid) in sources.items():
                    usable = batch["reference_valid"] & pose_valid & batch["frame_mask"][..., None] & subset
                    errors, mask = per_joint_error(pose, batch["reference"], usable, align="procrustes")
                    window_errors[set_name, source] = (torch.where(mask, errors, torch.zeros_like(errors)).sum(dim=(1, 2)).tolist(), mask.sum(dim=(1, 2)).tolist())
        for b in range(len(delta)):
            descriptor = windows._windows[cursor]
            cursor += 1
            sample = descriptor.sample
            if sample.key not in accumulated:
                accumulated[sample.key] = [sample, np.zeros_like(sample.view_a, dtype=np.float64), np.zeros_like(sample.valid_a, dtype=np.float64)]
            _, sums, counts = accumulated[sample.key]
            start = descriptor.start
            length = min(windows.length, sample.num_frames - start)
            usable = valid[b, :length]
            sums[start : start + length] += np.where(usable[..., None], delta[b, :length], 0.0)
            counts[start : start + length] += usable
            subject = str(sample.subject_id)
            for (set_name, source), (error_sum, entries) in window_errors.items():
                entry = procrustes.setdefault(subject, {}).setdefault(set_name, {}).setdefault(source, [0.0, 0.0])
                entry[0] += float(error_sum[b])
                entry[1] += float(entries[b])
    if cursor != len(windows):
        raise ValueError("test dataloader/window order mismatch")
    natives = {sample.key: sample for sample in datamodule._samples_for("test")}
    results = []
    for key, (phased, sums, counts) in accumulated.items():
        native = natives[key]
        names = list(native.joint_names)

        def tensor(array):
            return torch.from_numpy(np.array(array, copy=True))[None].to(target)

        a, b, va, vb = tensor(native.view_a), tensor(native.view_b), tensor(native.valid_a), tensor(native.valid_b)
        with torch.no_grad():
            rule, rule_valid = module.model.fuse_base(a, b, torch.full_like(a[..., :1], 0.5), torch.full_like(b[..., :1], 0.5), va, vb, tensor(native.depth_a), tensor(native.depth_b))
        rule, rule_valid = rule[0].float().cpu().numpy(), rule_valid[0].cpu().numpy()
        residual = sums / np.maximum(counts, 1)[..., None]
        fused = rule.copy()
        fused += interpolate_cycle_residual(native.timestamps, native.cycle_bounds, phased.timestamps, phased.cycle_bounds, residual)
        result: dict[str, Any] = {
            "subject": str(native.subject_id),
            "timestamps": np.asarray(native.timestamps, dtype=np.float64),
            "cycle_bounds": np.asarray(native.cycle_bounds, dtype=np.int64),
            "depth_a": np.asarray(native.depth_a, dtype=np.float32),
            "depth_b": np.asarray(native.depth_b, dtype=np.float32),
            "pa": procrustes.get(str(native.subject_id), {}),
        }
        for source, points, mask in (("face", native.view_a, native.valid_a), ("side", native.view_b, native.valid_b), ("rule", rule, rule_valid), ("model", fused, rule_valid)):
            result[source], result[f"{source}_valid"] = _to_mhr70(points, mask, names)
        if native.reference is not None:
            result["reference"], result["reference_valid"] = _to_mhr70(native.reference, native.reference_valid, names)
            result["reference_canonical"] = np.asarray(bool(native.reference_canonical))
        results.append(result)
    return results


def fold_models(run_dir: Path = RUN_DIR, manifest: Path = MANIFEST) -> list[dict[str, Any]]:
    """The paper's fold checkpoints, checked against the hashes of the revision manifest."""
    from fusion.external.published.evaluate import fold_files
    from fusion.external.published.model_rows import fold_checkpoint

    recorded = {entry["fold"]: entry for entry in json.loads((PROJECT_ROOT / manifest).read_text(encoding="utf-8"))["datasets"]["gymnastics"]["checkpoints"]}
    models = []
    for fold in fold_files("gymnastics"):
        checkpoint = fold_checkpoint(PROJECT_ROOT / run_dir, fold.stem)
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if digest != recorded[fold.stem]["sha256"]:
            raise ValueError(f"{checkpoint}: not the checkpoint of the revision manifest")
        models.append({"fold": fold.stem, "fold_json": fold, "checkpoint": checkpoint, "sha256": digest, "epoch_zero_based": recorded[fold.stem]["epoch_zero_based"]})
    return models


def sample_rows(cycle_root: Path, subject: str) -> np.ndarray:
    """Mapping rows of a take's concatenated cycles (the order of the predictions' frames)."""
    record = json.loads(record_path(cycle_root, subject).read_text(encoding="utf-8"))
    spans = sorted((int(c["face_video_frames"]["start"]), int(c["face_video_frames"]["end"])) for c in record["cycles"])
    return np.concatenate([np.arange(start, end) for start, end in spans])


def run_predictions(subjects: Sequence[str], input_root: Path, cycle_root: Path, output: Path, *, reference_root: Path | None = None, side_shift: int = 0, device: str = "cpu", folds: Sequence[str] | None = None, models: Sequence[dict[str, Any]] | None = None) -> dict:
    """Predict the lab takes with every model and save one file per model directory and take.

    ``models`` defaults to the paper's private fold models, each of which
    predicts every take into ``<output>/<fold>``. A model may name the takes
    it predicts (``subjects``) and its directory (``directory``): the
    leave-one-participant-out models predict only their held-out participant
    and share one directory, so each take has exactly one prediction.
    """
    from fusion.external.published.model_rows import load_module

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    provenance = []
    requested = list(subjects)
    for model in (fold_models() if models is None else models):
        if folds and model["fold"] not in folds:
            continue
        subjects = [s for s in requested if s in model["subjects"]] if "subjects" in model else requested
        if not subjects:
            continue
        directory = model.get("directory", model["fold"])
        datamodule = lab_datamodule(model["fold_json"], subjects, input_root, cycle_root, reference_root, side_shift=side_shift)
        module = load_module(model["checkpoint"], device)
        for result in predict_samples(datamodule, module, device):
            rows = sample_rows(cycle_root, result["subject"])
            fps = float(json.loads(record_path(cycle_root, result["subject"]).read_text(encoding="utf-8"))["metadata"]["fps"])
            if len(rows) != len(result["timestamps"]) or not np.allclose((rows - rows[0]) / fps, result["timestamps"]):
                raise ValueError(f"{result['subject']}: prediction frames do not match the cycle record")
            target = output / directory / f"person_{result['subject']}.npz"
            target.parent.mkdir(parents=True, exist_ok=True)
            arrays = {k: v for k, v in result.items() if isinstance(v, np.ndarray)}
            np.savez_compressed(target, rows=rows, side_shift=np.int64(side_shift), pa=json.dumps(result["pa"]), **arrays)
        provenance.append({"fold": model["fold"], "checkpoint": str(model["checkpoint"]), "sha256": model["sha256"], "epoch_zero_based": model.get("epoch_zero_based"), "directory": directory, "subjects": list(subjects)})
        print(f"[lab/predict] {model['fold']}: {len(subjects)} takes -> {output / directory}", flush=True)
        del module, datamodule
    summary = {"input_root": str(input_root), "cycle_root": str(cycle_root), "reference_root": str(reference_root) if reference_root else None, "side_shift": int(side_shift), "subjects": requested, "checkpoints": provenance}
    (output / "provenance.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary

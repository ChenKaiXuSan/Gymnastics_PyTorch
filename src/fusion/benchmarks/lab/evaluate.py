"""Trunk descriptors of stored predictions against a reference.

The loop is the inner loop of
:func:`fusion.analysis.native_measurement.evaluate_native` (protocol version
2): the reference is canonicalised from its own hips and shoulders, the four
sources and the reference share one validity mask per cycle, and
:func:`~fusion.analysis.native_measurement.cycle_descriptors` computes ROM,
speed and jerk under the three measurement protocols.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

MEASUREMENTS = ("native", "decimate2", "savgol100ms")


def restrict_to_skeleton(points70: np.ndarray, joint_indices: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Keep the model skeleton's joints of a ``[T, 70, 3]`` reference (NaN = missing), as the data module does."""
    keep = np.zeros(70, dtype=bool)
    keep[list(joint_indices)] = True
    valid = np.isfinite(points70).all(axis=-1) & keep
    return np.where(valid[..., None], points70, 0.0).astype(np.float32), valid


def major_joint_indices() -> list[int]:
    from fusion.skeleton import build_common_skeleton

    return list(build_common_skeleton("mhr70_major").source_indices)


def score_cycles(poses: dict[str, np.ndarray], masks: dict[str, np.ndarray], timestamps: np.ndarray, cycle_bounds: Sequence[Sequence[int]], reference: np.ndarray, reference_valid: np.ndarray, *, reference_canonical: bool = False, meta: dict[str, Any] | None = None) -> tuple[list[dict], list[dict]]:
    """Descriptor rows of one sample.

    Args:
        poses: Source name -> ``[T, 70, 3]`` canonical pose.
        masks: Source name -> ``[T, 70]`` validity.
        timestamps: ``[T]`` seconds.
        cycle_bounds: ``(start, end)`` frame ranges.
        reference: ``[T, 70, 3]`` reference (zeros where invalid).
        reference_valid: ``[T, 70]`` reference validity.
        reference_canonical: The reference is already in the canonical frame.
        meta: Columns copied to every row.

    Returns:
        ``(rows, exclusions)``.
    """
    from fusion.analysis.native_measurement import CORE, METRICS, cycle_descriptors
    from fusion.sample import canonicalize_view

    reference, reference_valid = np.asarray(reference, dtype=np.float32), np.asarray(reference_valid, dtype=bool)
    if not reference_canonical:
        reference, reference_valid, _ = canonicalize_view(reference, reference_valid)
    poses = {**poses, "reference": reference}
    masks = {**masks, "reference": reference_valid}
    rows, exclusions = [], []
    for cycle, (n0, n1) in enumerate(np.asarray(cycle_bounds).tolist()):
        cycle_meta = {**(meta or {}), "cycle": cycle, "frames": n1 - n0}
        common = np.ones(n1 - n0, dtype=bool)
        for name in poses:
            common &= masks[name][n0:n1][:, CORE].all(1)
            common &= np.isfinite(poses[name][n0:n1][:, CORE]).all((1, 2))
        t = timestamps[n0:n1]
        for protocol in MEASUREMENTS:
            try:
                values = {name: cycle_descriptors(p[n0:n1], t, common, protocol=protocol) for name, p in poses.items()}
            except ValueError as exc:
                exclusions.append({**cycle_meta, "protocol": protocol, "reason": str(exc), "valid_frames": int(common.sum())})
                continue
            for variant in poses:
                if variant == "reference":
                    continue
                row = {**cycle_meta, "protocol": protocol, "variant": variant, "valid_frames": int(common.sum())}
                for metric in METRICS:
                    value, target = values[variant][metric], values["reference"][metric]
                    row[metric], row[metric + "_reference"] = value, target
                    row[metric + "_bias"], row[metric + "_error"] = value - target, abs(value - target)
                rows.append(row)
    return rows, exclusions


def load_prediction(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as data:
        loaded = {key: data[key] for key in data.files}
    loaded["pa"] = json.loads(str(loaded["pa"]))
    return loaded


def score_predictions(prediction_root: Path, references: dict[str, np.ndarray] | None = None, *, extra_sources: dict[str, dict[str, np.ndarray]] | None = None) -> tuple[list[dict], list[dict], list[dict]]:
    """Score every stored prediction file.

    Args:
        prediction_root: Output of :func:`fusion.benchmarks.lab.predict.run_predictions`.
        references: Subject -> ``[rows, 70, 3]`` world-frame reference indexed
            by mapping row (NaN = missing). ``None`` uses the reference stored
            with the predictions (the one attached at inference).
        extra_sources: Optional subject -> ``[rows, 70, 3]`` world-frame poses
            scored as additional sources (canonicalised like the reference).

    Returns:
        ``(descriptor_rows, exclusions, procrustes_rows)``.
    """
    from fusion.sample import canonicalize_view

    joints = major_joint_indices()
    rows, exclusions, procrustes = [], [], []
    for path in sorted(Path(prediction_root).glob("fold_*/person_*.npz")):
        fold, data = path.parent.name, load_prediction(path)
        subject = path.stem.removeprefix("person_")
        poses = {name: data[name] for name in ("face", "side", "rule", "model")}
        masks = {name: data[f"{name}_valid"] for name in poses}
        if references is None:
            reference, reference_valid = data["reference"], data["reference_valid"]
            canonical = bool(data["reference_canonical"])
        else:
            reference, reference_valid = restrict_to_skeleton(references[subject][data["rows"]], joints)
            canonical = False
        for name, by_subject in (extra_sources or {}).items():
            points, valid = restrict_to_skeleton(by_subject[subject][data["rows"]], joints)
            poses[name], masks[name], _ = canonicalize_view(points, valid)
        scored, dropped = score_cycles(poses, masks, data["timestamps"], data["cycle_bounds"], reference, reference_valid, reference_canonical=canonical, meta={"fold": fold, "subject": subject})
        rows.extend(scored)
        exclusions.extend(dropped)
        for joint_set, by_source in data["pa"].items():
            for source, (error_sum, entries) in by_source.items():
                if entries > 0:
                    procrustes.append({"fold": fold, "subject": subject, "joint_set": joint_set, "variant": source, "pa_mpjpe_mm": 1000.0 * error_sum / entries, "entries": int(entries)})
    return rows, exclusions, procrustes

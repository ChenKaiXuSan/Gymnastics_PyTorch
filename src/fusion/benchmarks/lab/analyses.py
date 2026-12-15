"""The secondary analyses of the laboratory validation (protocol sections 4-7).

    bridge            same-source reference against the 10-camera reference (B)
    sync-estimation   field offset estimators on known offsets (C1)
    sync-sensitivity  descriptor errors against a synchronisation error (C2)
    gt-noise          split-half difference of the reference's descriptors (D)
    geometry          camera directions in the body frame, laboratory against private
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .cycles import record_path
from .stats import METRICS
from .takes import LabTake

MEASUREMENTS = ("native", "decimate2", "savgol100ms")


def cycle_frames(cycle_root: Path, subject: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows, timestamps and cycle bounds of a take's concatenated cycles (the data module's layout)."""
    record = json.loads(record_path(cycle_root, subject).read_text(encoding="utf-8"))
    spans = sorted((int(c["face_video_frames"]["start"]), int(c["face_video_frames"]["end"])) for c in record["cycles"])
    rows = np.concatenate([np.arange(start, end) for start, end in spans])
    edges = np.cumsum([0] + [end - start for start, end in spans])
    return rows, (rows - rows[0]) / float(record["metadata"]["fps"]), np.stack([edges[:-1], edges[1:]], axis=1)


def compare_row_sources(sources: dict[str, dict[str, np.ndarray]], reference: dict[str, np.ndarray], cycle_root: Path, subjects: Sequence[str]) -> tuple[list[dict], list[dict]]:
    """Descriptors of row-indexed world-frame poses against a row-indexed reference, per cycle."""
    from fusion.sample import canonicalize_view

    from .evaluate import major_joint_indices, restrict_to_skeleton, score_cycles

    joints = major_joint_indices()
    rows_out, exclusions = [], []
    for subject in subjects:
        rows, timestamps, bounds = cycle_frames(cycle_root, subject)
        poses, masks = {}, {}
        for name, by_subject in sources.items():
            points, valid = restrict_to_skeleton(by_subject[subject][rows], joints)
            poses[name], masks[name], _ = canonicalize_view(points, valid)
        target, target_valid = restrict_to_skeleton(reference[subject][rows], joints)
        scored, dropped = score_cycles(poses, masks, timestamps, bounds, target, target_valid, meta={"fold": "none", "subject": subject})
        rows_out.extend(scored)
        exclusions.extend(dropped)
    return rows_out, exclusions


def summarize_sources(rows: list[dict], subjects: Sequence[str]) -> dict[str, Any]:
    """Participant-level mean absolute and signed difference per measurement protocol, source and descriptor."""
    import pandas as pd

    table = pd.DataFrame(rows)
    if table.empty:
        return {}
    table["subject"] = table["subject"].astype(str)
    table = table[table["subject"].isin(list(subjects))]
    summary: dict[str, Any] = {}
    for (protocol, variant), block in table.groupby(["protocol", "variant"]):
        person = block.groupby("subject")[[f"{m}_{s}" for m in METRICS for s in ("error", "bias", "reference")] + list(METRICS)].mean()
        summary.setdefault(protocol, {})[variant] = {
            "cycles": int(len(block)),
            **{metric: {
                "abs_difference_mean_of_participants": float(person[f"{metric}_error"].mean()),
                "signed_difference_mean_of_participants": float(person[f"{metric}_bias"].mean()),
                "abs_difference_participants": {s: float(v) for s, v in person[f"{metric}_error"].items()},
                "signed_difference_participants": {s: float(v) for s, v in person[f"{metric}_bias"].items()},
                "value_mean": float(person[metric].mean()),
                "reference_mean": float(person[f"{metric}_reference"].mean()),
            } for metric in METRICS},
        }
    return summary


def _write(path: Path, payload: Any) -> Any:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else float(o)) + "\n", encoding="utf-8")
    return payload


def _groups(takes: Sequence[LabTake]) -> dict[str, list[str]]:
    return {"standard": [t.subject_id for t in takes if t.standard], "nonstandard": [t.subject_id for t in takes if not t.standard]}


def run_bridge(output: Path, takes: Sequence[LabTake], *, source: str = "field", predictions: str = "field") -> dict[str, Any]:
    """Analysis B: build both same-source references, compare them with the 10-camera reference, and rescore the predictions against them."""
    import pandas as pd

    from . import evaluate, same_source, stats
    from .reference import load_packaged_reference

    cycle_root, input_root = output / "cycles", output / f"inputs_{source}"
    # The upright RX0 intrinsics describe the original frames only; the package's own SAM3D results live in rectified images.
    for take in takes:
        for view in ("face", "side"):
            summary = same_source.view_dir(input_root, take, view) / "run_summary.json"
            if not summary.is_file() or json.loads(summary.read_text(encoding="utf-8")).get("source") != "field":
                raise ValueError(f"{summary}: the same-source reference needs completed field inputs")
    references, extrinsics = same_source.build(takes, input_root, cycle_root)
    for kind, by_subject in references.items():
        target = output / "reference_same_source" / kind
        target.mkdir(parents=True, exist_ok=True)
        for subject, points in by_subject.items():
            np.savez_compressed(target / f"person_{subject}.npz", points=points)
    packaged = {take.subject_id: load_packaged_reference(take) for take in takes}
    groups = _groups(takes)
    result: dict[str, Any] = {"extrinsics": extrinsics, "against_reference": {}, "sources_scored_against": {}}
    rows, exclusions = compare_row_sources(references, packaged, cycle_root, [t.subject_id for t in takes])
    target = output / "results" / "bridge"
    target.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(target / "same_source_vs_reference_cycles.csv", index=False)
    for group, subjects in groups.items():
        if subjects:
            result["against_reference"][group] = summarize_sources(rows, subjects)
    for kind, by_subject in references.items():
        scored, dropped, _ = evaluate.score_predictions(output / "predictions" / predictions, by_subject)
        summary = stats.write_tables(scored, dropped, [], target / f"sources_vs_{kind}", groups=groups)
        result["sources_scored_against"][kind] = {group: payload["measurement"].get("native") for group, payload in summary["groups"].items()}
    return _write(target / "summary.json", result)


def run_sync_estimation(output: Path, takes: Sequence[LabTake], *, source: str = "field", ffmpeg: str | None = None) -> dict[str, Any]:
    """Analysis C1: the field offset estimators on known synthetic offsets."""
    from . import sync

    rows = []
    for take in takes:
        rows.extend(sync.evaluate_take(take, output / f"inputs_{source}", ffmpeg=ffmpeg))
        print(f"[lab/sync] {take.subject_id}: {len(sync.OFFSETS)} offsets", flush=True)
    summary: dict[str, Any] = {"rows": rows, "estimators": {}}
    for key in ("keypoint_dtw", "audio_xcorr", "chosen"):
        errors = np.array([row[f"{key}_error"] for row in rows if row[f"{key}_error"] is not None], dtype=float)
        if len(errors):
            summary["estimators"][key] = {"estimates": int(len(errors)), "mean_signed_error_frames": float(errors.mean()), "mean_abs_error_frames": float(np.abs(errors).mean()), "median_abs_error_frames": float(np.median(np.abs(errors))), "max_abs_error_frames": float(np.abs(errors).max()), "within_1_frame": float((np.abs(errors) <= 1).mean()), "within_2_frames": float((np.abs(errors) <= 2).mean())}
    chosen = [row["chosen_source"] for row in rows]
    summary["chosen_source_counts"] = {name: chosen.count(name) for name in sorted(set(chosen))}
    return _write(output / "results" / "sync_estimation" / "summary.json", summary)


def run_sync_sensitivity(output: Path, takes: Sequence[LabTake], shifts: Sequence[int], *, source: str = "field") -> dict[str, Any]:
    """Analysis C2: descriptor and pose errors of every source against a known synchronisation error (needs the shifted predictions)."""
    from . import evaluate, stats

    groups = _groups(takes)
    summary: dict[str, Any] = {"shifts": {}}
    for shift in sorted(shifts):
        name = source if shift == 0 else f"{source}_shift{shift:+d}"
        scored, dropped, procrustes = evaluate.score_predictions(output / "predictions" / name)
        tables = stats.write_tables(scored, dropped, procrustes, output / "results" / "sync_sensitivity" / name, groups=groups)
        standard = tables["groups"].get("standard")
        if not standard or "native" not in standard["measurement"]:
            continue
        native = standard["measurement"]["native"]
        summary["shifts"][str(shift)] = {
            "cycles": native["cycles"],
            "errors": {variant: {metric: entry[metric]["error_mean_of_participants"] for metric in METRICS} for variant, entry in native["sources"].items()},
            "procrustes_mm": {joint_set: {variant: value["mean_of_participants"] for variant, value in by_variant.items()} for joint_set, by_variant in standard.get("procrustes_mm", {}).items()},
        }
    return _write(output / "results" / "sync_sensitivity" / "summary.json", summary)


def run_gt_noise(output: Path, takes: Sequence[LabTake]) -> dict[str, Any]:
    """Analysis D: re-triangulate the major joints from camera subsets and compare the descriptors.

    Both triangulation variants of :mod:`fusion.benchmarks.lab.gt_noise` are
    run; ``floor_variant`` names the one the wording rule uses.
    """
    import pandas as pd

    from . import gt_noise
    from .evaluate import major_joint_indices
    from .reference import load_packaged_reference

    joints = major_joint_indices()
    cycle_root = output / "cycles"
    packaged = {take.subject_id: load_packaged_reference(take) for take in takes}
    trunk = {"left-shoulder": 5, "right-shoulder": 6, "left-hip": 9, "right-hip": 10}
    subjects = [take.subject_id for take in takes]
    groups = _groups(takes)
    target = output / "results" / "gt_noise"
    target.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {"cameras": {"all10": list(gt_noise.RING), **{k: list(v) for k, v in gt_noise.HALVES.items()}}, "floor_variant": gt_noise.FLOOR_VARIANT, "variants": {}}
    for variant, gate in gt_noise.VARIANTS.items():
        triangulated: dict[str, dict[str, np.ndarray]] = {"all10": {}, "half_a": {}, "half_b": {}}
        positions: dict[str, Any] = {}
        for take in takes:
            for name, cameras in (("all10", gt_noise.RING), *gt_noise.HALVES.items()):
                triangulated[name][take.subject_id], _ = gt_noise.triangulate_take(take, cameras, joints, gate_px=gate)
            rows, _, _ = cycle_frames(cycle_root, take.subject_id)
            positions[take.subject_id] = {
                joint: {
                    "all10_vs_packaged_median_mm": float(1000 * np.nanmedian(np.linalg.norm(triangulated["all10"][take.subject_id][rows, index] - packaged[take.subject_id][rows, index], axis=1))),
                    "half_a_vs_half_b_median_mm": float(1000 * np.nanmedian(np.linalg.norm(triangulated["half_a"][take.subject_id][rows, index] - triangulated["half_b"][take.subject_id][rows, index], axis=1))),
                }
                for joint, index in trunk.items()
            }
            print(f"[lab/gt-noise] {variant} {take.subject_id}: triangulated", flush=True)
        comparisons = {
            "half_a_vs_half_b": ({"half_a": triangulated["half_a"]}, triangulated["half_b"]),
            "all10_vs_packaged": ({"all10": triangulated["all10"]}, packaged),
            "halves_vs_packaged": ({"half_a": triangulated["half_a"], "half_b": triangulated["half_b"]}, packaged),
        }
        entry: dict[str, Any] = {"gate_px": gate, "joint_positions": positions, "comparisons": {}}
        for name, (sources, reference) in comparisons.items():
            rows, exclusions = compare_row_sources(sources, reference, cycle_root, subjects)
            pd.DataFrame(rows).to_csv(target / f"{variant}_{name}_cycles.csv", index=False)
            pd.DataFrame(exclusions).to_csv(target / f"{variant}_{name}_exclusions.csv", index=False)
            entry["comparisons"][name] = {group: summarize_sources(rows, members) for group, members in groups.items() if members}
        result["variants"][variant] = entry
    return _write(target / "summary.json", result)


def axis_angles(axes: np.ndarray) -> dict[str, float]:
    """Mean optical-axis direction in the body frame (x lateral, y long axis, z antero-posterior).

    Returns the horizontal angle between the optical axis and the
    antero-posterior axis folded to 0-90 degrees (0 = along it, from the front
    or from behind; 90 = lateral, from either side -- the fusion rule uses
    ``d d^T`` and does not see the sign), the unfolded azimuth
    ``atan2(x, z)`` in -180..180, and the elevation above the horizontal
    plane, in degrees.
    """
    usable = np.linalg.norm(axes, axis=1) > 0.5
    mean = axes[usable].mean(axis=0)
    mean = mean / np.linalg.norm(mean)
    return {
        "horizontal_from_frontal_deg": float(np.degrees(np.arctan2(abs(mean[0]), abs(mean[2])))),
        "azimuth_deg": float(np.degrees(np.arctan2(mean[0], mean[2]))),
        "elevation_deg": float(np.degrees(np.arcsin(np.clip(mean[1], -1.0, 1.0)))),
        "axis": [float(v) for v in mean],
    }


def run_geometry(output: Path, takes: Sequence[LabTake], *, predictions: str = "field", private_persons: Sequence[str] | None = None) -> dict[str, Any]:
    """Camera directions in the body frame: laboratory takes against the private recordings."""
    from omegaconf import OmegaConf

    from fusion.data import build_datamodule
    from fusion.external.published.evaluate import data_overrides, fold_files
    from fusion.train import compose_config

    from .evaluate import load_prediction

    lab: dict[str, Any] = {}
    for take in takes:
        path = sorted((output / "predictions" / predictions).glob(f"fold_*/person_{take.subject_id}.npz"))[0]
        data = load_prediction(path)
        entry = {"face": axis_angles(data["depth_a"]), "side": axis_angles(data["depth_b"])}
        entry["between_views_deg"] = float(np.degrees(np.arccos(np.clip(float(np.dot(entry["face"]["axis"], entry["side"]["axis"])), -1.0, 1.0))))
        lab[take.subject_id] = entry
    extra = [] if private_persons is None else [f"data.options.persons=[{','.join(repr(str(p)) for p in private_persons)}]"]
    cfg = compose_config(data_overrides("gymnastics", fold_files("gymnastics")[0], extra))
    datamodule = build_datamodule(OmegaConf.to_container(cfg.data, resolve=True))
    samples = datamodule.load_samples()
    private = []
    for sample in samples:
        entry = {"face": axis_angles(sample.depth_a), "side": axis_angles(sample.depth_b)}
        entry["between_views_deg"] = float(np.degrees(np.arccos(np.clip(float(np.dot(entry["face"]["axis"], entry["side"]["axis"])), -1.0, 1.0))))
        private.append(entry)

    def spread(values: Sequence[float]) -> dict[str, float]:
        array = np.asarray(values, dtype=float)
        return {"min": float(array.min()), "p05": float(np.percentile(array, 5)), "median": float(np.median(array)), "p95": float(np.percentile(array, 95)), "max": float(array.max())}

    quantities = {
        "face_horizontal_from_frontal_deg": lambda e: e["face"]["horizontal_from_frontal_deg"],
        "face_elevation_deg": lambda e: e["face"]["elevation_deg"],
        "side_horizontal_from_frontal_deg": lambda e: e["side"]["horizontal_from_frontal_deg"],
        "side_elevation_deg": lambda e: e["side"]["elevation_deg"],
        "between_views_deg": lambda e: e["between_views_deg"],
    }
    summary = {
        "private_persons": len(private),
        "private_face_azimuth_deg": spread([entry["face"]["azimuth_deg"] for entry in private]),
        "private_side_camera_on_positive_x": int(sum(entry["side"]["azimuth_deg"] > 0 for entry in private)),
        "lab_azimuth_deg": {subject: {"face": entry["face"]["azimuth_deg"], "side": entry["side"]["azimuth_deg"]} for subject, entry in lab.items()},
        "quantities": {},
    }
    for name, getter in quantities.items():
        distribution = np.array([getter(entry) for entry in private])
        summary["quantities"][name] = {
            "private": spread(distribution),
            "lab": {subject: {"value": getter(entry), "private_percentile": float((distribution < getter(entry)).mean() * 100)} for subject, entry in lab.items()},
        }
    return _write(output / "results" / "geometry" / "summary.json", summary)


def _line_azimuth(points: np.ndarray, left: int, right: int, vertical: np.ndarray, basis: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Unwrapped azimuth (rad) of the left-to-right line of two joints in the plane normal to ``vertical``."""
    line = points[:, right] - points[:, left]
    line = line - np.outer(line @ vertical, vertical)
    angle = np.arctan2(line @ basis[1], line @ basis[0])
    finite = np.isfinite(angle)
    angle[finite] = np.unwrap(angle[finite])  # a missing row must not turn the rest of the series into NaN
    return angle


def run_line_decomposition(output: Path, takes: Sequence[LabTake], *, source: str = "field") -> dict[str, Any]:
    """Exploratory, not part of the protocol: shoulder-line and hip-line rotation of each view against the reference.

    The trunk descriptor is the shoulder line's angle relative to the pelvis
    line. To see which of the two lines a single-view estimate gets wrong,
    each view's keypoints are rotated into the calibrated world frame (the
    calibration is used for this diagnosis only) and the azimuth of both
    lines about the participant's long axis is compared with the reference:
    per cycle the range (Q95 - Q05) of each line's azimuth, and per take the
    regression slope of the view's azimuth on the reference's (1 = same
    amplitude).
    """
    from .cycles import load_view_rows
    from .reference import load_packaged_reference
    from .same_source import upright_camera
    from .takes import load_frame_mapping

    joints = {"left-shoulder": 5, "right-shoulder": 6, "left-hip": 9, "right-hip": 10}
    cameras = {view: upright_camera(view) for view in ("face", "side")}
    result: dict[str, Any] = {"takes": {}}
    for take in takes:
        rows, _, bounds = cycle_frames(output / "cycles", take.subject_id)
        reference = load_packaged_reference(take, drop_filled=False)[rows]
        trunk = (reference[:, 5] + reference[:, 6]) / 2 - (reference[:, 9] + reference[:, 10]) / 2
        vertical = np.nanmean(trunk, axis=0)
        vertical /= np.linalg.norm(vertical)
        first = np.cross(vertical, cameras["face"]["R"][2])  # horizontal axis normal to the frontal camera's optical axis
        first /= np.linalg.norm(first)
        basis = (first, np.cross(vertical, first))
        total = len(load_frame_mapping(take)["seconds"])
        series = {"reference": reference}
        for view in ("face", "side"):
            keypoints, _ = load_view_rows(output / f"inputs_{source}", take, view, total)
            series[view] = keypoints[rows] @ cameras[view]["R"]  # camera-frame row vectors -> world directions
        azimuth = {name: {"shoulders": _line_azimuth(points, joints["left-shoulder"], joints["right-shoulder"], vertical, basis), "hips": _line_azimuth(points, joints["left-hip"], joints["right-hip"], vertical, basis)} for name, points in series.items()}
        entry: dict[str, Any] = {}
        for name, lines in azimuth.items():
            lines["trunk"] = lines["shoulders"] - lines["hips"]
            entry[name] = {}
            for line, values in lines.items():
                ranges = [float(np.degrees(np.nanquantile(values[a:b], 0.95) - np.nanquantile(values[a:b], 0.05))) for a, b in bounds if np.isfinite(values[a:b]).mean() > 0.8]
                entry[name][f"{line}_range_deg"] = float(np.mean(ranges)) if ranges else float("nan")
                entry[name][f"{line}_cycles"] = len(ranges)
                if name != "reference":
                    target = azimuth["reference"][line] if line != "trunk" else azimuth["reference"]["shoulders"] - azimuth["reference"]["hips"]
                    slopes = []
                    for a, b in bounds:
                        x, y = target[a:b], values[a:b]
                        ok = np.isfinite(x) & np.isfinite(y)
                        if ok.sum() > 30:
                            x0, y0 = x[ok] - x[ok].mean(), y[ok] - y[ok].mean()
                            slopes.append(float((x0 @ y0) / (x0 @ x0)))
                    entry[name][f"{line}_slope"] = float(np.mean(slopes)) if slopes else float("nan")
        result["takes"][take.subject_id] = entry
    standard = [take.subject_id for take in takes if take.standard and take.subject_id in result["takes"]]
    result["standard_mean"] = {name: {key: float(np.nanmean([result["takes"][s][name][key] for s in standard])) for key in result["takes"][standard[0]][name]} for name in ("reference", "face", "side")} if standard else {}
    return _write(output / "results" / "exploratory_line_decomposition" / "summary.json", result)


def run_input_check(output: Path, takes: Sequence[LabTake], *, source: str = "field") -> dict[str, Any]:
    """Descriptive check of the SAM3D inputs: is the detected person the participant in every frame?

    The 10-camera reference is projected into each upright input image and
    compared with the SAM3D 2D keypoints of the 12 comparison joints. The
    arm joints are also compared with the input shifted by up to two rows:
    the smallest distance at lag 0 means the two are paired frame-exactly.
    Nothing is excluded on this basis; the counts are reported.
    """
    from fusion.external.published.evaluate import COMPARISON_JOINTS
    from fusion.skeleton import MHR70_JOINT_NAMES

    from . import gt_noise
    from .reference import load_packaged_reference
    from .same_source import load_keypoints_2d, upright_camera

    joints = [MHR70_JOINT_NAMES.index(name) for name in COMPARISON_JOINTS]
    arms = [index for index, name in zip(joints, COMPARISON_JOINTS) if "elbow" in name or "wrist" in name]
    if len(arms) != 4:
        raise ValueError(f"expected two elbows and two wrists among the comparison joints, found {len(arms)}")
    LAGS = (-2, -1, 0, 1, 2)
    result: dict[str, Any] = {}
    for take in takes:
        reference = load_packaged_reference(take, drop_filled=False)
        rows, _, _ = cycle_frames(output / "cycles", take.subject_id)
        entry = {}
        for view in ("face", "side"):
            camera = upright_camera(view)
            detected = load_keypoints_2d(output / f"inputs_{source}", take, view, len(reference))
            distance = np.full(len(reference), np.nan)
            for row in range(len(reference)):
                points = reference[row, joints]
                ok = np.isfinite(points).all(axis=1) & np.isfinite(detected[row, joints]).all(axis=1)
                if ok.sum() >= 6:
                    distance[row] = np.median(np.linalg.norm(gt_noise.project(points[ok], camera) - detected[row, joints][ok], axis=1))
            in_cycles = distance[rows]
            # Frame pairing: the arm joints of the reference at row r against the input at row r + lag.
            projected = np.stack([gt_noise.project(reference[row, arms], camera) for row in rows])
            lag_scan = {}
            for lag in LAGS:
                shifted = np.clip(np.asarray(rows) + lag, 0, len(reference) - 1)
                lag_scan[str(lag)] = float(np.nanmedian(np.linalg.norm(projected - detected[shifted][:, arms], axis=-1)))
            entry[view] = {
                "arm_median_px_by_lag": lag_scan,
                "best_lag": int(min(lag_scan, key=lag_scan.get)),
                "rows": int(len(reference)),
                "rows_without_input": int((~np.isfinite(detected[:, joints[0], 0])).sum()),
                "median_px": float(np.nanmedian(distance)),
                "p95_px": float(np.nanpercentile(distance, 95)),
                "max_px": float(np.nanmax(distance)),
                "rows_over_100px": int((distance > 100).sum()),
                "cycle_rows": int(len(rows)),
                "cycle_rows_over_100px": int((in_cycles > 100).sum()),
                "cycle_rows_median_px": float(np.nanmedian(in_cycles)),
            }
        result[take.subject_id] = entry
    return _write(output / "results" / "input_check" / "summary.json", result)


def run_length_sensitivity(output: Path, *, name: str = "field", ratio: float = 1.5) -> dict[str, Any]:
    """Post hoc, not part of the protocol: the primary summary without cycles much longer than the take's median.

    The detector has no duration filter, so a missed boundary leaves two
    physical cycles in one record entry. Cycles longer than ``ratio`` times
    the take's median length are dropped here to show what they change.
    """
    import pandas as pd

    from . import stats
    from .takes import standard_subjects

    table = pd.read_csv(output / "results" / name / "cycles.csv", dtype={"subject": str})
    lengths = table.drop_duplicates(["subject", "cycle"])[["subject", "cycle", "frames"]]
    median = lengths.groupby("subject")["frames"].transform("median")
    long_cycles = lengths[lengths["frames"] > ratio * median]
    kept = table.merge(long_cycles[["subject", "cycle"]].assign(drop=True), on=["subject", "cycle"], how="left")
    kept = kept[kept["drop"].isna()].drop(columns="drop")
    summary = {"ratio": ratio, "dropped": long_cycles.to_dict("records")}
    if len(long_cycles):
        summary["native"] = stats.summarize(kept, subjects=[s for s in standard_subjects() if s in set(kept["subject"])], protocol="native")
    return _write(output / "results" / f"{name}_length_sensitivity" / "summary.json", summary)


def run_bias_structure(output: Path, *, name: str = "field") -> dict[str, Any]:
    """Post hoc, not part of the protocol: how each source's errors are structured across and within participants.

    On the fold-averaged native cycles of the standard takes, per source and
    for ROM and speed:

    - the participants' mean bias with its t interval (participants - 1
      degrees of freedom);
    - the least-squares line of the participants' mean estimate on their mean
      reference (a slope below 1 means that differences between people are
      compressed), with the Pearson and Spearman correlations;
    - the pooled within-participant slope and correlation of the cycle values
      after each participant's means are removed (does the estimate follow a
      person's cycle-to-cycle changes).

    Five participants: every number here is descriptive.
    """
    import pandas as pd
    from scipy import stats as scipy_stats

    from . import stats
    from .takes import standard_subjects

    table = pd.read_csv(output / "results" / name / "cycles.csv", dtype={"subject": str})
    table = table[(table["protocol"] == "native") & table["subject"].isin(standard_subjects())]
    averaged = stats.fold_average(table)
    result: dict[str, Any] = {"participants": sorted(averaged["subject"].unique().tolist()), "metrics": {}}
    for metric in ("rom_deg", "speed_p95_deg_s"):
        entry: dict[str, Any] = {}
        for source in ("face", "side", "rule", "model"):
            cycles = averaged[averaged["variant"] == source]
            person = cycles.groupby("subject")[[metric, f"{metric}_reference", f"{metric}_bias"]].mean()
            bias = person[f"{metric}_bias"].to_numpy()
            half = float(scipy_stats.t.ppf(0.975, len(bias) - 1) * bias.std(ddof=1) / np.sqrt(len(bias)))
            slope, intercept = np.polyfit(person[f"{metric}_reference"], person[metric], 1)
            x = (cycles[f"{metric}_reference"] - cycles.groupby("subject")[f"{metric}_reference"].transform("mean")).to_numpy()
            y = (cycles[metric] - cycles.groupby("subject")[metric].transform("mean")).to_numpy()
            entry[source] = {
                "bias_mean_of_participants": float(bias.mean()),
                "bias_ci95_t": [float(bias.mean() - half), float(bias.mean() + half)],
                "between_slope": float(slope),
                "between_intercept": float(intercept),
                "between_pearson": float(np.corrcoef(person[f"{metric}_reference"], person[metric])[0, 1]),
                "between_spearman": float(scipy_stats.spearmanr(person[f"{metric}_reference"], person[metric])[0]),
                "within_slope": float((x @ y) / (x @ x)),
                "within_pearson": float(np.corrcoef(x, y)[0, 1]),
                "within_sd_of_reference": float(x.std(ddof=1)),
                "participant_means": {subject: {"estimate": float(row[metric]), "reference": float(row[f"{metric}_reference"])} for subject, row in person.iterrows()},
            }
        result["metrics"][metric] = entry
    return _write(output / "results" / f"{name}_bias_structure" / "summary.json", result)

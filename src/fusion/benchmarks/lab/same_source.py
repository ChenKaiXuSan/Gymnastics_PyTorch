"""A same-source reference for the laboratory takes (protocol section 5).

The private recordings have no independent reference: theirs is triangulated
from the SAM3D 2D keypoints of the two input videos, with each camera's
calibrated intrinsics and a relative pose estimated from those keypoints
(``pseudo_gt``). This module builds the same reference for the laboratory
takes so it can be compared with the 10-camera reference:

* ``estimated``: the private recipe -- essential matrix over the two views'
  keypoints, metric scale from the monocular predictions
  (:func:`pseudo_gt.estimate_extrinsics.fit_person`, same sample count and
  RANSAC threshold);
* ``calibrated``: the same triangulation with the relative pose of the RX0
  calibration, which isolates what sharing the 2D keypoints costs.

The input videos are stored landscape and processed upright, so the RX0
calibration is rotated by the quarter turn of each view.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from common.paths import LAB_VALIDATION_ROOT

from .cycles import record_path
from .gt_noise import load_camera
from .sam3d import view_dir
from .takes import VIEW_CAMERAS, VIEW_ROTATIONS, LabTake, load_frame_mapping

MAX_FRAMES = 120
THRESHOLD_PX = 1.5


def upright_camera(view: str, root: Path = LAB_VALIDATION_ROOT) -> dict[str, np.ndarray]:
    """The view's calibrated camera in the upright image (``X_upright = R X_world + t``).

    A counter-clockwise quarter turn maps pixel ``(u, v)`` of the ``W x H``
    sensor image to ``(v, W - 1 - u)``; a clockwise one to ``(H - 1 - v, u)``.
    """
    camera = load_camera(VIEW_CAMERAS[view], root)
    width, height = (int(v) for v in camera["image_size"])
    fx, fy, cx, cy = camera["K"][0, 0], camera["K"][1, 1], camera["K"][0, 2], camera["K"][1, 2]
    k1, k2, p1, p2, k3 = (list(camera["dist"]) + [0.0] * 5)[:5]
    if VIEW_ROTATIONS[view] == "ROTATE_90_COUNTERCLOCKWISE":
        turn = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        K = np.array([[fy, 0.0, cy], [0.0, fx, width - 1 - cx], [0.0, 0.0, 1.0]])
        dist = np.array([k1, k2, -p2, p1, k3])
    elif VIEW_ROTATIONS[view] == "ROTATE_90_CLOCKWISE":
        turn = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        K = np.array([[fy, 0.0, height - 1 - cy], [0.0, fx, cx], [0.0, 0.0, 1.0]])
        dist = np.array([k1, k2, p2, -p1, k3])
    else:
        raise ValueError(f"unsupported rotation {VIEW_ROTATIONS[view]}")
    return {"K": K, "dist": dist, "R": turn @ camera["R"], "t": turn @ camera["t"], "image_size": np.array([height, width])}


def as_calibration(camera: dict[str, np.ndarray], label: str) -> dict[str, np.ndarray]:
    """The dictionary layout of :func:`pseudo_gt.sam3d_from_split_cycle.load_calibration`."""
    return {"path": np.asarray(label), "K": camera["K"].astype(np.float32), "dist": camera["dist"].astype(np.float32), "image_size": camera["image_size"].astype(np.int32)}


def calibrated_relative_pose(face: dict[str, np.ndarray], side: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """``(R, t)`` with ``X_side = R X_face + t`` from two world-to-camera poses."""
    rotation = side["R"] @ face["R"].T
    return rotation, side["t"] - rotation @ face["t"]


def load_keypoints_2d(input_root: Path, take: LabTake, view: str, rows: int) -> np.ndarray:
    """``pred_keypoints_2d`` by mapping row: ``[rows, 70, 2]``, NaN where a row is missing."""
    keypoints = np.full((rows, 70, 2), np.nan, dtype=np.float64)
    for path in sorted(view_dir(input_root, take, view).glob("*_sam3d_body.npz")):
        with np.load(path, allow_pickle=True) as data:
            output = data["output"].item()
        keypoints[int(np.asarray(output["frame_idx"]).item())] = np.asarray(output["pred_keypoints_2d"], dtype=np.float64)
    return keypoints


def estimate_extrinsics(take: LabTake, input_root: Path, cycle_root: Path, calibrations: dict[str, dict[str, np.ndarray]]) -> dict[str, Any]:
    """The private per-person fit on one take (even samples fit, odd samples scored; refit on all)."""
    from pseudo_gt.estimate_extrinsics import collect_person_samples, fit_person

    sample = collect_person_samples(record_path(cycle_root, take.subject_id), Path(input_root) / "sam3d_body_results" / "person", MAX_FRAMES, float(calibrations["face"]["K"][0, 0]), float(calibrations["side"]["K"][0, 0]))
    if sample is None:
        raise ValueError(f"{take.subject_id}: too few frame pairs for the extrinsic fit")
    fit = fit_person(sample, calibrations["face"], calibrations["side"], THRESHOLD_PX)
    if fit is None:
        raise ValueError(f"{take.subject_id}: the extrinsic fit failed")
    return fit


def triangulate_rows(face_2d: np.ndarray, side_2d: np.ndarray, calibrations: dict[str, dict[str, np.ndarray]], rotation: np.ndarray, translation: np.ndarray, rows: Sequence[int]) -> np.ndarray:
    """The private two-view triangulation on the given rows: ``[all rows, 70, 3]`` in the face camera frame, NaN elsewhere."""
    from pseudo_gt.sam3d_from_split_cycle import triangulate_keypoints

    face_rt = {"R": np.eye(3, dtype=np.float32), "t": np.zeros(3, dtype=np.float32)}
    side_rt = {"R": np.asarray(rotation, dtype=np.float32), "t": np.asarray(translation, dtype=np.float32)}
    points = np.full((len(face_2d), 70, 3), np.nan, dtype=np.float32)
    for row in rows:
        if np.isfinite(face_2d[row]).all() and np.isfinite(side_2d[row]).all():
            points[row] = triangulate_keypoints(face_2d[row].astype(np.float32), side_2d[row].astype(np.float32), calibrations["face"], calibrations["side"], face_rt, side_rt)
    return points


def rotation_angle_deg(rotation: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(rotation) - 1.0) / 2.0, -1.0, 1.0))))


def build(takes: Sequence[LabTake], input_root: Path, cycle_root: Path, *, root: Path = LAB_VALIDATION_ROOT) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    """Both same-source references for every take.

    Returns:
        ``(references, report)``: ``references[kind][subject]`` is a
        row-indexed ``[rows, 70, 3]`` array (``kind`` = ``estimated`` or
        ``calibrated``); ``report[subject]`` compares the estimated relative
        pose with the calibrated one.
    """
    import json

    cameras = {view: upright_camera(view, root) for view in ("face", "side")}
    calibrations = {view: as_calibration(camera, f"RX0 calibration, {VIEW_CAMERAS[view]} upright") for view, camera in cameras.items()}
    true_rotation, true_translation = calibrated_relative_pose(cameras["face"], cameras["side"])
    references: dict[str, dict[str, np.ndarray]] = {"estimated": {}, "calibrated": {}}
    report: dict[str, Any] = {}
    for take in takes:
        total = len(load_frame_mapping(take, root)["seconds"])
        record = json.loads(record_path(cycle_root, take.subject_id).read_text(encoding="utf-8"))
        rows = sorted({row for cycle in record["cycles"] for row in range(int(cycle["face_video_frames"]["start"]), int(cycle["face_video_frames"]["end"]))})
        face_2d = load_keypoints_2d(input_root, take, "face", total)
        side_2d = load_keypoints_2d(input_root, take, "side", total)
        fit = estimate_extrinsics(take, input_root, cycle_root, calibrations)
        references["estimated"][take.subject_id] = triangulate_rows(face_2d, side_2d, calibrations, fit["R_full"], fit["t_full"], rows)
        references["calibrated"][take.subject_id] = triangulate_rows(face_2d, side_2d, calibrations, true_rotation, true_translation, rows)
        estimated_direction = fit["t_full"] / np.linalg.norm(fit["t_full"])
        true_direction = true_translation / np.linalg.norm(true_translation)
        report[take.subject_id] = {
            "frames_used": int(fit["num_frames"]),
            "inlier_ratio": float(fit["inlier_ratio"]),
            "holdout_reprojection_px": float(fit["holdout_px"]),
            "rotation_error_deg": rotation_angle_deg(fit["R_full"] @ true_rotation.T),
            "estimated_view_angle_deg": rotation_angle_deg(fit["R_full"]),
            "calibrated_view_angle_deg": rotation_angle_deg(true_rotation),
            "baseline_estimated_m": float(np.linalg.norm(fit["t_full"])),
            "baseline_calibrated_m": float(np.linalg.norm(true_translation)),
            "translation_direction_error_deg": float(np.degrees(np.arccos(np.clip(estimated_direction @ true_direction, -1.0, 1.0)))),
        }
    return references, report

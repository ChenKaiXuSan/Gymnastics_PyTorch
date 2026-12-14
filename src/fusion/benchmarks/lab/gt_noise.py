"""Random error of the reference's trunk descriptors (protocol section 7).

The package's own processing scripts are not distributed, so its reference
cannot be recomputed with cameras left out. The 20 major joints are instead
re-triangulated per frame from the distributed Sapiens2 2D points, for all
ten cameras (to check the re-implementation against the packaged reference)
and for two disjoint halves (to measure how much the descriptors differ when
the cameras differ).

Per joint and frame: detections with score >= 0.35 are undistorted with the
RX0 calibration. Two variants are computed. ``gated``: every camera pair
proposes a linear triangulation; the proposal with the most cameras within
20 px (ties: lowest mean reprojection error) defines the inliers, which are
then triangulated together. ``ungated``: one linear triangulation over every
confident detection. The gated variant fails the re-implementation check for
the derivative descriptors (its inlier set switches between frames), so both
are reported (protocol deviations log, 11).
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from common.paths import LAB_VALIDATION_ROOT

from .takes import LabTake

RING = tuple(f"CAM{i}" for i in range(1, 11))
HALVES = {"half_a": ("CAM1", "CAM3", "CAM5", "CAM7", "CAM9"), "half_b": ("CAM2", "CAM4", "CAM6", "CAM8", "CAM10")}
MIN_SCORE = 0.35
GATE_PX = 20.0
VARIANTS: dict[str, float | None] = {"ungated": None, "gated": GATE_PX}
#: The variant whose split-half difference is used by the wording rule of protocol section 4.
FLOOR_VARIANT = "ungated"
CALIBRATION = Path("calibration/rx0_calibration_20261204/03_solution/cameras")


def load_camera(name: str, root: Path = LAB_VALIDATION_ROOT) -> dict[str, np.ndarray]:
    """One camera of the RX0 calibration (world = CAM1 optical frame, metres)."""
    data = json.loads((Path(root) / CALIBRATION / f"{name}.json").read_text(encoding="utf-8"))
    return {
        "K": np.asarray(data["K"], dtype=np.float64),
        "dist": np.asarray(data["distortion"], dtype=np.float64),
        "R": np.asarray(data["R_world_to_camera"], dtype=np.float64),
        "t": np.asarray(data["t_world_to_camera_m"], dtype=np.float64),
        "image_size": np.asarray(data["image_size"], dtype=np.int64),
    }


def project(points: np.ndarray, camera: dict[str, np.ndarray]) -> np.ndarray:
    """Project ``[N, 3]`` world points to distorted pixels ``[N, 2]``."""
    import cv2

    rvec, _ = cv2.Rodrigues(camera["R"])
    image, _ = cv2.projectPoints(np.asarray(points, dtype=np.float64).reshape(-1, 1, 3), rvec, camera["t"].reshape(3, 1), camera["K"], camera["dist"])
    return image.reshape(-1, 2)


def _normalised(points2d: np.ndarray, camera: dict[str, np.ndarray]) -> np.ndarray:
    import cv2

    return cv2.undistortPoints(np.asarray(points2d, dtype=np.float64).reshape(-1, 1, 2), camera["K"], camera["dist"]).reshape(-1, 2)


def _dlt(normalised: np.ndarray, weights: np.ndarray, projections: np.ndarray) -> np.ndarray:
    """Weighted linear triangulation. ``normalised`` ``[C, N, 2]``, ``weights`` ``[C, N]``, ``projections`` ``[C, 3, 4]`` -> ``[N, 3]``."""
    rows_x = normalised[..., 0, None] * projections[:, None, 2, :] - projections[:, None, 0, :]
    rows_y = normalised[..., 1, None] * projections[:, None, 2, :] - projections[:, None, 1, :]
    system = np.concatenate([rows_x * weights[..., None], rows_y * weights[..., None]], axis=0)  # [2C, N, 4]
    gram = np.einsum("cni,cnj->nij", system, system)
    _, vectors = np.linalg.eigh(gram)
    solution = vectors[:, :, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        points = solution[:, :3] / solution[:, 3:4]
    return points


def triangulate(points2d: np.ndarray, scores: np.ndarray, cameras: Sequence[dict[str, np.ndarray]], *, min_score: float = MIN_SCORE, gate_px: float | None = GATE_PX) -> tuple[np.ndarray, np.ndarray]:
    """Pairwise-consensus triangulation, or a plain linear one when ``gate_px`` is ``None``.

    A hard gate makes cameras enter and leave the inlier set from frame to
    frame (the trunk detections of side-on cameras sit 20-30 px from the
    reference), which adds frame-to-frame jitter; the ungated solution over
    every confident detection has no such switching.

    Args:
        points2d: ``[C, N, 2]`` distorted pixels.
        scores: ``[C, N]`` detection scores.
        cameras: The ``C`` calibrated cameras.
        min_score: Detections below this are not used.
        gate_px: Reprojection distance that makes a camera an inlier;
            ``None`` uses every detection that passes ``min_score``.

    Returns:
        ``(points [N, 3], inlier_views [N])``; NaN where fewer than two cameras agree.
    """
    count, total = len(cameras), points2d.shape[1]
    usable = (scores >= min_score) & np.isfinite(points2d).all(axis=-1)
    normalised = np.stack([_normalised(np.nan_to_num(points2d[c]), cameras[c]) for c in range(count)])
    projections = np.stack([np.hstack([camera["R"], camera["t"].reshape(3, 1)]) for camera in cameras])

    if gate_px is None:
        views = usable.sum(axis=0)
        points = _dlt(normalised, usable.astype(np.float64), projections)
        points[views < 2] = np.nan
        return points, views

    def reprojection(points: np.ndarray) -> np.ndarray:
        finite = np.isfinite(points).all(axis=1)
        errors = np.full((count, total), np.inf)
        if finite.any():
            for c, camera in enumerate(cameras):
                errors[c, finite] = np.linalg.norm(project(points[finite], camera) - points2d[c, finite], axis=1)
                depth = (points[finite] @ camera["R"][2]) + camera["t"][2]
                errors[c, np.flatnonzero(finite)[depth <= 0]] = np.inf
        return np.where(usable, errors, np.inf)

    best_inliers = np.zeros((count, total), dtype=bool)
    best_count = np.zeros(total, dtype=np.int64)
    best_error = np.full(total, np.inf)
    for first, second in itertools.combinations(range(count), 2):
        pair = usable[first] & usable[second]
        if not pair.any():
            continue
        weights = np.zeros((count, total))
        weights[first], weights[second] = pair, pair
        errors = reprojection(np.where(pair[:, None], _dlt(normalised, weights, projections), np.nan))
        inliers = errors <= gate_px
        inliers &= (inliers[first] & inliers[second])[None]
        number = inliers.sum(axis=0)
        mean = np.where(number > 0, np.where(inliers, errors, 0.0).sum(axis=0) / np.maximum(number, 1), np.inf)
        better = (number > best_count) | ((number == best_count) & (mean < best_error))
        better &= number >= 2
        best_inliers[:, better], best_count[better], best_error[better] = inliers[:, better], number[better], mean[better]
    points = _dlt(normalised, best_inliers.astype(np.float64), projections)
    points[best_count < 2] = np.nan
    return points, best_count


def load_detections(take: LabTake, cameras: Sequence[str], joints: Sequence[int], root: Path = LAB_VALIDATION_ROOT) -> tuple[np.ndarray, np.ndarray]:
    """Sapiens2 detections of the given cameras: ``([C, rows, J, 2], [C, rows, J])``."""
    points, scores = [], []
    for name in cameras:
        with np.load(Path(root) / "derived" / "sapiens2" / take.participant / take.take / f"{name}.npz", allow_pickle=True) as data:
            points.append(np.asarray(data["keypoints308"][:, list(joints)], dtype=np.float64))
            scores.append(np.asarray(data["scores308"][:, list(joints)], dtype=np.float64))
    return np.stack(points), np.stack(scores)


def triangulate_take(take: LabTake, cameras: Sequence[str], joints: Sequence[int], root: Path = LAB_VALIDATION_ROOT, *, gate_px: float | None = GATE_PX) -> tuple[np.ndarray, np.ndarray]:
    """Row-indexed ``[rows, 70, 3]`` triangulation of ``joints`` from ``cameras`` (NaN elsewhere) and inlier counts ``[rows, 70]``."""
    points2d, scores = load_detections(take, cameras, joints, root)
    count, rows, number, _ = points2d.shape
    flat, views = triangulate(points2d.reshape(count, rows * number, 2), scores.reshape(count, rows * number), [load_camera(name, root) for name in cameras], gate_px=gate_px)
    points = np.full((rows, 70, 3), np.nan)
    inliers = np.zeros((rows, 70), dtype=np.int64)
    points[:, list(joints)] = flat.reshape(rows, number, 3)
    inliers[:, list(joints)] = views.reshape(rows, number)
    return points, inliers

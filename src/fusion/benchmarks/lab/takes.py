"""Takes of the 2026-12-04 laboratory recording and their role in the pipeline.

The package (``$GYMNASTICS_DATA_ROOT/lab_20261204_torso_rotation``) holds six
takes of five participants. Two portrait-mounted cameras repeat the field
layout: ``trunk2`` is the frontal camera (view A, "face") and ``trunk1`` the
lateral one (view B, "side"). Ten further cameras, never shown to the fusion
pipeline, give the reference.

Every take becomes one pipeline "person" with a numeric id outside the private
range (the pipeline's stages expect integer person ids). Pipeline frame index
``i`` is row ``i`` of the package's ``frame_mapping.npz`` for both views, so the
two views are frame-aligned by the hardware synchronisation (offset 0).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from common.paths import LAB_VALIDATION_ROOT

SYNC_DIR = "synchronization/sync_20261205_joint_v5"
GT_DIR = "derived/gt_final_v20opt_20261205"
#: 60000/1001, the recording rate of every camera.
NATIVE_FPS = 60000.0 / 1001.0
#: Pipeline view name -> package camera.
VIEW_CAMERAS = {"face": "trunk2", "side": "trunk1"}
#: Rotation that turns the stored landscape frame upright (cv2 rotate code name).
VIEW_ROTATIONS = {"face": "ROTATE_90_COUNTERCLOCKWISE", "side": "ROTATE_90_CLOCKWISE"}


@dataclass(frozen=True)
class LabTake:
    """One take of the laboratory recording.

    Attributes:
        subject_id: Numeric pipeline id (string), unique per take.
        participant: Package participant code (``P01`` ...).
        take: Package take name (``take01`` ...).
        standard: ``False`` for the take whose start orientation is not the
            frontal + lateral layout (P02 take01 starts facing away from the
            frontal camera); such takes are reported separately.
    """

    subject_id: str
    participant: str
    take: str
    standard: bool = True

    @property
    def trial(self) -> str:
        return f"{self.participant}__03_torso_rotation__{self.take}"


TAKES: tuple[LabTake, ...] = (
    LabTake("9001", "P01", "take01"),
    LabTake("9002", "P02", "take02"),
    LabTake("9003", "P03", "take01"),
    LabTake("9004", "P04", "take01"),
    LabTake("9005", "P05", "take01"),
    LabTake("9102", "P02", "take01", standard=False),
)
BY_SUBJECT = {take.subject_id: take for take in TAKES}


def standard_subjects() -> tuple[str, ...]:
    """Subject ids of the takes with the standard frontal + lateral layout."""
    return tuple(take.subject_id for take in TAKES if take.standard)


def resolve_takes(subjects: list[str] | None) -> list[LabTake]:
    """Takes for the given subject ids (all takes when ``None`` or empty)."""
    if not subjects:
        return list(TAKES)
    unknown = [s for s in subjects if str(s) not in BY_SUBJECT]
    if unknown:
        raise ValueError(f"unknown lab subject ids: {unknown}; known: {sorted(BY_SUBJECT)}")
    return [BY_SUBJECT[str(s)] for s in subjects]


def trial_dir(take: LabTake, root: Path = LAB_VALIDATION_ROOT) -> Path:
    return Path(root) / SYNC_DIR / "trials" / take.trial


def load_frame_mapping(take: LabTake, root: Path = LAB_VALIDATION_ROOT) -> dict[str, np.ndarray]:
    """Native frame numbers of both trunk cameras for every mapping row.

    Returns:
        ``{"face": frames [N], "side": frames [N], "seconds": time since row 0 [N],
        "reference_seconds": time on the reference camera's clock [N]}``. The
        package's phase markers are on the reference clock, which starts up to
        0.18 s before row 0.
    """
    with np.load(trial_dir(take, root) / "frame_mapping.npz") as mapping:
        result = {view: np.asarray(mapping[f"{camera}_frame"], dtype=np.int64) for view, camera in VIEW_CAMERAS.items()}
        result["seconds"] = np.asarray(mapping["relative_seconds"], dtype=np.float64)
    manifest = json.loads((trial_dir(take, root) / "manifest.json").read_text(encoding="utf-8"))
    result["reference_seconds"] = result["seconds"] + float(manifest["start_reference_pts_seconds"])
    for view in VIEW_CAMERAS:
        if np.any(np.diff(result[view]) != 1):
            raise ValueError(f"{take.trial}: {view} frames are not consecutive in the mapping")
    return result


def rotation_onset_seconds(take: LabTake, root: Path = LAB_VALIDATION_ROOT) -> float:
    """The package's visually reviewed onset of the rotation phase (reference seconds, +-0.5 s)."""
    manifest = json.loads((trial_dir(take, root) / "manifest.json").read_text(encoding="utf-8"))
    return float(manifest["annotation"]["phase_markers_reference_seconds"]["rotation_approx"])


def video_path(take: LabTake, view: str, root: Path = LAB_VALIDATION_ROOT) -> Path:
    """The original (landscape-stored) video of one view."""
    folder = Path(root) / take.participant / take.take / "rx0" / VIEW_CAMERAS[view]
    videos = sorted(folder.glob("*.MP4"))
    if len(videos) != 1:
        raise FileNotFoundError(f"expected one MP4 in {folder}, found {len(videos)}")
    return videos[0]

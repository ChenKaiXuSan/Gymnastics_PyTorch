"""Cycle records of the laboratory takes (the private ``alignment_record`` layout).

The private recordings get their records from ``python -m cycle_alignment
align`` (offset estimation, cycle segmentation) and ``cycles private``
(turn-around middles). Both read whole videos and estimate the offset. Here
the two views are paired by the hardware synchronisation, so only the
segmentation and the middles are run, with the same functions and settings:

* fused right-wrist azimuth of the two body-frame views,
  :func:`cycle_alignment.segmentation.segment_cycles_from_fused_body`
  (``min_period_sec=0.8``, both directions, automatic reference angle);
* :func:`cycle_alignment.annotate_cycles.fused_wrist_theta` and
  :func:`cycle_alignment.cycles.annotate_mid_points` per cycle.

Cycles that start more than ``ONSET_MARGIN_SECONDS`` before the package's
reviewed rotation onset belong to the standing / T-pose phases and are
dropped. Frame indices in the record are mapping rows (identical for both
views).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from common.paths import LAB_VALIDATION_ROOT

from .sam3d import view_dir
from .takes import NATIVE_FPS, LabTake, load_frame_mapping, rotation_onset_seconds

#: Frame rate the private ``align`` stage passes to the detector.
DETECTOR_FPS = 60.0
ONSET_MARGIN_SECONDS = 1.0
SMOOTH_WINDOW = 11


def load_view_rows(input_root: Path, take: LabTake, view: str, rows: int) -> tuple[np.ndarray, np.ndarray]:
    """``pred_keypoints_3d`` of one view indexed by mapping row.

    Returns:
        ``(keypoints [rows, 70, 3], present [rows])``; rows without a file are NaN.
    """
    keypoints = np.full((rows, 70, 3), np.nan, dtype=np.float64)
    present = np.zeros(rows, dtype=bool)
    for path in sorted(view_dir(input_root, take, view).glob("*_sam3d_body.npz")):
        with np.load(path, allow_pickle=True) as data:
            output = data["output"].item()
        row = int(np.asarray(output["frame_idx"]).item())
        if not 0 <= row < rows:
            raise ValueError(f"{path}: frame index {row} outside the mapping ({rows} rows)")
        keypoints[row] = np.asarray(output["pred_keypoints_3d"], dtype=np.float64)
        present[row] = True
    return keypoints, present


def fill_missing_rows(keypoints: np.ndarray, present: np.ndarray) -> np.ndarray:
    """Linearly interpolate missing rows (edges repeat the nearest row). Detection only."""
    if present.all():
        return keypoints
    if not present.any():
        raise ValueError("no frames present")
    rows = np.arange(len(present))
    known = rows[present]
    flat = keypoints.reshape(len(present), -1)
    filled = np.stack([np.interp(rows, known, flat[known, column]) for column in range(flat.shape[1])], axis=1)
    return filled.reshape(keypoints.shape)


def detect_spans(face: np.ndarray, side: np.ndarray):
    """The private segmentation on two complete, frame-aligned views.

    Args:
        face: ``[T, 70, 3]`` view-A keypoints (no NaN).
        side: ``[T, 70, 3]`` view-B keypoints (no NaN).

    Returns:
        ``(spans, detection)``: cycle spans with middles on the common timeline
        and the detection settings used.
    """
    from cycle_alignment.annotate_cycles import fused_wrist_theta
    from cycle_alignment.cycles import CycleSpan, annotate_mid_points
    from cycle_alignment.features import IDX, kpts_world_to_body
    from cycle_alignment.segmentation import fuse_body_kpts, segment_cycles_from_fused_body

    face_body, side_body = kpts_world_to_body(face, IDX), kpts_world_to_body(side, IDX)
    weights = np.ones(face_body.shape[:2], dtype=np.float32)
    fused = fuse_body_kpts(face_body, side_body, weights, weights)
    spans, detection = segment_cycles_from_fused_body(
        fused, fps=DETECTOR_FPS, wrist_idx=IDX["rwrist"], min_period_sec=0.8, both_directions=True, auto_theta_ref=True, verbose=False
    )
    with_mids = []
    for span in spans:
        theta = fused_wrist_theta(face[span.start : span.end], side[span.start : span.end], smooth_window=SMOOTH_WINDOW)
        middle = annotate_mid_points(theta, [(0, span.end - span.start)])[0].mid
        with_mids.append(CycleSpan(span.start, span.start + middle, span.end))
    return with_mids, detection


def record_path(cycle_root: Path, subject_id: str) -> Path:
    return Path(cycle_root) / f"person_{subject_id}" / f"alignment_record_{subject_id}.json"


def write_record(path: Path, take: LabTake, spans: Sequence, detection, *, extra: dict) -> Path:
    """Write the private ``alignment_record`` layout (offset 0, rows as frame indices)."""
    payload = {
        "metadata": {
            "person_id": take.subject_id,
            "offset_side_to_face": 0,
            "offset_source": "hardware_sync",
            "fps": NATIVE_FPS,
            "cycle_detection": {**detection.to_dict(), "smooth_window": SMOOTH_WINDOW},
            "lab": {"trial": take.trial, "standard_layout": take.standard, **extra},
        },
        "cycles": [
            {
                "cycle_index": index,
                "face_video_frames": {"start": int(span.start), "mid": int(span.mid), "end": int(span.end)},
                "side_video_frames": {"start": int(span.start), "mid": int(span.mid), "end": int(span.end)},
            }
            for index, span in enumerate(spans)
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def build_records(takes: Sequence[LabTake], input_root: Path, cycle_root: Path, *, root: Path = LAB_VALIDATION_ROOT) -> dict:
    """Detect cycles on ``input_root`` and write one record per take under ``cycle_root``."""
    summary = {}
    for take in takes:
        mapping = load_frame_mapping(take, root)
        rows = len(mapping["seconds"])
        face, face_present = load_view_rows(input_root, take, "face", rows)
        side, side_present = load_view_rows(input_root, take, "side", rows)
        spans, detection = detect_spans(fill_missing_rows(face, face_present), fill_missing_rows(side, side_present))
        onset = rotation_onset_seconds(take, root)
        first_row = int(np.searchsorted(mapping["reference_seconds"], onset - ONSET_MARGIN_SECONDS))
        kept = [span for span in spans if span.start >= first_row]
        extra = {
            "rows": rows,
            "rotation_onset_seconds": onset,
            "first_eligible_row": first_row,
            "detected_cycles": len(spans),
            "dropped_before_onset": [[int(s.start), int(s.end)] for s in spans if s.start < first_row],
            "interpolated_rows_for_detection": {"face": int((~face_present).sum()), "side": int((~side_present).sum())},
        }
        write_record(record_path(cycle_root, take.subject_id), take, kept, detection, extra=extra)
        lengths = [span.end - span.start for span in kept]
        summary[take.subject_id] = {
            "cycles": len(kept), "dropped_before_onset": len(spans) - len(kept),
            "first_start_s": round(kept[0].start / NATIVE_FPS, 2) if kept else None,
            "last_end_s": round(kept[-1].end / NATIVE_FPS, 2) if kept else None,
            "length_frames_min_median_max": [int(min(lengths)), int(np.median(lengths)), int(max(lengths))] if kept else None,
            "missing_rows": extra["interpolated_rows_for_detection"],
        }
    return summary


def restrict_record(source: Path, target: Path, face_present: np.ndarray, side_present: np.ndarray) -> dict:
    """Copy a record keeping only cycles whose start, middle and last row exist in both views.

    The trial loader needs those three rows; an input variant with missing
    rows (the packaged results) cannot load the other cycles at all.
    """
    payload = json.loads(Path(source).read_text(encoding="utf-8"))
    both = face_present & side_present
    kept, dropped = [], []
    for cycle in payload["cycles"]:
        frames = cycle["face_video_frames"]
        needed = [frames["start"], frames["mid"], frames["end"] - 1]
        (kept if all(both[row] for row in needed) else dropped).append(cycle)
    payload["cycles"] = kept
    payload["metadata"]["lab"]["cycles_unloadable_in_this_input"] = [c["cycle_index"] for c in dropped]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return {"kept": len(kept), "unloadable": [c["cycle_index"] for c in dropped]}

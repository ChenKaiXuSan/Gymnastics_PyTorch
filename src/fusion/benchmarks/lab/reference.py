"""References of the laboratory takes in the private triangulated-reference layout.

``<root>/person_<id>/cycle_NNN/joints_3d_sequence.npz`` holds ``joints_3d``
(``[F, 70, 3]``, MHR70 order, NaN where unavailable) and ``frame_records``
(face/side frame index per row), which is what
:func:`fusion.analysis.compare_fused_triangulated.load_triangulated_sequence`
and the gymnastics data module read.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from common.paths import LAB_VALIDATION_ROOT

from .takes import GT_DIR, LabTake


def load_packaged_reference(take: LabTake, root: Path = LAB_VALIDATION_ROOT, *, drop_filled: bool = True) -> np.ndarray:
    """The 10-camera reference of one take: ``[rows, 70, 3]`` metres, NaN where invalid.

    Args:
        take: The take.
        root: Package root.
        drop_filled: Also drop points the package's sequence optimisation
            filled in (not observed in that frame).
    """
    path = Path(root) / GT_DIR / take.participant / take.take / "gt_rx0_10cam" / "gt_mhr70.npz"
    with np.load(path, allow_pickle=True) as data:
        points = np.asarray(data["points_world_m"], dtype=np.float64)
        keep = np.asarray(data["valid"], dtype=bool)
        if drop_filled:
            keep &= ~np.asarray(data["filled"], dtype=bool)
    points = points.copy()
    points[~keep] = np.nan
    return points


def write_cycle_reference(root: Path, subject_id: str, cycle_index: int, rows: Sequence[int], joints: np.ndarray, *, source: str) -> Path:
    """Write one cycle's reference (rows are the face = side frame indices)."""
    directory = Path(root) / f"person_{subject_id}" / f"cycle_{cycle_index:03d}"
    directory.mkdir(parents=True, exist_ok=True)
    records = np.array([{"face_frame_index": int(row), "side_frame_index": int(row)} for row in rows], dtype=object)
    np.savez_compressed(directory / "joints_3d_sequence.npz", joints_3d=np.asarray(joints, dtype=np.float32), frame_records=records)
    (directory / "summary.json").write_text(json.dumps({"source": source, "frames": len(rows), "first_row": int(rows[0]), "last_row": int(rows[-1])}, indent=2) + "\n", encoding="utf-8")
    return directory


def write_reference_from_rows(takes: Sequence[LabTake], cycle_root: Path, reference_root: Path, points_by_subject: dict[str, np.ndarray], *, source: str) -> dict:
    """Cut a row-indexed reference into the cycles of each take's record."""
    from .cycles import record_path

    summary = {}
    for take in takes:
        record = json.loads(record_path(cycle_root, take.subject_id).read_text(encoding="utf-8"))
        points = points_by_subject[take.subject_id]
        for cycle in record["cycles"]:
            frames = cycle["face_video_frames"]
            rows = list(range(int(frames["start"]), int(frames["end"])))
            write_cycle_reference(reference_root, take.subject_id, int(cycle["cycle_index"]), rows, points[rows], source=source)
        summary[take.subject_id] = len(record["cycles"])
    return summary

"""SAM3D-Body inputs of the laboratory validation, in the private data layout.

Two sources are written as ``<root>/sam3d_body_results/person/<id>/{face,side}/
NNNNNN_sam3d_body.npz`` (one file per mapping row, the layout every later
stage reads):

``field``     SAM3D-Body rerun with the stage-1 model stack of the private
              recordings (``src/configs/pose_estimation/sam3d_body.yaml``:
              ViTDet detection, MoGe-2 field of view, largest person) on the
              original frames turned upright. The lens distortion is left in
              and the focal length is estimated, as for the field videos.
``packaged``  The package's own SAM3D-Body results (undistorted pinhole
              images, calibrated focal length), converted without inference.
              Their ``missing`` frames stay missing.

The per-frame files omit the image and the mesh vertices; no later stage
reads them.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np

from common.paths import CONFIG_ROOT, LAB_VALIDATION_ROOT

from .takes import VIEW_CAMERAS, VIEW_ROTATIONS, LabTake, load_frame_mapping, video_path

#: Keys of the stage-1 output kept in the per-frame files.
KEPT_KEYS = (
    "bbox", "focal_length", "pred_keypoints_3d", "pred_keypoints_2d", "pred_cam_t", "pred_pose_raw", "global_rot",
    "body_pose_params", "hand_pose_params", "scale_params", "shape_params", "expr_params", "mhr_model_params",
)
#: Packaged array -> stage-1 key.
PACKAGED_KEYS = {
    "raw_keypoints_m": "pred_keypoints_3d",
    "keypoints2d_input": "pred_keypoints_2d",
    "pred_cam_t_m": "pred_cam_t",
    "focal_length_px": "focal_length",
    "pred_pose_raw": "pred_pose_raw",
    "global_rot": "global_rot",
    "body_pose_params": "body_pose_params",
    "hand_pose_params": "hand_pose_params",
    "scale_params": "scale_params",
    "shape_params": "shape_params",
    "expr_params": "expr_params",
    "mhr_model_params": "mhr_model_params",
}


def view_dir(root: Path, take: LabTake, view: str) -> Path:
    return Path(root) / "sam3d_body_results" / "person" / take.subject_id / view


def frame_file(directory: Path, row: int) -> Path:
    return directory / f"{row:06d}_sam3d_body.npz"


def iter_upright_frames(take: LabTake, view: str, root: Path = LAB_VALIDATION_ROOT, rows: Sequence[int] | None = None) -> Iterator[tuple[int, np.ndarray]]:
    """Yield ``(mapping row, upright RGB frame)`` for the wanted rows, in order.

    The video is decoded sequentially from its first frame, so frame numbers
    are exact (no seeking).
    """
    import cv2

    native = load_frame_mapping(take, root)[view]
    wanted = {int(native[row]): int(row) for row in (range(len(native)) if rows is None else rows)}
    last = max(wanted)
    rotate = getattr(cv2, VIEW_ROTATIONS[view])
    capture = cv2.VideoCapture(str(video_path(take, view, root)))
    if not capture.isOpened():
        raise OSError(f"cannot open {video_path(take, view, root)}")
    # The stored frames are landscape and carry no rotation tag; keep the decoder from rotating.
    capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    try:
        index = 0
        while index <= last:
            ok, frame = capture.read()
            if not ok:
                raise OSError(f"{video_path(take, view, root)}: decoding stopped at frame {index}, needed {last}")
            row = wanted.get(index)
            index += 1
            if row is not None:
                yield row, cv2.cvtColor(cv2.rotate(frame, rotate), cv2.COLOR_BGR2RGB)
    finally:
        capture.release()


def _write(directory: Path, row: int, output: dict) -> None:
    from pose_estimation.save import save_frame

    payload = {key: np.asarray(output[key]) for key in KEPT_KEYS if key in output and output[key] is not None}
    payload["frame_idx"] = int(row)
    save_frame(payload, directory, row)


def run_field(takes: Sequence[LabTake], out_root: Path, *, root: Path = LAB_VALIDATION_ROOT, views: Sequence[str] = ("face", "side"), limit: int | None = None, overrides: Sequence[str] = ()) -> dict:
    """Rerun SAM3D-Body with the private stage-1 stack on the upright original frames.

    Rows whose file exists are skipped, so an interrupted job resumes.

    Args:
        takes: Takes to process.
        out_root: Output root (``<out_root>/sam3d_body_results/person/...``).
        root: Package root.
        views: Views to process.
        limit: Only the first ``limit`` rows of every view (smoke test).
        overrides: OmegaConf dot-list overrides of the stage-1 config.

    Returns:
        Per take and view: rows, written, skipped (existing), failed (no person).
    """
    from common.config import load_config
    from pose_estimation.infer import select_best_person, setup_sam_3d_body

    config_path = CONFIG_ROOT / "pose_estimation" / "sam3d_body.yaml"
    cfg = load_config(config_path, ["infer.gpu=0", *overrides])
    estimator = setup_sam_3d_body(cfg)
    summary: dict[str, dict] = {}
    for take in takes:
        for view in views:
            directory = view_dir(out_root, take, view)
            directory.mkdir(parents=True, exist_ok=True)
            total = len(load_frame_mapping(take, root)[view])
            rows = [row for row in range(total if limit is None else min(limit, total)) if not frame_file(directory, row).is_file()]
            state = {"rows": total, "requested": total if limit is None else min(limit, total), "skipped_existing": (total if limit is None else min(limit, total)) - len(rows), "written": 0, "failed": []}
            started = time.time()
            if rows:
                for row, frame in iter_upright_frames(take, view, root, rows):
                    outputs = estimator.process_one_image(img=frame, bboxes=None)
                    best, _ = select_best_person(outputs, verbose=False)
                    if best is None:
                        state["failed"].append(row)
                        continue
                    _write(directory, row, best)
                    state["written"] += 1
                    if state["written"] % 200 == 0:
                        rate = state["written"] / max(time.time() - started, 1e-6)
                        print(f"[lab/sam3d] {take.subject_id} {view}: {state['written']}/{len(rows)} rows, {rate:.2f} fps", flush=True)
            state["seconds"] = round(time.time() - started, 1)
            summary[f"{take.subject_id}/{view}"] = state
            (directory / "run_summary.json").write_text(json.dumps({"source": "field", "config": str(config_path), "camera": VIEW_CAMERAS[view], "rotation": VIEW_ROTATIONS[view], "trial": take.trial, **state}, indent=2) + "\n", encoding="utf-8")
            print(f"[lab/sam3d] {take.subject_id} {view}: wrote {state['written']}, skipped {state['skipped_existing']}, no person {len(state['failed'])}, {state['seconds']} s", flush=True)
    return summary


def convert_packaged(takes: Sequence[LabTake], out_root: Path, *, root: Path = LAB_VALIDATION_ROOT) -> dict:
    """Write the package's SAM3D-Body results as per-frame files (no inference)."""
    summary: dict[str, dict] = {}
    for take in takes:
        for view, camera in VIEW_CAMERAS.items():
            source = Path(root) / "derived" / "sam3d_body" / take.participant / take.take / camera / "prediction_mhr70.npz"
            directory = view_dir(out_root, take, view)
            directory.mkdir(parents=True, exist_ok=True)
            with np.load(source) as packed:
                arrays = {target: np.asarray(packed[key]) for key, target in PACKAGED_KEYS.items()}
                valid = np.asarray(packed["valid"], dtype=bool)
                native = np.asarray(packed["frames"], dtype=np.int64)
            expected = load_frame_mapping(take, root)[view]
            if not np.array_equal(native, expected):
                raise ValueError(f"{source}: frame numbers differ from the frame mapping")
            written = 0
            for row in np.flatnonzero(valid):
                _write(directory, int(row), {key: value[row] for key, value in arrays.items()})
                written += 1
            state = {"rows": int(len(valid)), "written": written, "missing": np.flatnonzero(~valid).astype(int).tolist()}
            summary[f"{take.subject_id}/{view}"] = state
            (directory / "run_summary.json").write_text(json.dumps({"source": "packaged", "file": str(source), "camera": camera, "trial": take.trial, **state}, indent=2) + "\n", encoding="utf-8")
            print(f"[lab/sam3d] packaged {take.subject_id} {view}: {written}/{len(valid)} rows")
    return summary


def check_inputs(takes: Sequence[LabTake], out_root: Path, *, root: Path = LAB_VALIDATION_ROOT) -> dict:
    """Every mapping row of every view: a readable file with its own row index and finite keypoints.

    Returns:
        Per take and view: ``rows``, ``present``, ``missing`` rows and
        ``unreadable`` rows (file exists but cannot be used).
    """
    summary: dict[str, dict] = {}
    for take in takes:
        for view in VIEW_CAMERAS:
            directory = view_dir(out_root, take, view)
            total = len(load_frame_mapping(take, root)[view])
            missing, unreadable = [], []
            for row in range(total):
                path = frame_file(directory, row)
                if not path.is_file():
                    missing.append(row)
                    continue
                try:
                    with np.load(path, allow_pickle=True) as data:
                        output = data["output"].item()
                    keypoints, image = np.asarray(output["pred_keypoints_3d"]), np.asarray(output["pred_keypoints_2d"])
                    if int(np.asarray(output["frame_idx"]).item()) != row or keypoints.shape != (70, 3) or image.shape != (70, 2) or not np.isfinite(keypoints).all():
                        unreadable.append(row)
                except Exception:  # noqa: BLE001 - a truncated or foreign file is reported, not raised
                    unreadable.append(row)
            summary[f"{take.subject_id}/{view}"] = {"rows": total, "present": total - len(missing) - len(unreadable), "missing": missing, "unreadable": unreadable}
    return summary

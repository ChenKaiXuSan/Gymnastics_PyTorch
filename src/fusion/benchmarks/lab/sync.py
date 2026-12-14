"""Accuracy of the field synchronisation method on the laboratory takes (protocol section 6, C1).

The two input cameras are hardware-synchronised, so the true offset between
their streams is known. Cropping one stream creates a known offset; the
field method then estimates it from the SAM3D sequences and the cameras' own
audio, exactly as ``python -m cycle_alignment align`` does:

* keypoints: DTW on the right-hand angle of each view
  (:func:`cycle_alignment.offset.estimate_offset_by_dtw`);
* audio: cross-correlation of the short-time RMS envelopes
  (:func:`cycle_alignment.offset.estimate_offset_from_audio_envelopes`);
* :func:`cycle_alignment.offset.choose_alignment_offset` (10-frame tolerance).

Offsets follow the pipeline's convention ``side_index = face_index + offset``.
"""

from __future__ import annotations

import contextlib
import shutil
import subprocess
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from common.paths import LAB_VALIDATION_ROOT

from .cycles import fill_missing_rows, load_view_rows
from .takes import NATIVE_FPS, LabTake, load_frame_mapping, video_path

OFFSETS = (-90, -45, -12, 0, 12, 45, 90)
ALIGN_FPS = 60.0  # the frame rate the align stage passes to the audio estimator
AUDIO_RATE = 16000
FRAME_LENGTH = 1024
HOP_LENGTH = 256


@contextlib.contextmanager
def dtw_path():
    """Run :func:`estimate_offset_by_dtw` on its DTW branch.

    The function falls back to a cross-correlation when ``librosa`` cannot be
    imported, although its DTW does not use it. The private records were
    written with ``librosa`` installed (they carry audio offsets), so the DTW
    branch is the field method.
    """
    from cycle_alignment import offset as module

    saved = module.librosa
    if saved is None:
        module.librosa = True
    try:
        yield
    finally:
        module.librosa = saved


def decode_audio(video: Path, *, ffmpeg: str | None = None, rate: int = AUDIO_RATE) -> np.ndarray:
    """Mono audio of a video at ``rate`` Hz (decoded and resampled by ffmpeg)."""
    binary = ffmpeg or shutil.which("ffmpeg")
    if not binary:
        raise FileNotFoundError("ffmpeg not found; pass its path")
    raw = subprocess.run([binary, "-v", "error", "-i", str(video), "-vn", "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def rms_envelope(samples: np.ndarray, *, frame_length: int = FRAME_LENGTH, hop_length: int = HOP_LENGTH) -> np.ndarray:
    """Short-time RMS with centred, zero-padded frames (the layout of ``librosa.feature.rms``)."""
    padded = np.pad(np.asarray(samples, dtype=np.float64), frame_length // 2)
    count = 1 + (len(padded) - frame_length) // hop_length
    if count <= 0:
        return np.zeros(0, dtype=np.float32)
    squares = np.concatenate([[0.0], np.cumsum(padded**2)])
    starts = hop_length * np.arange(count)
    return np.sqrt((squares[starts + frame_length] - squares[starts]) / frame_length).astype(np.float32)


def estimate(face: np.ndarray, side: np.ndarray, face_audio: np.ndarray | None, side_audio: np.ndarray | None) -> dict[str, Any]:
    """The align stage's offset estimate for one pair of streams."""
    from cycle_alignment.features import IDX, compute_theta_unwrap_from_world
    from cycle_alignment.offset import choose_alignment_offset, estimate_offset_by_dtw, estimate_offset_from_audio_envelopes

    with dtw_path():
        keypoint = int(estimate_offset_by_dtw(compute_theta_unwrap_from_world(face, IDX), compute_theta_unwrap_from_world(side, IDX)))
    audio, confidence = None, 0.0
    if face_audio is not None and side_audio is not None and len(face_audio) and len(side_audio):
        audio, confidence = estimate_offset_from_audio_envelopes(rms_envelope(face_audio), rms_envelope(side_audio), hop_seconds=HOP_LENGTH / AUDIO_RATE, fps=ALIGN_FPS)
    chosen, source = choose_alignment_offset(offset_kpt=keypoint, offset_audio=audio, audio_confidence=confidence, tolerance_frames=10)
    return {"keypoint_dtw": keypoint, "audio_xcorr": None if audio is None else int(audio), "audio_confidence": float(confidence), "chosen": int(chosen), "chosen_source": source}


def evaluate_take(take: LabTake, input_root: Path, *, offsets: Sequence[int] = OFFSETS, ffmpeg: str | None = None, root: Path = LAB_VALIDATION_ROOT) -> list[dict[str, Any]]:
    """Offset estimates of one take for each synthetic offset."""
    mapping = load_frame_mapping(take, root)
    rows = len(mapping["seconds"])
    streams = {}
    for view in ("face", "side"):
        keypoints, present = load_view_rows(input_root, take, view, rows)
        streams[view] = fill_missing_rows(keypoints, present).astype(np.float32)
    audio = {}
    for view in ("face", "side"):
        # Drop the audio before the first synchronised frame so both tracks start at mapping row 0.
        samples = decode_audio(video_path(take, view, root), ffmpeg=ffmpeg)
        audio[view] = samples[int(round(int(mapping[view][0]) / NATIVE_FPS * AUDIO_RATE)) :]
    results = []
    for offset in offsets:
        drop_face, drop_side = max(offset, 0), max(-offset, 0)
        face, side = streams["face"][drop_face:], streams["side"][drop_side:]
        face_audio = audio["face"][int(round(drop_face / NATIVE_FPS * AUDIO_RATE)) :]
        side_audio = audio["side"][int(round(drop_side / NATIVE_FPS * AUDIO_RATE)) :]
        result = estimate(face, side, face_audio, side_audio)
        result.update(subject=take.subject_id, true_offset=int(offset))
        for key in ("keypoint_dtw", "audio_xcorr", "chosen"):
            result[f"{key}_error"] = None if result[key] is None else int(result[key] - offset)
        results.append(result)
    return results

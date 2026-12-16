"""How much does a two-view triangulated pseudo-reference flatter two-view fusion?

The private dataset has no marker-based ground truth: its reference is
triangulated from the *same* two SAM3D views the methods fuse, so the
reference and the input share their detector, their image-plane noise and
their skeleton convention. That is why the depth-aware rule looks so much
stronger there (10 mm ahead of the plain body average) than on FreeMan
(2 mm), and it is the first thing a reviewer will challenge.

This module measures the artefact directly. On FreeMan, where an
independent 8-camera reference exists, it builds a pseudo-reference the
private way -- DLT triangulation of the SAM3D 2D keypoints of the two
selected views with the release's own calibration, which is the *best case*
for the pseudo-reference -- and writes it as a drop-in reference cache. Any
method can then be scored against both references with the same evaluator:

    python -m fusion external-published pseudo-reference build     # cache
    python -m fusion external-published model --dataset freeman --run <sweep> \
        --override data.options.reference_source=two_view_triangulated

The difference between the two rankings is the bias the private column
carries by construction.

Fit3D (added 2026-12-16) gets the same construction from its two selected
cameras and the released calibration:

    python -m fusion external-published pseudo-reference build --dataset fit3d
    python -m fusion external-published model --dataset fit3d --run <sweep> \
        --override +data.options.reference_source=two_view_triangulated

(``+`` because the option is not part of ``data/fit3d.yaml``, whose options
are hashed into the sample-cache key of the training runs.) The released
pinhole intrinsics are used, as everywhere else for Fit3D in this
repository; against the released distortion model they move 99.5 % of the
2D keypoints by less than 0.3 px, because the subjects stay near the image
centre. Once the six rows of ``FIT3D_ROWS`` are scored against both
references,

    python -m fusion external-published pseudo-reference table --dataset fit3d

writes the supplementary table in both languages and the numbers quoted in
the text, and

    python -m fusion external-published pseudo-reference check --dataset fit3d

scores the two-view reference itself against the released one (how far
apart the two references are, per joint).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from common.paths import PROJECT_ROOT

CACHE_ROOT = PROJECT_ROOT / "local" / "runs" / "external_published" / "pseudo_reference" / "freeman"
FIT3D_CACHE_ROOT = PROJECT_ROOT / "local" / "runs" / "external_published" / "pseudo_reference" / "fit3d"
#: Rows of the Fit3D comparison of the two references, fixed before any of them was scored against the two-view
#: reference: label, trained with 3D targets, summary stem below ``external_published`` (``_pseudoref`` = two-view).
FIT3D_ROWS = (
    ("Single view A", False, "internal/fit3d_v1_2_5fold_seed0/summary_face_12joints"),
    ("CanonPose", False, "canonpose/fit3d/summary_canonical_average_12joints"),
    ("Optical-axis prior alone", False, "internal/fit3d_v1_2_5fold_seed0/summary_rule_12joints"),
    ("Ours (A+B)", False, "model/fit3d_v1_2_5fold_seed0/summary_model_12joints"),
    ("MDVPose", True, "mdvpose/fit3d/summary_procrustes_average_12joints"),
    ("Ours, reference-supervised", True, "model/fit3d_v1_2_refsup_5fold_seed0/summary_model_12joints"),
)
OURS = "Ours (A+B)"
TABLE_ZH = {
    "Method": "方法", "3D targets": "3D 目标", "yes": "是", "no": "否", "Released reference": "已发布的参考", "Two-view reference": "双视角参考", "Change (%)": "变化 (%)",
    "Rank, released": "名次，已发布参考", "Rank, two-view": "名次，双视角参考", "Ours lower, released": "本文模型更低，已发布参考", "Ours lower, two-view": "本文模型更低，双视角参考",
    "Single view A": "单视角 A", "Optical-axis prior alone": "仅光轴先验", "Ours (A+B)": "本文模型（A+B）", "Ours, reference-supervised": "本文模型，参考监督",
}


def camera_matrices(camera) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(K, R, t)`` of a FreeMan camera (its rotation is stored as a Rodrigues vector)."""
    import cv2

    rotation = np.asarray(camera.rotation, dtype=np.float64)
    R = cv2.Rodrigues(rotation)[0] if rotation.size == 3 else rotation
    return np.asarray(camera.matrix, dtype=np.float64), R, np.asarray(camera.translation, dtype=np.float64).reshape(3)


def triangulate(points_a: np.ndarray, points_b: np.ndarray, valid: np.ndarray, cam_a, cam_b, *, scale_to_m: float) -> tuple[np.ndarray, np.ndarray]:
    """DLT triangulation of ``[F, J, 2]`` image points from two calibrated views."""
    Ka, Ra, ta = camera_matrices(cam_a)
    Kb, Rb, tb = camera_matrices(cam_b)
    Pa = Ka @ np.hstack([Ra, ta.reshape(3, 1)])
    Pb = Kb @ np.hstack([Rb, tb.reshape(3, 1)])
    return triangulate_projections(points_a, points_b, valid, Pa, Pb, scale_to_m=scale_to_m)


def fit3d_projection(camera) -> np.ndarray:
    """``3 x 4`` projection matrix of a Fit3D camera (``x_camera = R (x_world - centre)``, pinhole intrinsics)."""
    K = np.array([[camera.focal[0], 0.0, camera.principal_point[0]], [0.0, camera.focal[1], camera.principal_point[1]], [0.0, 0.0, 1.0]])
    return K @ np.hstack([camera.rotation, (-camera.rotation @ camera.center).reshape(3, 1)])


def triangulate_projections(points_a: np.ndarray, points_b: np.ndarray, valid: np.ndarray, Pa: np.ndarray, Pb: np.ndarray, *, scale_to_m: float) -> tuple[np.ndarray, np.ndarray]:
    """DLT triangulation of ``[F, J, 2]`` image points from two ``3 x 4`` projection matrices."""
    import cv2

    frames, joints = points_a.shape[:2]
    out = np.zeros((frames, joints, 3), dtype=np.float32)
    ok = np.zeros((frames, joints), dtype=bool)
    flat = valid.reshape(-1)
    if flat.any():
        xa = points_a.reshape(-1, 2)[flat].T.astype(np.float64)
        xb = points_b.reshape(-1, 2)[flat].T.astype(np.float64)
        homogeneous = cv2.triangulatePoints(Pa, Pb, xa, xb)
        points = (homogeneous[:3] / homogeneous[3]).T * scale_to_m
        finite = np.isfinite(points).all(axis=-1)
        buffer = np.zeros((frames * joints, 3), dtype=np.float32)
        buffer[flat] = np.where(finite[:, None], points, 0.0)
        out = buffer.reshape(frames, joints, 3)
        mask = np.zeros(frames * joints, dtype=bool)
        mask[flat] = finite
        ok = mask.reshape(frames, joints)
    return out, ok


def build_freeman(benchmark_root: Path | None = None, *, subjects: Sequence[int] | None = None, scale_to_m: float = 0.01) -> dict[str, Any]:
    """Write ``<cache>/<session>.npz`` with the two-view triangulated reference of every session."""
    from fusion.benchmarks.freeman.dataset import _load_cameras
    from fusion.benchmarks.freeman.training import load_manifest_sessions

    from .keypoints2d import freeman_view
    from .mapping import COCO17_FROM_MHR70

    root = Path(benchmark_root or PROJECT_ROOT / "local" / "runs" / "freeman_benchmark_cluster")
    ids = list(subjects) if subjects else sorted(int(p.stem.split("_")[1]) for p in (root / "manifests").glob("subject_*_sessions.json"))
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    written, skipped = [], []
    for subject in ids:
        for session in load_manifest_sessions(root, subject):
            out = CACHE_ROOT / f"{session.session_id}.npz"
            if out.is_file():
                written.append(session.session_id)
                continue
            try:
                cameras = _load_cameras(Path(session.keypoints3d_path).parents[1] / "cameras" / f"{session.session_id}.json")
                views = [freeman_view(root, subject, session.session_id, view) for view in (session.pair.view_a, session.pair.view_b)]
                frames = min(len(views[0].frame_ids), len(views[1].frame_ids))
                index = list(COCO17_FROM_MHR70)
                points = [v.points[:frames][:, index] for v in views]
                valid = views[0].valid[:frames][:, index] & views[1].valid[:frames][:, index]
                joints, ok = triangulate(points[0], points[1], valid, cameras[session.pair.view_a], cameras[session.pair.view_b], scale_to_m=scale_to_m)
                np.savez_compressed(out, keypoints3d=joints, valid=ok, frame_ids=views[0].frame_ids[:frames], views=[session.pair.view_a, session.pair.view_b])
                written.append(session.session_id)
            except Exception as error:  # a session without a SAM3D cache is simply skipped
                skipped.append({"session": session.session_id, "error": str(error)})
    manifest = {"sessions": len(written), "skipped": skipped, "cache": str(CACHE_ROOT), "scale_to_m": scale_to_m,
                "note": "COCO17 joints triangulated from the two selected views' SAM3D 2D keypoints with the release calibration"}
    (CACHE_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[pseudo-reference] {len(written)} sessions cached, {len(skipped)} skipped -> {CACHE_ROOT}")
    return manifest


def build_fit3d(*, subjects: Sequence[str] | None = None, overrides: Sequence[str] = ()) -> dict[str, Any]:
    """Write ``<cache>/<subject>/<sequence>.npz`` with the two-view triangulated reference of every Fit3D sequence.

    The two cameras are the selected pair that every method fuses; the 2D
    keypoints are those of the SAM3D cache on the frames both views share.
    Fit3D world coordinates are metres.
    """
    from omegaconf import OmegaConf

    from fusion.benchmarks.fit3d.cli import read_selected_views
    from fusion.benchmarks.fit3d.dataset import discover_sequences, load_camera
    from fusion.benchmarks.fit3d.sam3d import load_prediction
    from fusion.benchmarks.fit3d.trials import common_frames
    from fusion.data.fit3d import _resolve
    from fusion.train import compose_config

    from .mapping import COCO17_FROM_MHR70

    options = OmegaConf.to_container(compose_config(["data=fit3d", *overrides]).data.options, resolve=True)
    dataset_root, derived_root = _resolve(options["dataset_root"]), _resolve(options["sam3d_derived_root"])
    split, stride = str(options.get("split", "train")), int(options.get("frame_stride", 1))
    views = read_selected_views(_resolve(options["benchmark_root"]) / "selected_views.json")
    index = list(COCO17_FROM_MHR70)
    written, skipped = [], []
    for sequence in discover_sequences(dataset_root, split=split, subjects=sorted(subjects) if subjects else None, actions=None):
        selected = views.get((sequence.subject_key, sequence.sequence_key))
        if selected is None:
            continue
        out = FIT3D_CACHE_ROOT / sequence.subject_key / f"{sequence.sequence_key}.npz"
        name = f"{sequence.subject_key}/{sequence.sequence_key}"
        if out.is_file():
            written.append(name)
            continue
        try:
            frame_ids = common_frames(derived_root, sequence, selected, frame_stride=stride, split=split)
            pair = [load_prediction(derived_root, sequence, camera, frame_ids, split=split) for camera in (selected.view_a, selected.view_b)]
        except FileNotFoundError as error:  # a sequence without a SAM3D cache is skipped, as in the data module
            skipped.append({"sequence": name, "error": str(error)})
            continue
        valid = pair[0].valid_2d[:, index] & pair[1].valid_2d[:, index]
        joints, ok = triangulate_projections(pair[0].points_2d[:, index], pair[1].points_2d[:, index], valid,
                                             fit3d_projection(load_camera(sequence, selected.view_a)), fit3d_projection(load_camera(sequence, selected.view_b)), scale_to_m=1.0)
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, keypoints3d=joints, valid=ok, frame_ids=np.asarray(frame_ids, dtype=np.int64), views=[selected.view_a, selected.view_b])
        written.append(name)
    FIT3D_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    manifest = {"sequences": len(written), "skipped": skipped, "cache": str(FIT3D_CACHE_ROOT), "scale_to_m": 1.0,
                "note": "COCO17 joints triangulated from the two selected views' SAM3D 2D keypoints with the released pinhole calibration"}
    (FIT3D_CACHE_ROOT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[pseudo-reference] {len(written)} Fit3D sequences cached, {len(skipped)} skipped -> {FIT3D_CACHE_ROOT}")
    return manifest


def fit3d_reference_distance(*, stride: int = 10, overrides: Sequence[str] = ()) -> dict[str, Any]:
    """PA-MPJPE of the cached two-view reference against the released reference of Fit3D.

    The two-view reference is scored as if it were a method: per frame, a
    similarity alignment on the 12 comparison joints both references cover
    (frames with fewer than six such joints are skipped).

    Args:
        stride: Every ``stride``-th cached frame is used.
        overrides: Hydra overrides of the Fit3D data config.

    Returns:
        Frame mean and median, subject means and per-joint means (mm); also
        written to ``against_released_reference.json`` in the cache.
    """
    import torch
    from omegaconf import OmegaConf

    from common.paths import CONFIG_ROOT
    from fusion.benchmarks.fit3d.dataset import discover_sequences, load_reference
    from fusion.data.fit3d import _resolve, joints3d_25_to_mhr70
    from fusion.data.freeman import coco17_to_mhr70
    from fusion.keypoints.config import load_skeleton_spec
    from fusion.metrics import procrustes_align
    from fusion.train import compose_config

    from .evaluate import COMPARISON_JOINTS

    options = OmegaConf.to_container(compose_config(["data=fit3d", *overrides]).data.options, resolve=True)
    names = list(load_skeleton_spec(CONFIG_ROOT / "shared" / "skeleton_mhr70.yaml").joint_names)
    index = [names.index(joint) for joint in COMPARISON_JOINTS]
    found = discover_sequences(_resolve(options["dataset_root"]), split=str(options.get("split", "train")), subjects=None, actions=None)
    sequences = {(s.subject_key, s.sequence_key): s for s in found}
    frames: dict[str, list[np.ndarray]] = {}
    joint_sum, joint_count = np.zeros(len(index)), np.zeros(len(index))
    for path in sorted(FIT3D_CACHE_ROOT.glob("*/*.npz")):
        with np.load(path) as cached:
            ids = cached["frame_ids"][::stride]
            two_view, valid_two = coco17_to_mhr70(cached["keypoints3d"][::stride].astype(np.float32), cached["valid"][::stride])
        released, valid_released = joints3d_25_to_mhr70(load_reference(sequences[(path.parent.name, path.stem)].reference_path)[ids])
        valid = torch.from_numpy(np.asarray(valid_two)[:, index] & np.asarray(valid_released)[:, index])
        keep = valid.sum(dim=1) >= 6
        source = torch.nan_to_num(torch.from_numpy(np.asarray(two_view)[:, index]).float())[keep]
        target = torch.nan_to_num(torch.from_numpy(np.asarray(released)[:, index]).float())[keep]
        valid = valid[keep]
        error = ((procrustes_align(source, target, valid) - target).norm(dim=-1) * valid).numpy() * 1000.0
        count = valid.numpy().sum(axis=1)
        frames.setdefault(path.parent.name, []).append(error.sum(axis=1) / count)
        joint_sum += error.sum(axis=0)
        joint_count += valid.numpy().sum(axis=0)
    pooled = np.concatenate([np.concatenate(values) for values in frames.values()])
    result = {
        "frames": int(pooled.size), "stride": stride, "joints": list(COMPARISON_JOINTS), "frame_mean_mm": float(pooled.mean()), "frame_median_mm": float(np.median(pooled)),
        "subject_mean_mm": {subject: float(np.concatenate(values).mean()) for subject, values in frames.items()},
        "per_joint_mm": {joint: float(value) for joint, value in zip(COMPARISON_JOINTS, joint_sum / joint_count)},
    }
    (FIT3D_CACHE_ROOT / "against_released_reference.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"[pseudo-reference] two-view against released reference: {result['frame_mean_mm']:.1f} mm (median {result['frame_median_mm']:.1f}) over {result['frames']} frames; per joint "
          + ", ".join(f"{joint} {value:.0f}" for joint, value in result["per_joint_mm"].items()))
    return result


def fit3d_comparison(root: Path | None = None) -> list[dict[str, Any]]:
    """Every row of ``FIT3D_ROWS`` against the released and the two-view reference.

    Returns:
        One dict per row: fold-mean PA-MPJPE (mm) and its rank under each
        reference, the relative change, and the number of subjects for whom
        our label-free model has the lower error under each reference.
    """
    root = root or PROJECT_ROOT / "local" / "runs" / "external_published"
    loaded = {}
    for label, _, stem in FIT3D_ROWS:
        loaded[label] = [json.loads((root / f"{stem}{tag}.json").read_text(encoding="utf-8")) for tag in ("", "_pseudoref")]
    rows = []
    for label, supervised, _ in FIT3D_ROWS:
        released, two_view = (1000.0 * payload["summary"]["pa_mpjpe_mean"] for payload in loaded[label])
        row = {"method": label, "targets_3d": supervised, "released_mm": released, "two_view_mm": two_view, "change_percent": 100.0 * (two_view / released - 1.0)}
        for key, ours, other in zip(("released", "two_view"), loaded[OURS], loaded[label]):
            subjects = sorted(set(ours["per_subject"]) & set(other["per_subject"]))
            row[f"subjects_{key}"] = len(subjects)
            row[f"ours_lower_{key}"] = sum(ours["per_subject"][s]["pa_mpjpe"] < other["per_subject"][s]["pa_mpjpe"] for s in subjects)
        rows.append(row)
    for key in ("released", "two_view"):
        for rank, index in enumerate(np.argsort([row[f"{key}_mm"] for row in rows]), start=1):
            rows[int(index)][f"{key}_rank"] = rank
    return rows


def fit3d_table(rows: Sequence[dict[str, Any]], *, zh: bool = False) -> str:
    """The comparison as a booktabs ``tabular`` (English, or Chinese with ``zh``)."""
    word = (lambda text: TABLE_ZH.get(text, text)) if zh else (lambda text: text)
    header = ["Method", "3D targets", "Released reference", "Two-view reference", "Change (%)", "Rank, released", "Rank, two-view", "Ours lower, released", "Ours lower, two-view"]
    lines = ["\\begin{tabular}{llrrrrrrr}", "\\toprule", " & ".join(word(h).replace("%", "\\%") for h in header) + "\\\\", "\\midrule"]
    for index, row in enumerate(rows):
        if index and row["targets_3d"] != rows[index - 1]["targets_3d"]:
            lines.append("\\midrule")
        lower = ["--", "--"] if row["method"] == OURS else [f"{row[f'ours_lower_{key}']}/{row[f'subjects_{key}']}" for key in ("released", "two_view")]
        change = f"{row['change_percent']:+.0f}".replace("-", "$-$")
        cells = [word(row["method"]), word("yes" if row["targets_3d"] else "no"), f"{row['released_mm']:.1f}", f"{row['two_view_mm']:.1f}", change, str(row["released_rank"]), str(row["two_view_rank"]), *lower]
        lines.append(" & ".join(cells) + "\\\\")
    return "\n".join([*lines, "\\bottomrule", "\\end{tabular}"]) + "\n"


def write_fit3d_table(paper: Path) -> list[dict[str, Any]]:
    """Write ``tables/fit3d_two_view_reference.tex`` in both languages and the numbers next to the English one."""
    rows = fit3d_comparison()
    for zh, folder in ((False, paper / "scientific_report_initial" / "tables"), (True, paper / "zh" / "tables")):
        (folder / "fit3d_two_view_reference.tex").write_text(fit3d_table(rows, zh=zh), encoding="utf-8")
    (paper / "scientific_report_initial" / "tables" / "fit3d_two_view_reference.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    for row in rows:
        print(f"[pseudo-reference] {row['method']:28s} released {row['released_mm']:6.1f} mm (#{row['released_rank']})  two-view {row['two_view_mm']:6.1f} mm (#{row['two_view_rank']})  {row['change_percent']:+5.0f} %"
              f"  ours lower {row['ours_lower_released']}/{row['subjects_released']} -> {row['ours_lower_two_view']}/{row['subjects_two_view']}")
    return rows


def main(argv: Sequence[str] | None = None) -> int:  # pragma: no cover - thin CLI
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("build", "table", "check"))
    parser.add_argument("--paper", type=Path, default=PROJECT_ROOT.parent / "paper", help="directory with scientific_report_initial/ and zh/ (table)")
    parser.add_argument("--dataset", default="freeman", choices=("freeman", "fit3d"))
    parser.add_argument("--benchmark-root", type=Path, default=None)
    parser.add_argument("--subjects", nargs="*", default=None)
    parser.add_argument("--scale-to-m", type=float, default=0.01)
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.action in ("table", "check") and args.dataset != "fit3d":
        parser.error(f"'{args.action}' is implemented for Fit3D (the FreeMan comparison is in the paper's supplementary two-view table)")
    if args.action == "table":
        write_fit3d_table(args.paper)
    elif args.action == "check":
        fit3d_reference_distance()
    elif args.dataset == "fit3d":
        build_fit3d(subjects=args.subjects)
    else:
        build_freeman(args.benchmark_root, subjects=[int(s) for s in args.subjects] if args.subjects else None, scale_to_m=args.scale_to_m)
    return 0

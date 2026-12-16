"""Two-view triangulated pseudo-reference (pure geometry and the Fit3D reference switch)."""

from __future__ import annotations

import numpy as np
import pytest

from fusion.benchmarks.fit3d.schema import Fit3DCamera
from fusion.external.published import pseudo_reference


def _camera(name: str, yaw_deg: float, centre) -> Fit3DCamera:
    a = np.deg2rad(yaw_deg)
    # rows = camera axes in world coordinates: x right, y down (world -z), z forward
    forward = np.array([np.cos(a), np.sin(a), 0.0])
    right = np.array([-np.sin(a), np.cos(a), 0.0])
    rotation = np.stack([right, np.array([0.0, 0.0, -1.0]), forward])
    if np.linalg.det(rotation) < 0:
        rotation[0] *= -1
    return Fit3DCamera(camera_id=name, rotation=rotation, center=np.asarray(centre, float), focal=np.array([1090.0, 1086.0]), principal_point=np.array([470.0, 443.0]))


def test_fit3d_projection_matches_the_camera_and_triangulation_recovers_the_points():
    cam_a, cam_b = _camera("a", 0.0, [-4.0, 0.0, 1.0]), _camera("b", 90.0, [0.0, -4.0, 1.0])
    rng = np.random.default_rng(0)
    points = rng.uniform(-0.6, 0.6, size=(5, 17, 3)) + np.array([0.0, 0.0, 1.0])
    uv_a, depth_a = cam_a.project(points)
    uv_b, depth_b = cam_b.project(points)
    assert (depth_a > 0).all() and (depth_b > 0).all()
    # the projection matrix reproduces Fit3DCamera.project
    homogeneous = np.concatenate([points, np.ones((5, 17, 1))], axis=-1) @ pseudo_reference.fit3d_projection(cam_a).T
    assert homogeneous[..., :2] / homogeneous[..., 2:] == pytest.approx(uv_a, abs=1e-6)
    valid = np.ones((5, 17), dtype=bool)
    valid[0, 3] = False
    joints, ok = pseudo_reference.triangulate_projections(uv_a, uv_b, valid, pseudo_reference.fit3d_projection(cam_a), pseudo_reference.fit3d_projection(cam_b), scale_to_m=1.0)
    assert ok.sum() == valid.sum() and not ok[0, 3] and (joints[0, 3] == 0).all()
    assert joints[ok] == pytest.approx(points[ok], abs=1e-4)


def test_the_cached_joint_order_is_the_one_the_data_modules_scatter_back():
    from fusion.benchmarks.freeman.mapping import _MHR_INDICES
    from fusion.external.published.mapping import COCO17_FROM_MHR70

    assert tuple(COCO17_FROM_MHR70) == tuple(_MHR_INDICES)


def test_fit3d_reference_switch_reads_the_cache_and_never_falls_back(tmp_path):
    from types import SimpleNamespace

    from fusion.data.fit3d import Fit3DDataModule

    module = Fit3DDataModule.__new__(Fit3DDataModule)
    module.config = SimpleNamespace(options={"reference_source": "two_view_triangulated", "pseudo_reference_root": str(tmp_path)})
    assert module._two_view_reference
    trial = SimpleNamespace(person_id="s03", trial_id="squat", face_map=np.array([0, 2, 4, 9]))
    with pytest.raises(FileNotFoundError):
        module._load_two_view_reference(trial)
    (tmp_path / "s03").mkdir()
    keypoints = np.arange(3 * 17 * 3, dtype=np.float32).reshape(3, 17, 3) + 1.0
    valid = np.ones((3, 17), dtype=bool)
    valid[1, 5] = False
    np.savez(tmp_path / "s03" / "squat.npz", keypoints3d=keypoints, valid=valid, frame_ids=np.array([0, 2, 4]))
    reference, reference_valid = module._load_two_view_reference(trial)
    assert reference.shape == (4, 70, 3) and reference_valid.sum(axis=1).tolist() == [17, 16, 17, 0]  # frame 9 is not cached
    module.config = SimpleNamespace(options={})
    assert not module._two_view_reference
    module.config = SimpleNamespace(options={"reference_source": "other"})
    with pytest.raises(ValueError):
        module._two_view_reference


def test_fit3d_comparison_ranks_and_counts(tmp_path):
    """Ranks, relative change and the per-subject counts come from the two summaries of each row."""
    import json

    from fusion.external.published.pseudo_reference import FIT3D_ROWS, fit3d_comparison, fit3d_table

    released = {"Single view A": 50.0, "CanonPose": 100.0, "Optical-axis prior alone": 46.0, "Ours (A+B)": 48.0, "MDVPose": 20.0, "Ours, reference-supervised": 25.0}
    two_view = {"Single view A": 40.0, "CanonPose": 90.0, "Optical-axis prior alone": 13.0, "Ours (A+B)": 12.0, "MDVPose": 30.0, "Ours, reference-supervised": 26.0}
    for label, _, stem in FIT3D_ROWS:
        for tag, values in (("", released), ("_pseudoref", two_view)):
            path = tmp_path / f"{stem}{tag}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            mean = values[label] / 1000.0
            path.write_text(json.dumps({"summary": {"pa_mpjpe_mean": mean}, "per_subject": {"s03": {"pa_mpjpe": mean}, "s04": {"pa_mpjpe": mean + 0.001}}}))
    rows = {row["method"]: row for row in fit3d_comparison(tmp_path)}
    assert rows["MDVPose"]["released_rank"] == 1 and rows["MDVPose"]["two_view_rank"] == 4
    assert rows["Ours (A+B)"]["released_rank"] == 4 and rows["Ours (A+B)"]["two_view_rank"] == 1
    assert rows["Ours (A+B)"]["change_percent"] == pytest.approx(-75.0)
    assert (rows["MDVPose"]["ours_lower_released"], rows["MDVPose"]["ours_lower_two_view"], rows["MDVPose"]["subjects_two_view"]) == (0, 2, 2)
    table = fit3d_table(list(rows.values()))
    assert "MDVPose & yes & 20.0 & 30.0 & +50 & 1 & 4 & 0/2 & 2/2\\\\" in table
    assert "Ours (A+B) & no & 48.0 & 12.0 & $-$75 & 4 & 1 & -- & --\\\\" in table
    assert "本文模型（A+B）" in fit3d_table(list(rows.values()), zh=True)

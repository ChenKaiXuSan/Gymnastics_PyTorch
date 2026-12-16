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

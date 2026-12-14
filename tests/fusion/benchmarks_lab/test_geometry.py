"""Calibration handling: upright cameras, relative pose and the multi-camera triangulation."""
import cv2
import numpy as np
import pytest

from fusion.benchmarks.lab import gt_noise, same_source


def _camera(tangential=(0.004, -0.003)):
    rotation, _ = cv2.Rodrigues(np.array([0.2, -0.4, 0.1]))
    return {
        "K": np.array([[1300.0, 0.0, 930.0], [0.0, 1290.0, 545.0], [0.0, 0.0, 1.0]]),
        "dist": np.array([-0.08, 0.1, tangential[0], tangential[1], 0.0]),
        "R": rotation,
        "t": np.array([0.1, -0.2, 3.0]),
        "image_size": np.array([1920, 1080]),
    }


@pytest.mark.parametrize("view", ["face", "side"])
def test_upright_camera_reproduces_the_rotated_image(monkeypatch, view):
    camera = _camera()
    monkeypatch.setattr(same_source, "load_camera", lambda name, root=None: camera)
    upright = same_source.upright_camera(view)
    points = np.random.default_rng(0).uniform(-0.5, 0.5, (40, 3))
    original = gt_noise.project(points, camera)
    width, height = camera["image_size"]
    if view == "face":  # counter-clockwise quarter turn
        expected = np.stack([original[:, 1], width - 1 - original[:, 0]], axis=1)
    else:  # clockwise quarter turn
        expected = np.stack([height - 1 - original[:, 1], original[:, 0]], axis=1)
    assert np.allclose(gt_noise.project(points, upright), expected, atol=1e-6)
    assert tuple(upright["image_size"]) == (1080, 1920)


def test_calibrated_relative_pose_maps_face_to_side():
    face, side = _camera(), _camera()
    side["R"], _ = cv2.Rodrigues(np.array([0.0, 1.5, 0.0]))
    side["t"] = np.array([0.3, 0.0, 2.5])
    rotation, translation = same_source.calibrated_relative_pose(face, side)
    world = np.random.default_rng(1).normal(size=(10, 3))
    in_face = world @ face["R"].T + face["t"]
    in_side = world @ side["R"].T + side["t"]
    assert np.allclose(in_face @ rotation.T + translation, in_side)
    assert same_source.rotation_angle_deg(np.eye(3)) == pytest.approx(0.0)


def _ring(count=6, radius=3.0):
    cameras = []
    for index in range(count):
        angle = 2 * np.pi * index / count
        centre = np.array([radius * np.sin(angle), 0.0, radius * np.cos(angle)])
        forward = -centre / np.linalg.norm(centre)
        right = np.cross(np.array([0.0, -1.0, 0.0]), forward)
        down = np.cross(forward, right)
        rotation = np.stack([right, down, forward])
        cameras.append({"K": np.array([[1300.0, 0.0, 960.0], [0.0, 1300.0, 540.0], [0.0, 0.0, 1.0]]), "dist": np.array([-0.05, 0.02, 0.0, 0.0, 0.0]), "R": rotation, "t": -rotation @ centre})
    return cameras


def test_triangulation_recovers_points_and_rejects_an_outlier_camera():
    cameras = _ring()
    points = np.random.default_rng(2).uniform(-0.4, 0.4, (30, 3))
    image = np.stack([gt_noise.project(points, camera) for camera in cameras])
    scores = np.ones(image.shape[:2])
    recovered, views = gt_noise.triangulate(image, scores, cameras)
    assert np.allclose(recovered, points, atol=1e-4) and (views == len(cameras)).all()
    corrupted = image.copy()
    corrupted[2] += 120.0  # one camera far off
    recovered, views = gt_noise.triangulate(corrupted, scores, cameras)
    assert np.allclose(recovered, points, atol=1e-4) and (views == len(cameras) - 1).all()


def test_axis_angles_keep_the_direction_next_to_the_folded_angle():
    from fusion.benchmarks.lab.analyses import _line_azimuth, axis_angles

    front = axis_angles(np.tile([0.0, -0.2, 0.98], (5, 1)))
    behind = axis_angles(np.tile([0.0, -0.2, -0.98], (5, 1)))
    assert front["horizontal_from_frontal_deg"] == pytest.approx(behind["horizontal_from_frontal_deg"]) == pytest.approx(0.0)
    assert front["azimuth_deg"] == pytest.approx(0.0) and abs(behind["azimuth_deg"]) == pytest.approx(180.0)
    assert front["elevation_deg"] < 0
    # A missing row leaves a NaN in place without spoiling the rest of the series.
    angles = np.linspace(0.0, 4.0, 9)
    points = np.zeros((9, 2, 3))
    points[:, 1] = np.c_[np.cos(angles), np.zeros(9), np.sin(angles)]
    points[3] = np.nan
    series = _line_azimuth(points, 0, 1, np.array([0.0, 1.0, 0.0]), (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])))
    assert np.isnan(series[3]) and np.allclose(np.delete(series, 3), np.delete(angles, 3))


def test_triangulation_needs_two_confident_cameras():
    cameras = _ring()
    points = np.zeros((3, 3))
    image = np.stack([gt_noise.project(points, camera) for camera in cameras])
    scores = np.zeros(image.shape[:2])
    scores[0] = 1.0
    recovered, views = gt_noise.triangulate(image, scores, cameras)
    assert np.isnan(recovered).all() and (views == 0).all()


def test_ungated_triangulation_uses_every_confident_detection():
    cameras = _ring()
    points = np.random.default_rng(5).uniform(-0.4, 0.4, (12, 3))
    image = np.stack([gt_noise.project(points, camera) for camera in cameras])
    scores = np.ones(image.shape[:2])
    scores[1] = 0.1  # below the score threshold: not used
    image[1] += 300.0
    recovered, views = gt_noise.triangulate(image, scores, cameras, gate_px=None)
    assert np.allclose(recovered, points, atol=1e-4) and (views == len(cameras) - 1).all()
    shifted = image.copy()
    shifted[2] += 15.0  # a confident camera 15 px off moves the ungated solution; nothing is dropped
    moved, views = gt_noise.triangulate(shifted, scores, cameras, gate_px=None)
    assert (views == len(cameras) - 1).all() and np.linalg.norm(moved - points, axis=1).min() > 1e-3
    assert gt_noise.FLOOR_VARIANT in gt_noise.VARIANTS and gt_noise.VARIANTS["ungated"] is None

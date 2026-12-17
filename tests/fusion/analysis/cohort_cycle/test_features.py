from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fusion.analysis.cohort_cycle.features import (
    axial_rotation_from_pose,
    angular_jerk,
    compute_core_scalars,
    extract_publication_features,
    leave_one_cycle_out_repeatability,
    match_pose_frames,
    peak_rotation_phase,
)


def _upright_pose(frames: int) -> np.ndarray:
    points = np.zeros((frames, 70, 3), dtype=np.float64)
    points[:, 9] = (-0.2, 0.0, 0.0)
    points[:, 10] = (0.2, 0.0, 0.0)
    points[:, 5] = (-0.3, 1.0, 0.0)
    points[:, 6] = (0.3, 1.0, 0.0)
    points[:, 41] = (0.7, 0.5, 0.7)
    points[:, 62] = (-0.7, 0.5, -0.7)
    return points


def _rotating_pose(theta: np.ndarray) -> np.ndarray:
    points = _upright_pose(len(theta))
    points[:, 9, 0] = -0.2 * np.cos(theta)
    points[:, 9, 2] = -0.2 * np.sin(theta)
    points[:, 10, 0] = 0.2 * np.cos(theta)
    points[:, 10, 2] = 0.2 * np.sin(theta)
    return points


def test_core_scalars_recover_known_rom_speed_tilt_and_duration():
    """Wrong units or trunk geometry must fail on an analytic pose."""
    timestamps = np.linspace(0.0, 2.0, 101)
    theta = np.linspace(0.0, 1.0, 101)
    omega = np.full(101, 0.5)
    values = compute_core_scalars(
        theta,
        omega,
        timestamps,
        _upright_pose(101),
        direction_sign=1,
    )

    assert values["trunk_axial_rotation_rom"] == pytest.approx(0.9)
    assert values["angular_speed_p95"] == pytest.approx(0.5)
    assert values["trunk_tilt_p95"] == pytest.approx(0.0, abs=1e-7)
    assert values["cycle_duration"] == pytest.approx(2.0)
    assert values["wrist_lead_p95"] == pytest.approx(np.pi / 4.0)


def test_peak_phase_and_wrist_lead_do_not_depend_on_the_orientation_sign():
    """Flipping a cycle must not move its peak phase or change the wrist."""
    timestamps = np.linspace(0.0, 2.0, 101)
    theta = np.where(np.arange(101) < 40, 0.5, -0.5)
    theta[30] = 1.0  # larger positive excursion
    theta[70] = -0.8
    omega = np.gradient(theta, timestamps)
    points = _upright_pose(101)
    points[:, 62] = points[:, 41] + np.array([0.3, 0.0, 0.1])
    body = compute_core_scalars(
        theta, omega, timestamps, points, direction_sign=1
    )
    flipped = compute_core_scalars(
        -theta, -omega, timestamps, points, direction_sign=-1
    )

    assert body["peak_rotation_phase"] == pytest.approx(0.70)
    assert flipped["peak_rotation_phase"] == body["peak_rotation_phase"]
    assert flipped["wrist_lead_p95"] == body["wrist_lead_p95"]


def test_peak_rotation_phase_is_the_body_frame_minimum():
    """Peak phase is the signed minimum, not the largest absolute excursion."""
    theta = np.zeros(101)
    theta[20] = 3.0
    theta[73] = -2.0
    assert peak_rotation_phase(theta) == pytest.approx(0.73)


def test_angular_jerk_rejects_negligible_rom_and_is_finite_otherwise():
    """The normalized jerk denominator must not explode for static cycles."""
    timestamps = np.linspace(0.0, 1.0, 101)
    with pytest.raises(ValueError, match="negligible"):
        angular_jerk(np.zeros(101), timestamps)

    value = angular_jerk(np.sin(2.0 * np.pi * timestamps), timestamps)
    assert np.isfinite(value)


def test_leave_one_cycle_out_repeatability_matches_known_displacement():
    """Using the evaluated cycle in its own template would bias error downward."""
    base = np.zeros((101, 20, 3), dtype=np.float64)
    shifted = np.ones_like(base)
    identical_errors = leave_one_cycle_out_repeatability(
        np.stack([base, base, base])
    )
    np.testing.assert_allclose(identical_errors, 0.0)

    errors = leave_one_cycle_out_repeatability(
        np.stack([base, base, shifted])
    )
    assert errors[2] == pytest.approx(1.0)
    assert errors[0] == pytest.approx(0.5)


def test_axial_rotation_is_derived_from_shoulder_and_pelvis_axes():
    """Pose-source sensitivities must use one source-independent definition."""
    theta = np.linspace(-0.4, 0.8, 101)
    points = _upright_pose(len(theta))
    points[:, 9, 0] = -0.5 * np.cos(theta)
    points[:, 9, 2] = -0.5 * np.sin(theta)
    points[:, 10, 0] = 0.5 * np.cos(theta)
    points[:, 10, 2] = 0.5 * np.sin(theta)

    recovered = axial_rotation_from_pose(points)

    np.testing.assert_allclose(recovered, theta, atol=1e-12)


def test_match_pose_frames_uses_exact_unique_face_frame_ids():
    """A deterministic full sequence must be sliced to the identical cycle."""
    source = np.arange(5 * 70 * 3, dtype=np.float64).reshape(5, 70, 3)
    matched = match_pose_frames(
        source,
        np.array([10, 20, 30, 40, 50]),
        np.array([40, 20, 50]),
    )
    np.testing.assert_array_equal(matched, source[[3, 1, 4]])

    with pytest.raises(ValueError, match="duplicate"):
        match_pose_frames(
            source,
            np.array([10, 20, 20, 40, 50]),
            np.array([20]),
        )
    with pytest.raises(ValueError, match="missing"):
        match_pose_frames(
            source,
            np.array([10, 20, 30, 40, 50]),
            np.array([99]),
        )


def test_extract_publication_writes_cycle_person_qc_and_phase_artifacts(
    tmp_path: Path,
):
    """Dropping cycle order, repeatability, or QC provenance breaks analysis."""
    publication = tmp_path / "oof"
    rows = []
    timestamps = np.linspace(0.0, 2.0, 101)
    theta = np.sin(2.0 * np.pi * timestamps / 2.0)
    omega = np.gradient(theta, timestamps)
    deterministic_poses = []
    deterministic_maps = []
    for cycle_index in range(4):
        cycle_id = f"cycle_{cycle_index:03d}"
        cycle_root = publication / "person_1" / cycle_id
        cycle_root.mkdir(parents=True)
        face_map = np.arange(101) + cycle_index * 101
        source_pose = _rotating_pose(theta)
        np.savez_compressed(
            cycle_root / "prediction.npz",
            kpts_body=_upright_pose(101),
            kpts_face_canonical=source_pose,
            kpts_side_canonical=source_pose,
            theta_fused_rad=theta,
            omega_fused_rad_s=omega,
            timestamps=timestamps,
            frame_valid=np.ones(101, dtype=bool),
            joint_valid=np.ones((101, 70), dtype=bool),
            face_map=face_map,
        )
        deterministic_poses.append(source_pose)
        deterministic_maps.append(face_map)
        rows.append(
            {
                "person_id": "1",
                "cohort": "elderly",
                "outer_fold": "0",
                "cycle_id": cycle_id,
                "prediction_path": (
                    f"person_1/{cycle_id}/prediction.npz"
                ),
            }
        )
    with (publication / "oof_provenance.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    output = tmp_path / "features"

    summary = extract_publication_features(publication, output)

    assert summary["cycles"] == 4
    assert summary["people"] == 1
    cycle_table = pd.read_csv(output / "cycle_features.csv")
    assert list(cycle_table["normalized_cycle_position"]) == pytest.approx(
        [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0]
    )
    assert list(cycle_table["whole_body_repeatability"]) == pytest.approx(
        [0.0, 0.0, 0.0, 0.0]
    )
    person_table = pd.read_csv(output / "person_features.csv")
    assert len(person_table) == 1
    assert person_table.loc[0, "eligible_cycles"] == 4
    assert (output / "qc_exclusions.csv").is_file()
    phase = np.load(output / "phase_curves.npz")
    assert phase["theta"].shape == (4, 101)

    face_output = tmp_path / "features_face"
    face_summary = extract_publication_features(
        publication,
        face_output,
        pose_source="face",
    )
    assert face_summary["eligible_cycles"] == 4
    face_cycles = pd.read_csv(face_output / "cycle_features.csv")
    assert set(face_cycles["pose_source"]) == {"face"}
    assert face_cycles["trunk_axial_rotation_rom"].notna().all()

    deterministic_root = tmp_path / "deterministic"
    deterministic_person = deterministic_root / "person_1"
    deterministic_person.mkdir(parents=True)
    np.savez_compressed(
        deterministic_person / "fused_sequence.npz",
        kpts_body=np.concatenate(deterministic_poses),
        face_map=np.concatenate(deterministic_maps),
    )
    deterministic_output = tmp_path / "features_deterministic"
    deterministic_summary = extract_publication_features(
        publication,
        deterministic_output,
        pose_source="deterministic",
        deterministic_root=deterministic_root,
    )
    assert deterministic_summary["eligible_cycles"] == 4
    deterministic_cycles = pd.read_csv(
        deterministic_output / "cycle_features.csv"
    )
    assert set(deterministic_cycles["pose_source"]) == {"deterministic"}


def test_phase_curves_keep_the_body_frame_sign(tmp_path: Path):
    """A cycle whose negative excursion dominates must not be flipped in the curves.

    The scalar descriptors orient each cycle by its dominant excursion; the
    phase curves keep the body-frame sign so that participants' curves can be
    pooled (flipping near-symmetric cycles scrambled the cohort curves).
    """
    publication = tmp_path / "oof"
    timestamps = np.linspace(0.0, 2.0, 101)
    wave = np.sin(2.0 * np.pi * timestamps / 2.0)
    theta = np.where(wave > 0.0, wave, 1.5 * wave)  # negative excursion larger
    omega = np.gradient(theta, timestamps)
    rows = []
    for cycle_index in range(4):
        cycle_id = f"cycle_{cycle_index:03d}"
        cycle_root = publication / "person_1" / cycle_id
        cycle_root.mkdir(parents=True)
        pose = _rotating_pose(theta)
        np.savez_compressed(
            cycle_root / "prediction.npz",
            kpts_body=_upright_pose(101),
            kpts_face_canonical=pose,
            kpts_side_canonical=pose,
            theta_fused_rad=theta,
            omega_fused_rad_s=omega,
            timestamps=timestamps,
            frame_valid=np.ones(101, dtype=bool),
            joint_valid=np.ones((101, 70), dtype=bool),
            face_map=np.arange(101) + cycle_index * 101,
        )
        rows.append(
            {
                "person_id": "1",
                "cohort": "elderly",
                "outer_fold": "0",
                "cycle_id": cycle_id,
                "prediction_path": f"person_1/{cycle_id}/prediction.npz",
            }
        )
    with (publication / "oof_provenance.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    output = tmp_path / "features"

    extract_publication_features(publication, output)

    phase = np.load(output / "phase_curves.npz")
    expected = np.interp(np.linspace(0.0, 2.0, 101), timestamps, theta)
    assert phase["theta"][0] == pytest.approx(expected, abs=1e-9)
    assert phase["omega"][0][:10].mean() > 0.0
    cycles = pd.read_csv(output / "cycle_features.csv")
    assert cycles["peak_rotation_phase"].iloc[0] == pytest.approx(
        float(np.argmin(expected)) / 100.0
    )
    manifest = (output / "feature_manifest.json").read_text(encoding="utf-8")
    assert '"phase_curve_orientation": "body_frame"' in manifest

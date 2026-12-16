"""Native-time validation must measure the cohort's actual descriptors."""
import numpy as np
import pytest

from common.skeletons import MHR70_INDEX
from fusion.analysis.native_measurement import (
    cycle_descriptors, interpolate_cycle_residual, validate_test_membership,
)
from fusion.analysis.cohort_cycle.features import compute_core_scalars


def motion():
    t = np.linspace(0, 2, 121)
    theta = .4 * np.sin(np.pi * t)
    p = np.zeros((len(t), 70, 3))
    p[:, MHR70_INDEX['left-hip']] = [-.15, 0, 0]
    p[:, MHR70_INDEX['right-hip']] = [.15, 0, 0]
    shoulder = np.c_[.25*np.cos(theta), np.zeros(len(t)), .25*np.sin(theta)]
    p[:, MHR70_INDEX['left-shoulder']] = -shoulder + [0, .5, 0]
    p[:, MHR70_INDEX['right-shoulder']] = shoulder + [0, .5, 0]
    p[:, MHR70_INDEX['right-wrist']] = [.5, .3, .1]
    p[:, MHR70_INDEX['left-wrist']] = [-.5, .3, .1]
    return p, t, np.ones(len(t), dtype=bool)


def test_native_descriptors_match_cohort_and_physical_time():
    from fusion.analysis.cohort_cycle.features import axial_rotation_from_pose
    p, t, valid = motion()
    actual = cycle_descriptors(p, t, valid)
    theta = axial_rotation_from_pose(p)
    old = compute_core_scalars(theta, np.gradient(theta, t), t, p, direction_sign=1)
    assert actual['rom_deg'] == pytest.approx(np.rad2deg(old['trunk_axial_rotation_rom']))
    assert actual['speed_p95_deg_s'] == pytest.approx(np.rad2deg(old['angular_speed_p95']))
    assert actual['log_jerk'] == pytest.approx(old['log_dimensionless_angular_jerk'])
    slower = cycle_descriptors(p, t * 2, valid)
    assert slower['speed_p95_deg_s'] == pytest.approx(actual['speed_p95_deg_s'] / 2)
    assert slower['log_jerk'] == pytest.approx(actual['log_jerk'])


def test_invalid_time_and_long_or_edge_gaps_are_rejected():
    p, t, valid = motion()
    bad_t = t.copy(); bad_t[2] = bad_t[1]
    with pytest.raises(ValueError, match='time'):
        cycle_descriptors(p, bad_t, valid)
    valid[30:60] = False
    with pytest.raises(ValueError, match='gap|valid'):
        cycle_descriptors(p, t, valid)
    valid[:] = True; valid[0] = False
    with pytest.raises(ValueError, match='gap'):
        cycle_descriptors(p, t, valid)


def test_cycle_interpolation_preserves_boundaries_and_constant_residuals():
    native_t = np.array([0., .2, .8, 2., 2.4, 2.9])
    phased_t = np.array([0., .5, 2., 2.5])
    residual = np.zeros((4, 2, 3)); residual[:2] = 1; residual[2:] = 9
    out = interpolate_cycle_residual(native_t, [(0, 3), (3, 6)], phased_t, [(0, 2), (2, 4)], residual)
    np.testing.assert_array_equal(out[:3], 1)
    np.testing.assert_array_equal(out[3:], 9)
    with pytest.raises(ValueError, match='cycle'):
        interpolate_cycle_residual(native_t, [(0, 6)], phased_t, [(0, 2), (2, 4)], residual)


def test_test_subjects_must_be_disjoint_and_predictions_in_their_fold():
    validate_test_membership('1', {'train': ['2'], 'val': ['3'], 'test': ['1']}, set())
    with pytest.raises(ValueError, match='test|fold'):
        validate_test_membership('2', {'train': ['2'], 'val': [], 'test': ['1']}, set())
    with pytest.raises(ValueError, match='test|fold'):
        validate_test_membership('1', {'train': ['1'], 'val': [], 'test': ['1']}, set())
    with pytest.raises(ValueError, match='duplicate'):
        validate_test_membership('1', {'train': [], 'val': [], 'test': ['1']}, {'1'})


def test_anatomical_reference_frame_is_invariant_to_world_rotation_and_scale():
    from fusion.sample import canonicalize_view
    from fusion.analysis.cohort_cycle.features import axial_rotation_from_pose
    p, t, valid = motion()
    np.testing.assert_allclose(np.abs(axial_rotation_from_pose(p)), np.abs(.4*np.sin(np.pi*t)), atol=1e-10)
    angle = .7
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                         [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    mask = np.zeros((len(t), 70), dtype=bool)
    for name in ('left-hip', 'right-hip', 'left-shoulder', 'right-shoulder'):
        mask[:, MHR70_INDEX[name]] = True
    first, _, _ = canonicalize_view(p, mask)
    moved, _, _ = canonicalize_view(3*p@rotation + [4, 1, -2], mask)
    a, b = cycle_descriptors(first, t, valid), cycle_descriptors(moved, t, valid)
    for key in a:
        assert a[key] == pytest.approx(b[key], abs=2e-4)


def test_subject_aggregation_does_not_treat_cycles_as_independent(tmp_path):
    from fusion.analysis.native_measurement import summarize, METRICS, VARIANTS
    rows = []
    for protocol in ('native', 'decimate2', 'savgol100ms'):
        for subject, count, error in [('a', 9, 1.), ('b', 1, 3.)]:
            for _ in range(count):
                for variant in VARIANTS:
                    row = dict(protocol=protocol, subject=subject, variant=variant)
                    for metric in METRICS:
                        row[metric+'_error'] = error
                        row[metric+'_bias'] = -error
                    rows.append(row)
    summary = summarize(rows, tmp_path)
    assert len(summary['comparisons']) == 27
    for row in summary['rows']:
        assert row['subjects'] == 2
        assert row['rom_deg_error'] == 2.  # equal subjects, not 1.2 from cycles
    assert all(c['raw_p'] == c['holm_p'] == 1 for c in summary['comparisons'])


def test_omitted_timestamp_interval_cannot_hide_a_long_gap():
    p, t, valid = motion()
    retained = np.r_[0:40, 81:121]
    # Every retained point is valid, but 0.70 s is unobserved in a 2 s cycle.
    with pytest.raises(ValueError, match='timestamp gap'):
        cycle_descriptors(p[retained], t[retained], valid[retained])


def test_nonuniform_timestamps_without_a_long_gap_remain_supported():
    p, t, valid = motion()
    nonuniform = 2 * (t / 2) ** 1.2
    values = cycle_descriptors(p, nonuniform, valid)
    assert all(np.isfinite(value) for value in values.values())


@pytest.mark.parametrize("protocol", ["native", "decimate2", "savgol100ms"])
def test_freeman_time_correction_only_rescales_speed(protocol):
    from fusion.analysis.native_measurement import descriptor_times

    points, _, valid = motion()
    t = np.arange(len(points)) / 25
    corrected = descriptor_times("freeman", t)
    np.testing.assert_allclose(corrected, np.arange(len(t)) / 30)
    np.testing.assert_allclose(descriptor_times("freeman", corrected), corrected)
    np.testing.assert_allclose(t, np.arange(len(t)) / 25)
    assert descriptor_times("fit3d", t) is t
    old = cycle_descriptors(points, t, valid, protocol=protocol)
    new = cycle_descriptors(points, corrected, valid, protocol=protocol)
    assert new["speed_p95_deg_s"] == pytest.approx(old["speed_p95_deg_s"] * 1.2)
    for key in ("rom_deg", "log_jerk"):
        assert new[key] == pytest.approx(old[key])


def test_freeman_preserves_gaps_and_rejects_unexpected_rates():
    from fusion.analysis.native_measurement import descriptor_times

    frames = np.array([0, 1, 2, 4, 5])
    np.testing.assert_allclose(descriptor_times("freeman", frames / 25), frames / 30)
    with pytest.raises(ValueError, match="frame interval"):
        descriptor_times("freeman", frames / 60)

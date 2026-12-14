"""Take registry and cycle records of the laboratory validation."""
import json

import numpy as np
import pytest

from cycle_alignment.cycle_records import read_cycle_record
from cycle_alignment.cycles import CycleSpan, DetectionSettings
from fusion.benchmarks.lab import cycles
from fusion.benchmarks.lab.takes import BY_SUBJECT, NATIVE_FPS, TAKES, resolve_takes, standard_subjects


def test_registry_has_five_standard_takes_and_one_separate_take():
    assert len({take.subject_id for take in TAKES}) == len(TAKES) == 6
    assert standard_subjects() == ("9001", "9002", "9003", "9004", "9005")
    assert len({take.participant for take in TAKES if take.standard}) == 5
    assert not BY_SUBJECT["9102"].standard and BY_SUBJECT["9102"].participant == BY_SUBJECT["9002"].participant
    assert [take.subject_id for take in resolve_takes(["9003"])] == ["9003"]
    assert len(resolve_takes(None)) == 6
    with pytest.raises(ValueError):
        resolve_takes(["1"])


def test_onset_cut_uses_the_reference_clock(tmp_path, monkeypatch):
    import fusion.benchmarks.lab.takes as takes

    trial = tmp_path / "synchronization" / "trials" / "t"
    trial.mkdir(parents=True)
    np.savez(trial / "frame_mapping.npz", trunk1_frame=np.arange(3, 13), trunk2_frame=np.arange(10), relative_seconds=np.arange(10) / 10.0)
    (trial / "manifest.json").write_text(json.dumps({"start_reference_pts_seconds": 0.2}))
    monkeypatch.setattr(takes, "trial_dir", lambda take, root=None: trial)
    mapping = takes.load_frame_mapping(BY_SUBJECT["9001"])
    assert mapping["seconds"][0] == 0.0 and mapping["reference_seconds"][0] == pytest.approx(0.2)
    assert list(mapping["face"][:2]) == [0, 1] and list(mapping["side"][:2]) == [3, 4]


def test_missing_rows_are_interpolated_for_detection_only():
    keypoints = np.zeros((5, 70, 3))
    keypoints[:, :, 0] = np.arange(5)[:, None]
    present = np.array([True, False, False, True, True])
    damaged = keypoints.copy()
    damaged[~present] = np.nan
    filled = cycles.fill_missing_rows(damaged, present)
    assert np.allclose(filled, keypoints)
    assert cycles.fill_missing_rows(keypoints, np.ones(5, dtype=bool)) is keypoints
    with pytest.raises(ValueError):
        cycles.fill_missing_rows(damaged, np.zeros(5, dtype=bool))


def _settings() -> DetectionSettings:
    return DetectionSettings()


def test_record_uses_the_private_layout_with_hardware_offset(tmp_path):
    spans = [CycleSpan(100, 170, 240), CycleSpan(240, 300, 380)]
    path = cycles.write_record(cycles.record_path(tmp_path, "9001"), BY_SUBJECT["9001"], spans, _settings(), extra={"rows": 500})
    assert path == tmp_path / "person_9001" / "alignment_record_9001.json"
    record = read_cycle_record(path)
    assert record.cycles == ((100, 170, 240), (240, 300, 380)) and record.side_cycles == record.cycles
    assert record.fps == pytest.approx(NATIVE_FPS) and record.subject_id == "9001"
    metadata = json.loads(path.read_text())["metadata"]
    assert metadata["offset_side_to_face"] == 0 and metadata["offset_source"] == "hardware_sync"


def test_restricted_record_keeps_only_loadable_cycles(tmp_path):
    spans = [CycleSpan(0, 5, 10), CycleSpan(10, 15, 20), CycleSpan(20, 25, 30)]
    source = cycles.write_record(cycles.record_path(tmp_path / "a", "9001"), BY_SUBJECT["9001"], spans, _settings(), extra={})
    face = np.ones(30, dtype=bool)
    side = np.ones(30, dtype=bool)
    side[15] = False  # the middle of the second cycle
    face[29] = False  # the last row of the third cycle
    summary = cycles.restrict_record(source, cycles.record_path(tmp_path / "b", "9001"), face, side)
    assert summary == {"kept": 1, "unloadable": [1, 2]}
    assert read_cycle_record(cycles.record_path(tmp_path / "b", "9001")).cycles == ((0, 5, 10),)

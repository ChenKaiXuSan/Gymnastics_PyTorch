"""Row-exact loading of the laboratory takes and descriptor scoring."""
import numpy as np
import pytest

from common.skeletons import MHR70_INDEX
from cycle_alignment.cycles import CycleSpan, DetectionSettings
from fusion.benchmarks.lab import cycles, evaluate, predict
from fusion.benchmarks.lab.takes import BY_SUBJECT


def _write_frame(directory, row, value):
    directory.mkdir(parents=True, exist_ok=True)
    points = np.full((70, 3), float(value), dtype=np.float32)
    np.savez(directory / f"{row:06d}_sam3d_body.npz", output=np.array({"frame_idx": row, "pred_keypoints_3d": points}, dtype=object))


@pytest.fixture
def lab_inputs(tmp_path, monkeypatch):
    take = BY_SUBJECT["9001"]
    rows = 40
    monkeypatch.setattr(predict, "load_frame_mapping", lambda take, root=None: {"seconds": np.arange(rows) / 60.0})
    for view, base in (("face", 100.0), ("side", 200.0)):
        for row in range(rows):
            if view == "side" and row == 12:
                continue  # one missing side row inside the first cycle
            _write_frame(tmp_path / "inputs" / "sam3d_body_results" / "person" / take.subject_id / view, row, base + row)
    settings = DetectionSettings()
    cycles.write_record(cycles.record_path(tmp_path / "cycles", take.subject_id), take, [CycleSpan(5, 12, 20), CycleSpan(20, 27, 35)], settings, extra={})
    return tmp_path


def test_missing_row_is_an_invalid_frame_and_does_not_shift_the_pairing(lab_inputs):
    trials = predict.lab_trial_loader(lab_inputs / "inputs", lab_inputs / "cycles")("9001")
    assert [t.trial_id for t in trials] == ["cycle_000", "cycle_001"]
    first, second = trials
    assert list(first.face_map) == list(range(5, 20)) and list(first.side_map) == list(range(5, 20))
    assert np.allclose(first.face[:, 0, 0], 100.0 + np.arange(5, 20))
    gap = 12 - 5
    assert np.isnan(first.side[gap]).all() and not first.valid_side[gap].any()
    assert first.valid_side[np.arange(15) != gap].all()
    assert np.allclose(first.side[gap + 1, 0, 0], 200.0 + 13)  # the frame after the gap keeps its own row
    assert np.allclose(second.side[:, 0, 0], 200.0 + np.arange(20, 35))


def test_side_shift_reads_later_side_rows(lab_inputs):
    trials = predict.lab_trial_loader(lab_inputs / "inputs", lab_inputs / "cycles", side_shift=3)("9001")
    second = trials[1]
    assert list(second.face_map) == list(range(20, 35)) and list(second.side_map) == list(range(23, 38))
    assert np.allclose(second.side[:, 0, 0], 200.0 + np.arange(23, 38))
    with pytest.raises(ValueError):
        predict.lab_trial_loader(lab_inputs / "inputs", lab_inputs / "cycles", side_shift=10)("9001")


def test_sample_rows_follow_the_record(lab_inputs):
    assert list(predict.sample_rows(lab_inputs / "cycles", "9001")) == list(range(5, 35))


def _motion(amplitude, frames=121):
    t = np.linspace(0, 2, frames)
    theta = amplitude * np.sin(np.pi * t)
    p = np.zeros((frames, 70, 3), dtype=np.float32)
    p[:, MHR70_INDEX["left-hip"]] = [-0.15, 0, 0]
    p[:, MHR70_INDEX["right-hip"]] = [0.15, 0, 0]
    shoulder = np.c_[0.25 * np.cos(theta), np.zeros(frames), 0.25 * np.sin(theta)]
    p[:, MHR70_INDEX["left-shoulder"]] = -shoulder + [0, 0.5, 0]
    p[:, MHR70_INDEX["right-shoulder"]] = shoulder + [0, 0.5, 0]
    valid = np.zeros((frames, 70), dtype=bool)
    valid[:, [MHR70_INDEX[n] for n in ("left-hip", "right-hip", "left-shoulder", "right-shoulder")]] = True
    return p, valid, t


def test_score_cycles_reports_signed_and_absolute_descriptor_errors():
    reference, valid, t = _motion(0.5)
    poses = {name: _motion(amplitude)[0] for name, amplitude in (("face", 0.4), ("side", 0.3), ("rule", 0.45), ("model", 0.5))}
    masks = {name: valid for name in poses}
    rows, exclusions = evaluate.score_cycles(poses, masks, t, [(0, len(t))], reference, valid, reference_canonical=True, meta={"subject": "9001", "fold": "fold_01"})
    assert not exclusions and len(rows) == 4 * 3
    native = {row["variant"]: row for row in rows if row["protocol"] == "native"}
    assert native["model"]["rom_deg_error"] == pytest.approx(0.0, abs=1e-4)
    assert native["face"]["rom_deg_bias"] < 0 and native["face"]["rom_deg_error"] == pytest.approx(-native["face"]["rom_deg_bias"])
    assert native["side"]["rom_deg_error"] > native["face"]["rom_deg_error"] > native["rule"]["rom_deg_error"]
    assert native["face"]["rom_deg_reference"] == pytest.approx(native["model"]["rom_deg"])


def test_score_cycles_excludes_a_cycle_without_enough_common_frames():
    reference, valid, t = _motion(0.5)
    poses = {name: reference for name in ("face", "side", "rule", "model")}
    masks = {name: valid.copy() for name in poses}
    masks["side"][30:90] = False
    rows, exclusions = evaluate.score_cycles(poses, masks, t, [(0, len(t))], reference, valid, reference_canonical=True)
    assert not rows and {e["protocol"] for e in exclusions} == set(evaluate.MEASUREMENTS)


def test_reference_is_restricted_to_the_model_skeleton():
    points = np.ones((4, 70, 3))
    points[1, 5] = np.nan
    restricted, valid = evaluate.restrict_to_skeleton(points, [5, 6, 9, 10])
    assert valid.sum() == 4 * 4 - 1 and not valid[:, 0].any() and not valid[1, 5]
    assert (restricted[~valid] == 0).all()

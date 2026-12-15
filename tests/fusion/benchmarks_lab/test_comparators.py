"""Summaries and the report table of the label-free comparators on the laboratory takes."""
import numpy as np
import pytest

from fusion.benchmarks.lab import comparators, report

STANDARD = ["9001", "9002", "9003", "9004", "9005"]


def _runs(values_mm, folds=("all",)):
    return {fold: {s: {"pa_mpjpe": (v + i) / 1000.0, "entries": 100, "windows": 1} for s, v in values_mm.items()} for i, fold in enumerate(folds)}


def _scored():
    model = dict(zip(STANDARD, [20.0, 22.0, 21.0, 19.0, 25.0]))
    worse = {s: v + d for (s, v), d in zip(model.items(), [3.0, 5.0, 4.0, 4.0, 4.0])}
    mixed = {s: v + d for (s, v), d in zip(model.items(), [1.0, -1.0, 2.0, -2.0, 0.5])}
    return {"canonpose": _runs(worse, ("fold_01", "fold_02", "fold_03")), "jitter_weighted_body_average": _runs(mixed), "model": _runs(model)}


def test_summary_averages_runs_and_pairs_every_method_with_the_model():
    summary = comparators.summarize_scores(_scored(), {"standard": STANDARD, "nonstandard": []})
    assert summary["order"] == ["jitter_weighted_body_average", "canonpose", "model"]
    assert "nonstandard" not in summary["groups"]
    canonpose = summary["methods"]["canonpose"]
    assert canonpose["runs"] == 3 and canonpose["participants_mm"]["9001"] == pytest.approx(24.0)  # 23, 24, 25 over the three folds
    assert canonpose["run_sd_mm"]["9001"] == pytest.approx(1.0)
    block = summary["groups"]["standard"]
    paired = block["canonpose"]["minus_model_mm"]
    assert paired["estimate"] == pytest.approx(5.0) and paired["participants_with_lower_model_error"] == 5
    differences = np.array([4.0, 6.0, 5.0, 5.0, 5.0])
    half = 2.7764451 * differences.std(ddof=1) / np.sqrt(5)  # t(0.975, 4)
    assert paired["ci95"] == pytest.approx([5.0 - half, 5.0 + half], abs=1e-5)
    assert block["jitter_weighted_body_average"]["minus_model_mm"]["participants_with_lower_model_error"] == 3
    assert "minus_model_mm" not in block["model"]


def test_largest_difference_compares_run_means_per_participant():
    first = {"model": _runs({"9001": 20.0, "9002": 22.0}, ("fold_01", "fold_02"))}
    second = {"model": _runs({"9001": 20.5, "9002": 22.0}, ("fold_01", "fold_02")), "other": _runs({"9001": 99.0, "9002": 99.0})}
    assert comparators.largest_difference(first, second) == pytest.approx(0.5)


def test_report_table_lists_the_methods_in_the_order_of_the_main_table():
    summary = comparators.summarize_scores(_scored(), {"standard": STANDARD})
    summary["checks"] = {"primary_analysis_max_abs_difference_mm": 0.0}
    text = report.comparators_table(summary)
    lines = text.splitlines()
    assert [line.split("|")[1].strip() for line in lines[2:5]] == ["Jitter-weighted fusion", "CanonPose", "Ours (A+B)"]
    assert "5.00 [" in lines[3] and "5/5" in lines[3]
    assert "reference row" in lines[4]
    assert "at most 0.000 mm" in text


def test_reference_root_cuts_a_row_indexed_same_source_reference_into_cycles(tmp_path, monkeypatch):
    import json

    from fusion.benchmarks.lab import cycles
    from fusion.benchmarks.lab.takes import BY_SUBJECT

    take = BY_SUBJECT["9001"]
    points = np.full((40, 70, 3), np.nan, dtype=np.float32)
    points[10:30] = np.arange(40, dtype=np.float32)[10:30, None, None]
    stored = tmp_path / "reference_same_source" / "estimated"
    stored.mkdir(parents=True)
    np.savez_compressed(stored / "person_9001.npz", points=points)
    record = tmp_path / "record.json"
    record.write_text(json.dumps({"cycles": [{"cycle_index": 0, "face_video_frames": {"start": 10, "end": 20}}, {"cycle_index": 1, "face_video_frames": {"start": 20, "end": 30}}]}), encoding="utf-8")
    monkeypatch.setattr(cycles, "record_path", lambda root, subject: record)
    assert comparators.reference_root(tmp_path, [take]) == tmp_path / "reference_gt"
    root = comparators.reference_root(tmp_path, [take], "same_source_estimated")
    second = np.load(root / "person_9001" / "cycle_001" / "joints_3d_sequence.npz", allow_pickle=True)
    assert second["joints_3d"].shape == (10, 70, 3) and second["joints_3d"][0, 0, 0] == 20.0
    assert second["frame_records"][0] == {"face_frame_index": 20, "side_frame_index": 20}
    with pytest.raises(ValueError):
        comparators.reference_root(tmp_path, [take], "unknown")


def test_reference_table_puts_both_references_side_by_side():
    scored = _scored()
    gt = {"reference_label": "10-camera reference", **comparators.summarize_scores(scored, {"standard": STANDARD})}
    shifted = {m: {f: {s: {**v, "pa_mpjpe": v["pa_mpjpe"] - (0.008 if m == "model" else 0.0)} for s, v in run.items()} for f, run in runs.items()} for m, runs in scored.items()}
    same = {"reference_label": "same-source reference (private recipe)", **comparators.summarize_scores(shifted, {"standard": STANDARD})}
    lines = report.comparators_reference_table({"gt": gt, "same_source_estimated": same}).splitlines()
    assert "10-camera reference" in lines[0] and "same-source reference" in lines[0]
    jitter = [cell.strip() for cell in lines[2].split("|")[1:-1]]
    assert jitter == ["Jitter-weighted fusion", "21.5", "0.1 (3/5)", "21.5", "8.1 (5/5)"]

"""Offset convention of the synchronisation test and the validation statistics."""
import numpy as np
import pandas as pd
import pytest

from fusion.benchmarks.lab import stats, sync


def test_rms_envelope_has_the_centred_frame_layout():
    samples = np.ones(4096, dtype=np.float32)
    envelope = sync.rms_envelope(samples)
    assert len(envelope) == 1 + len(samples) // sync.HOP_LENGTH
    assert envelope[len(envelope) // 2] == pytest.approx(1.0)
    assert envelope[0] == pytest.approx(np.sqrt(0.5), rel=1e-3)  # half of the first frame is padding


def test_audio_offset_is_positive_when_the_side_stream_starts_earlier():
    from cycle_alignment.offset import estimate_offset_from_audio_envelopes

    rng = np.random.default_rng(0)
    rate, fps, offset_frames = sync.AUDIO_RATE, 60.0, 30
    event = rng.normal(size=rate * 6) * (rng.random(rate * 6) > 0.999)
    shift = int(offset_frames / fps * rate)
    face = event[shift:]  # the face stream starts ``offset`` frames later, so side_index = face_index + offset
    side = event
    estimated, confidence = estimate_offset_from_audio_envelopes(sync.rms_envelope(face), sync.rms_envelope(side), hop_seconds=sync.HOP_LENGTH / rate, fps=fps)
    assert abs(estimated - offset_frames) <= 1 and confidence > 0.5


def test_dtw_branch_is_forced_and_restored():
    from cycle_alignment import offset as module

    before = module.librosa
    with sync.dtw_path():
        assert module.librosa is not None
    assert module.librosa is before


def _table():
    rng = np.random.default_rng(3)
    rows = []
    for fold in ("fold_01", "fold_02"):
        for subject in ("9001", "9002", "9003", "9004", "9005"):
            for cycle in range(6):
                for variant, error in (("face", 6.0), ("side", 8.0), ("rule", 3.2), ("model", 3.0)):
                    row = {"fold": fold, "subject": subject, "cycle": cycle, "protocol": "native", "variant": variant}
                    for metric in stats.METRICS:
                        value = error + rng.normal(scale=0.2)
                        row.update({metric: 50 - value, f"{metric}_reference": 50.0, f"{metric}_bias": -value, f"{metric}_error": abs(value)})
                    rows.append(row)
    return pd.DataFrame(rows)


def test_fold_average_drops_cycles_missing_from_a_fold():
    table = _table()
    table = table[~((table.fold == "fold_02") & (table.subject == "9001") & (table.cycle == 0))]
    averaged = stats.fold_average(table)
    assert len(averaged) == (5 * 6 - 1) * 4
    assert not ((averaged.subject == "9001") & (averaged.cycle == 0)).any()


def test_summary_counts_participants_and_applies_the_fixed_wording():
    summary = stats.summarize(_table(), subjects=["9001", "9002", "9003", "9004", "9005"])
    assert summary["cycles"] == 30 and summary["cycles_per_subject"]["9003"] == 6
    by_key = {(c["metric"], c["other"]): c for c in summary["comparisons"]}
    face = by_key[("rom_deg", "face")]
    assert face["model_better_participants"] == 5 and face["other_minus_model_participant_mean"] == pytest.approx(3.0, abs=0.2)
    assert face["mixed_model"]["ci95"][0] > 0 and face["wording"].startswith("lower error")
    assert summary["sources"]["model"]["rom_deg"]["bias_mean_of_participants"] == pytest.approx(-3.0, abs=0.2)
    assert summary["sources"]["model"]["rom_deg"]["reference_mean_of_participants"] == pytest.approx(50.0)


def test_mixed_interval_uses_the_small_sample_t_quantile():
    rng = np.random.default_rng(5)
    groups = np.repeat(np.arange(5), 9)
    values = 1.0 + np.repeat(rng.normal(scale=1.0, size=5), 9) + rng.normal(scale=0.3, size=len(groups))
    result = stats.mixed_difference(values, groups)
    width, wald = np.diff(result["ci95"])[0], np.diff(result["ci95_wald_normal"])[0]
    assert width / wald == pytest.approx(2.776 / 1.960, rel=1e-3)  # t(4) against the normal quantile
    assert result["ci95"][0] < result["estimate"] < result["ci95"][1]


def test_participant_errors_use_only_cycles_eligible_under_every_fold():
    table = _table()
    table.loc[(table.subject == "9001") & (table.cycle == 0) & (table.fold == "fold_01"), "rom_deg_error"] = 1000.0
    dropped = table[~((table.fold == "fold_02") & (table.subject == "9001") & (table.cycle == 0))]
    summary = stats.summarize(dropped, subjects=["9001", "9002", "9003", "9004", "9005"])
    assert summary["cycles_per_subject"]["9001"] == 5
    assert summary["sources"]["model"]["rom_deg"]["error_participants"]["9001"] < 10.0


def test_outcome_wording_follows_the_protocol():
    assert stats.outcome_wording(4, 5, 1.0, [0.2, 1.8]).startswith("lower error")
    assert stats.outcome_wording(3, 5, 1.0, [0.2, 1.8]) == "mixed"
    assert stats.outcome_wording(4, 5, 1.0, [-0.2, 2.2]) == "mixed"
    assert stats.outcome_wording(2, 5, 0.1, [-0.5, 0.7]) == "no lower error was observed"
    assert "higher" in stats.outcome_wording(0, 5, -2.0, [-3.0, -1.0])


def test_repeated_measures_limits_of_agreement_recover_the_variance_components():
    rng = np.random.default_rng(4)
    subjects = np.repeat(np.arange(40), 25)
    differences = 2.0 + np.repeat(rng.normal(scale=3.0, size=40), 25) + rng.normal(scale=1.0, size=len(subjects))
    result = stats.bland_altman_repeated(differences, subjects)
    assert result["bias"] == pytest.approx(2.0, abs=1.0)
    assert result["within_sd"] == pytest.approx(1.0, abs=0.1) and result["between_sd"] == pytest.approx(3.0, abs=0.8)
    assert result["loa_high"] - result["loa_low"] == pytest.approx(2 * 1.96 * result["total_sd"])
    single = stats.bland_altman_repeated(np.array([1.0, 2.0, 3.0]), np.array(["a", "a", "a"]))
    assert single["between_sd"] == 0.0


def test_fewer_than_five_participants_are_not_assessed():
    assert stats.outcome_wording(1, 1, 1.0, [0.5, 1.5]).startswith("not assessed")


def test_noise_rule_overrides_the_wording_below_the_split_half_difference():
    from fusion.benchmarks.lab import report

    comparison = {"other_minus_model_participant_mean": 0.8, "wording": "lower error than this source in this sample"}
    assert report.reported_wording(comparison, 1.0) == report.NOISE_WORDING
    assert report.reported_wording(comparison, 0.5) == comparison["wording"]
    assert report.reported_wording(comparison, None) == comparison["wording"]
    assert report.reported_wording({**comparison, "other_minus_model_participant_mean": -0.8}, 1.0) == report.NOISE_WORDING


def _cycle_table(tmp_path, lengths):
    """Synthetic scored cycles: two folds, five standard participants, estimate = 0.6 * reference + 20."""
    import pandas as pd

    from fusion.benchmarks.lab.takes import standard_subjects

    rng = np.random.default_rng(3)
    rows = []
    for index, subject in enumerate(standard_subjects()):
        for cycle, frames in enumerate(lengths):
            reference = 50.0 + 10.0 * index + rng.normal(0, 3)
            for fold in ("fold_01", "fold_02"):
                for variant in ("face", "side", "rule", "model"):
                    value = 0.6 * reference + 20.0
                    rows.append({"fold": fold, "subject": subject, "cycle": cycle, "frames": frames, "protocol": "native", "variant": variant, "valid_frames": frames,
                                 **{f"{m}{suffix}": v for m in ("rom_deg", "speed_p95_deg_s", "log_jerk") for suffix, v in (("", value), ("_reference", reference), ("_bias", value - reference), ("_error", abs(value - reference)))}})
    target = tmp_path / "results" / "field"
    target.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(target / "cycles.csv", index=False)
    return tmp_path


def test_bias_structure_recovers_a_compressed_scale(tmp_path):
    from fusion.benchmarks.lab import analyses

    summary = analyses.run_bias_structure(_cycle_table(tmp_path, [140] * 6))
    entry = summary["metrics"]["rom_deg"]["model"]
    assert len(summary["participants"]) == 5
    assert abs(entry["between_slope"] - 0.6) < 1e-6 and abs(entry["within_slope"] - 0.6) < 1e-6
    assert entry["between_pearson"] > 0.999 and entry["bias_ci95_t"][0] < entry["bias_mean_of_participants"] < entry["bias_ci95_t"][1]


def test_length_sensitivity_drops_only_the_long_cycle(tmp_path):
    from fusion.benchmarks.lab import analyses

    summary = analyses.run_length_sensitivity(_cycle_table(tmp_path, [140, 150, 145, 460, 150, 142]))
    assert [(d["cycle"], d["frames"]) for d in summary["dropped"]] == [(3, 460)] * 5
    assert summary["native"]["cycles"] == 25

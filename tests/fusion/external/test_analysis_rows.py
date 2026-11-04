"""Regression contracts for the paper's cohort and cycle strata."""

import pytest
import torch

from fusion.external.published.analysis_rows import frame_strata


def batch(subjects=("1", "80", "81", "138")):
    phase = torch.tensor([0., .125, .25, .375, .5, .625, .75, .875])
    n, t = len(subjects), len(phase)
    return {
        "subject_id": list(subjects), "frame_mask": torch.ones(n, t, dtype=torch.bool),
        "valid_a": torch.ones(n, t, 12, dtype=torch.bool),
        "valid_b": torch.ones(n, t, 12, dtype=torch.bool),
        "phase": phase.repeat(n, 1), "phase_valid": torch.ones(n, t, dtype=torch.bool),
        "half_index": (phase >= .5).long().repeat(n, 1),
    }


def test_cohort_labels_follow_explicit_mapping():
    mapping = {"1": "elderly", "80": "elderly", "81": "student", "138": "student"}
    result = frame_strata(batch(), "gymnastics", cohorts=mapping)
    assert [row[0] for row in result["cohort"]] == list(mapping.values())


@pytest.mark.parametrize("subject", ["135", "999"])
def test_unknown_subject_cannot_silently_join_a_cohort(subject):
    with pytest.raises(ValueError, match="cohort"):
        frame_strata(batch((subject,)), "gymnastics", cohorts={"1": "elderly"})


def test_both_cycle_turns_and_both_mid_swings_are_labelled():
    labels = frame_strata(batch(), "freeman")["phase_region"][0]
    assert labels == ["turn-around", "between", "mid-swing", "between"] * 2


def test_unknown_middle_or_phase_is_not_interpreted():
    item = batch()
    item["half_index"][0] = -1
    item["phase_valid"][1] = False
    labels = frame_strata(item, "freeman")["phase_region"]
    assert set(labels[0]) == {"unknown"}
    assert set(labels[1]) == {"unknown"}

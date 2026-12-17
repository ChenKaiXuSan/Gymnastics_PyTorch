# Peak-rotation phase and wrist lead in the body frame: pre-registration, 17 December 2026 JST

Written and committed before any descriptor value under the new definitions
was computed. It follows `phase_curve_body_frame_2026-12-17.md`, which moved
the phase curves to the body frame and left the eight scalar descriptors
unchanged. On 17 December 2026 the author decided that the two scalar
descriptors that depend on the cycle orientation are also redefined in the
body frame.

## Why

Before this change, every cycle was flipped by `align_rotation_direction`
(`preprocess.py`) so that its larger median-centred excursion was positive.
The two excursions of a trunk-rotation cycle are nearly equal, so which one
counts as larger is close to random (82% of older adults' and 62% of
students' cycles had sign -1; 85 of 137 participants had cycles flipped both
ways; see the phase-curve record). Two descriptors depend on that choice:

* `peak_rotation_phase`: the phase of the largest absolute median-centred
  rotation. The flip does not change it, but which excursion is larger moves
  the peak from about phase 0.45 to about 0.9, so the descriptor is bimodal
  across participants.
* `wrist_lead_p95`: computed from the right wrist when the sign is +1 and the
  left wrist when it is -1.

The paper reports both with a dagger and does not interpret them.

## Change

Only these two descriptors change. Both use the same body-frame orientation
as the phase curves: the raw sign of the pelvis-to-shoulder angle, the same
for every cycle; cycles start at the same extreme of the right-wrist azimuth.

* `peak_rotation_phase`: the phase of the **minimum** of the phase-normalised
  body-frame axial rotation, `argmin(theta_phase) / (K - 1)`, with
  `theta_phase = phase_normalize(np.unwrap(theta_clean), timestamps, K = 101)`,
  i.e. the curve already written to `phase_curves.npz`. In the body frame the
  cycle starts and ends near the positive extreme, so the maximum lies at the
  cycle boundary (phase 0 or 1), whereas the minimum is the single extreme
  inside the cycle.
* `wrist_lead_p95`: the 95th percentile of the absolute lagging-wrist angle of
  the **right wrist** for every cycle (`wrist_lead_trajectory(kpts_clean,
  BODY_FRAME_DIRECTION)`, `BODY_FRAME_DIRECTION = 1`), the wrist of the
  phase-curve record.

Unchanged, and computed exactly as before: rotation range, angular speed
P95, trunk tilt P95, cycle duration, log dimensionless angular jerk,
whole-body repeatability, the quality control, the mixed models, the
correction families (Holm over the same eight descriptors in each family,
four curves in the phase family), the permutation counts and seeds.
`align_rotation_direction` stays in use for the three scalars that already
used the flipped signal (range, speed, jerk; all sign-invariant), so their
values stay byte-identical. There is no tunable setting.

## What was known when this was written

* The code at commit e9f8c4e and the canonical phase-curve results it
  produced: the body-frame rotation curve keeps one phase cluster
  (0.62-0.79, p_Holm 0.012, older adults 2-4 deg higher). Also the figure of
  the median body-frame rotation curves from the exploratory check:
  both cohorts start near +20 to +25 deg, reach their minimum of about -25 deg
  near phase 0.4 and return. The choice of the minimum, not the maximum, was
  made after seeing these curves.
* The published values of both descriptors (Supplementary Table S19) under the
  old orientation.
* Holm bounds for the six unchanged descriptors, computed from the published
  raw p values with the two changed p values set to 0 and to 1: angular speed
  0.0074-0.0098, jerk and tilt 0.029-0.041, cycle duration 0.16-0.26,
  repeatability 0.31-0.63, rotation range 0.31-0.77.
* No value of either descriptor under the new definitions had been computed.

## Expectations (before running)

* Peak phase: participant medians near the curve minimum, between 0.30 and
  0.55 in both cohorts, with at most 5% of participants above 0.70 (against
  7/80 and 15/57 before). The large published contrast (standardised -0.45,
  p_Holm 1.9e-5) is expected to shrink, because it followed from the
  different shares of flipped cycles; no direction is predicted.
* Wrist lead: values remain near 3 rad, with a narrower student interquartile
  range than before (2.50-3.04). The published contrast (+0.57, p_Holm
  1.9e-7) is expected to shrink; no direction is predicted.
* Cycle-to-cycle consistency (ICC) of both descriptors is expected to rise
  from 0.17-0.28.
* The six unchanged descriptors keep their estimates, and their Holm-adjusted
  p values stay within the bounds above, so none changes significance at
  0.05.

## Procedure and acceptance checks

1. Code: `features.py` computes the two descriptors as above; tests cover
   both definitions (a synthetic cycle whose minimum and right-wrist angle are
   known). The cohort-cycle tests must pass.
2. `features` for the fused, face, side and deterministic sources into a
   scratch folder. Accept only if `qc_exclusions.csv`, `qc_summary.json` and
   `phase_curves.npz` are byte-identical to `local/runs/cohort_cycle/v1_2`,
   and `cycle_features.csv` and `person_features.csv` differ only in the
   `peak_rotation_phase` and `wrist_lead_p95` columns. Any other difference,
   including a changed exclusion, stops the procedure and nothing is replaced.
3. `analyze` with the README configuration (primary source `ours`;
   sensitivity sources face, side, deterministic; 10,000 permutations; seed
   20260728). Accept only if `phase_clusters.csv` is identical and the rows of
   the six unchanged descriptors differ only in Holm-adjusted columns.
4. `within_person_report` (and `tables`), then `assessment_report` (and
   `tables`); the assessment uses only rotation range, angular speed and jerk
   and must be unchanged.
5. Replace the outputs in `local/runs/cohort_cycle/v1_2`, after archiving the
   previous files with the paper sources.

## Reporting, fixed in advance

* Both descriptors are reported like the other six: no dagger, no "not
  interpreted"; effects, Holm-adjusted p values, MAD, ICC and the
  within-person rows come from the new outputs.
* The Methods state that the two descriptors were redefined in the body frame
  after the original orientation rule was found to flip cycles with
  near-equal excursions; the old values are not reported.
* Neither descriptor has a measurement check against a reference (only
  rotation range, angular speed and jerk do), and the text says so wherever
  a cohort difference in either is described.
* If an expectation above fails, the result is reported as observed and the
  deviation is recorded below.

## Deviations and results

Run on 2026-12-17 after commit 35acf84, in the order of the procedure.

Acceptance checks:

* Tests: the cohort-cycle tests and `test_native_measurement` pass (58).
* `features`: passed. `qc_exclusions.csv`, `qc_summary.json` and
  `phase_curves.npz` are byte-identical for all four sources;
  `cycle_features.csv` differs only in the two columns and
  `person_features.csv` only in their `_median`, `_mad` and `_slope` columns;
  the manifests differ only in output hashes.
* `analyze`: passed. `phase_clusters.csv`, `exploratory_fdr.csv` and
  `sensitivity_exclusions.csv` are identical; elsewhere only the rows of the
  two descriptors and the Holm-adjusted columns changed.
* `within_person_report`: the other six descriptors differ by at most 8e-14
  (refit noise).
* `assessment_report`: `precision.csv` and the table rows are identical, and
  `group_vs_reference.csv` differs only at about 1e-12. `physical_effects.csv`
  lists all eight descriptors, so its rows for the two descriptors and its
  Holm-adjusted columns changed (deviation from "must be unchanged", which
  had overlooked that this file is not restricted to the three assessed
  descriptors).
* The outputs in `local/runs/cohort_cycle/v1_2` were replaced after the
  previous files were archived with the paper sources.

Results (primary source, older adults versus students):

| | Peak phase | Wrist lead |
|---|---|---|
| Participant medians (IQR) | 0.42 (0.40-0.44) / 0.43 (0.41-0.43); none above 0.70 | 2.49 (2.34-2.61) / 2.22 (2.04-2.42) rad |
| Mid-session cohort effect | -0.003, standardised -0.06, p_Holm 0.52 | +0.25 rad (0.17 to 0.33), standardised +0.89, p_Holm 5.4e-9 |
| Same effect on view A, view B, no residual | not significant | +0.70, +0.75, +0.88; p_Holm (within source) at most 1.3e-5 |
| ICC(1,1) | 0.04 (-0.04 to 0.31) / 0.28 (0.15 to 0.41) | 0.86 (0.79 to 0.91) / 0.86 (0.81 to 0.89) |
| Median MAD | 0.010 / 0.010, p_Holm 1 | 0.034 / 0.055 rad, p_Holm 0.0008 |
| First-to-last-cycle change | +0.004 / +0.001 | -0.050 rad (-0.078 to -0.022, uncorrected p 0.0004) / -0.023 (p 0.17) |
| Interaction p_Holm | 1 | 1 |

Unchanged descriptors, Holm-adjusted (primary source): rotation range 0.52,
angular speed 0.0086, jerk 0.035, tilt 0.035, cycle duration 0.21,
repeatability 0.47; all within the stated bounds, and no change of
significance.

Expectations met: the peak-phase medians lie near the curve minimum with no
participant above 0.70, and its contrast vanished; the student wrist-lead
interquartile range narrowed (0.38 against 0.54 rad); the wrist-lead ICC rose
to 0.86 in both cohorts; the six unchanged descriptors behaved as stated.

Deviations:

1. Wrist lead lies at 2.2-2.5 rad, not near 3 rad. The old values near 3 rad
   came from the left wrist, whose angle from the pelvis lateral axis is near
   pi at rest and which the old rule used in the flipped cycles (82% of older
   adults' and 62% of students' cycles); the right wrist is near 0 at rest.
2. The wrist-lead contrast grew (+0.89 against +0.57) instead of shrinking,
   and holds on both single views and without the residual. Like the peak
   phase, it has no measurement check against a reference.
3. The peak-phase ICC fell in older adults (0.04) instead of rising; in
   students it stayed at 0.28.
4. The peak-phase mixed model kept the random intercept only: its
   random-slope fit was singular or unconverged in the primary and the
   no-fold models (fallback of the existing analysis code).
5. Sensitivity sources: with the new wrist-lead p value in its Holm family,
   angular speed on view B alone moved from p_Holm 0.043 to 0.051, so its
   marker in the pose-source panel of the cohort figure is now open. The
   bounds above were stated for the primary source only.

Reporting: as fixed above. The paper reports these values in the cohort
section and its figure; in the same revision the supplementary cohort tables
were removed, and the Methods carry the disclosure (shares of flipped cycles,
the two wrists' rest angles) and the random-intercept note.

# Cohort phase curves in the body frame, 17 December 2026 JST

Analysis record, written before the canonical outputs were replaced but
after an exploratory check. It is therefore not a pre-registration: the
order of events is given below. The author approved the change on 17
December 2026 after seeing the exploratory result.

## Change

`fusion.analysis.cohort_cycle.features` wrote the phase curves of
`phase_curves.npz` (axial rotation, angular speed, tilt, wrist lead) with
each cycle flipped by `align_rotation_direction`, so that its larger
median-centred excursion was positive. The two excursions of a trunk-rotation
cycle are nearly equal, so the flip was close to random: 82% of the older
adults' cycles and 62% of the students' cycles had sign -1, and 85 of 137
participants had cycles flipped both ways. The pooled student curve was
scrambled (Fig. 4c of the manuscript, wide interquartile band) and the paper
did not interpret the curves or their permutation clusters.

From now on the phase curves keep the body-frame sign of the
pelvis-to-shoulder angle, the same for every cycle
(`PHASE_CURVE_ORIENTATION = "body_frame"`, recorded in the feature manifest):

* axial rotation: `np.unwrap(theta)`, no flip;
* angular speed: the unflipped angular velocity;
* tilt: unchanged (unsigned);
* wrist lead: the right wrist for every cycle (`BODY_FRAME_DIRECTION = 1`,
  the wrist that the existing convention assigns to positive rotation).

There is no tunable setting. The eight scalar descriptors, including the
phase of peak rotation and the wrist lead, keep the dominant-excursion
orientation in this change. Redefining those two descriptors in the body
frame is a separate, later step with its own pre-registration.

## Order of events

1. Exploratory, read-only (scratch folder, no repository change): the sign of
   every cycle was recovered from the stored curves and the raw
   `theta_fused_rad` (correlation exactly +1 or -1 for all 928 cycles).
   Without the flip, every participant's median curve followed the cohort
   template (137/137), and the students' mean interquartile width fell from
   29.7 to 7.4 deg (older adults 7.2 to 6.1 deg).
2. Exploratory: `cluster_permutation_test` (10,000 permutations, seed
   20260728 + 200, as in the analysis) reproduced the three published
   rotation clusters on the stored curves (p = 0.037, 0.017, 0.006) and, on
   the unflipped rotation curves, gave one cluster with p < 0.05
   (phase 0.62-0.79, p = 0.012). Angular speed was also run unflipped.
3. The author approved the body-frame curves for Fig. 4c.
4. Code change and test (this record), then the canonical rerun below.

## Canonical rerun and acceptance checks

* `features` for the fused, face, side and deterministic sources into a
  scratch folder. Accept only if `cycle_features.csv`, `person_features.csv`,
  `qc_exclusions.csv` and `qc_summary.json` are byte-identical to
  `local/runs/cohort_cycle/v1_2/features_*`; `phase_curves.npz` must equal the
  stored curves times the recovered sign for rotation and speed, be identical
  for tilt, and differ in wrist lead only where the sign was -1.
* `analyze` (same configuration: 10,000 permutations, seed 20260728, primary
  source `ours`, sensitivity sources face, side and deterministic) into a
  scratch folder. Every output except `phase_clusters.csv` and the hashes in
  `analysis_manifest.json` must be identical to
  `local/runs/cohort_cycle/v1_2/statistics`. If anything else differs, stop
  and replace nothing.
* Then copy the new `features_*` and `phase_clusters.csv` (with the manifest)
  into `local/runs/cohort_cycle/v1_2`, keeping the previous files in the
  paper archive (`archive/paper_before_fig4_bodyside_within_20261217_213039.tar.gz`).

## Reporting

The four curves keep one Holm family. Fig. 4c shows the body-frame rotation
curves with the clusters of `phase_clusters.csv` (metric `theta`,
`p_holm_across_metrics` < 0.05). The paper states the orientation in the
Methods and describes the clusters without a mechanism.

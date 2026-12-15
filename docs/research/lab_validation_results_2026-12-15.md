# Laboratory validation: results (2026-12-15)

Results of the analysis frozen in
[`lab_validation_protocol_2026-12-14.md`](lab_validation_protocol_2026-12-14.md)
on the laboratory recording `lab_20261204_torso_rotation`: five participants,
two consumer cameras placed as in the field recordings (view A frontal, view B
lateral), and a markerless reference triangulated from ten further cameras.
The same pipeline as the paper is applied without retraining: SAM 3D Body per
view, the geometric prior, and the five fold models of the paper.

**Status.** These results are not in the manuscript. The authors have
confirmed that the ethics approval (no. 52) and the informed consent cover
the five laboratory participants. Findings 13 and 14 were added later on
2026-12-15 (deviations log, 18 and 19).

## Findings

Five standard takes, 63 cycles, none excluded, native 59.94 Hz. "Error" is the
mean over participants of each participant's mean absolute error.

1. **The inputs are sound.** No row is missing in any of the twelve view
   recordings. The 10-camera reference projected into the input images lies
   6–12 px (median) from the SAM 3D Body keypoints, at most 25 px, and the
   distance is smallest at a lag of zero frames in every view: the right
   person is detected and both views are paired frame-exactly with the
   reference.

2. **Fusion lowers the per-frame pose error.** PA-MPJPE over the 12 comparison
   joints is 32.6 mm (view A) and 33.8 mm (view B) against 22.0 mm for the
   prior and for the full model, lower than the better single view in all five
   participants. The reference's own joint positions move by 8–23 mm when they
   are re-triangulated per frame, so 22 mm is close to what this reference can
   resolve.

3. **Fusion does not lower the error of the rotation range (ROM).** The error
   is 12.0° (view A), 15.0° (view B), 11.5° (prior) and 11.7° (full model) for
   a reference mean of 77.3°. The full model is better than view A in three of
   five participants (difference 0.3°, 95 % CI −2.5 to 3.2).

4. **Every source underestimates ROM by about 10°, and by a different amount
   in each person.** The full model's bias is −10.6° on average, from +2.7°
   to −24.6° between participants; with five participants the interval of the
   mean bias is −22.7° to +1.5°. Limits of agreement: −31.0° to +9.9°. Within
   a participant the bias varies by 3.3° (SD) from cycle to cycle.

5. **The underestimation comes from the hip line (exploratory).** Seen from a
   single view the shoulder line turns 3–5 % less than in the reference and
   the hip line 5–7 % more; their difference, which is the trunk rotation, is
   10–15° smaller. The participant with the steadiest pelvis (P04) has the
   largest underestimation.

6. **Differences between people are compressed but mostly keep their order
   (post hoc).** The participants' mean ROM from the full model follows their
   reference means with r = 0.92 and a slope of 0.61: a true difference of 10°
   appears as about 6°. Within a participant the cycle-to-cycle changes of ROM
   are followed with r = 0.79. For speed the order between people is kept
   (r = 0.95, slope 1.02) but a person's cycle-to-cycle changes are not
   (r = 0.32).

7. **Speed is underestimated; jerk cannot be assessed with this reference.**
   Speed P95 errors are 25.5, 15.5, 20.0 and 21.4 deg/s (reference 147.8),
   with a bias of −20 deg/s for the full model. Every source's log jerk is
   1.4–1.7 above the reference, and so is a per-frame re-triangulation of the
   reference itself (1.6): the difference is the smoothing of the packaged
   reference, not an error of the sources.

8. **The full model and the prior are indistinguishable.** ROM 11.67° against
   11.47°, pose error 22.0 mm for both, speed error 1.5 deg/s higher for the
   model in all five participants.

9. **No comparison between sources exceeds the reference's own
   camera-dependence.** Re-triangulating the reference from two disjoint
   halves of its cameras changes ROM by 7.5°, speed by 25 deg/s and log jerk
   by 0.30 (100 ms filter). Every difference between the full model and another source is
   smaller, so under the rule fixed in the protocol all nine comparisons are
   reported as "within the reference's noise".

10. **A reference built from the two input views measures agreement, not
    accuracy.** Built with the paper's private recipe, such a reference
    underestimates ROM by 8.7° against the 10-camera reference (68.6° against
    77.3°), and by 9.3° when the calibrated relative pose replaces the
    estimated one, so the cause is the shared 2D keypoints and not the
    estimated camera pose. Scored against it, the laboratory ROM errors are
    2.8°, 7.0°, 2.3° and 2.3° (view A, view B, prior, full model), close to
    the 3.3°, 6.1°, 2.5° and 2.6° of the paper's private data, against
    11.5–15.0° under the independent reference. The apparent gain of the full
    model over view A is 1.6 times larger under the same-source reference
    (3.4 times with the calibrated pose). For log jerk the order of the
    sources is reversed.

11. **The field synchronisation is accurate enough.** On known offsets the
    audio estimate is exact in all 42 cases, the keypoint estimate is off by
    1.7 frames on average (always in the same direction, at most 3), and the
    rule the pipeline applies is within two frames in all cases. A two-frame
    error raises the pose error by up to 2 mm and the ROM error by 0.1°; ten
    frames raise them by 23–24 mm and 1.3–1.5°.

12. **The picture does not depend on the analysis choices checked.** The
    package's own SAM 3D Body results (47 eligible cycles) give ROM errors of
    11.5°, 14.7°, 11.1° and 11.3°. The five fold models differ by at most
    0.24° in a participant's ROM error. Dropping the one cycle in which the
    detector merged several repetitions (P02, 461 frames) changes nothing.
    Decimation and smoothing leave ROM unchanged and change the derivative
    descriptors strongly.

13. **Among the label-free methods the prior and the full model have the
    lowest error, level with the jitter-weighted rule (post hoc).** The rows
    of the paper's main table that need no 3D target were scored on the
    laboratory takes with the settings and weights of the private evaluation
    (deviations log, 18). PA-MPJPE over the 12 comparison joints, mm:

    | Method | Private recordings, same-source reference (paper) | Laboratory, same-source reference | Laboratory, 10-camera reference |
    |---|---|---|---|
    | Single view A | 31.7 | 31.3 | 32.6 |
    | Single view B | 37.6 | 32.7 | 33.8 |
    | Ours (A+A, frozen) | 31.7 | 31.3 | 32.5 |
    | Ours (B+B, frozen) | 37.5 | 32.7 | 33.7 |
    | Ours (A+A, retrained) | 31.7 | 31.3 | 32.5 |
    | Ours (B+B, retrained) | 37.6 | 32.7 | 33.7 |
    | Body-frame average | 27.5 | 23.8 | 27.0 |
    | Kalman-RTS fusion | 27.4 | 24.5 | 26.8 |
    | Jitter-weighted fusion | 26.9 | 23.4 | 22.2 |
    | CanonPose | 28.0 | 44.7 | 44.5 |
    | MetaPose (stage 1) | 43.3 | 46.6 | 49.4 |
    | Optical-axis prior alone | 18.0 | 14.5 | 22.0 |
    | Ours (A+B) | 18.2 | 14.7 | 22.0 |

    Against the 10-camera reference: the same-view controls stay at the
    single-view error (32.5 and 33.7 mm), so the gain needs the second view.
    The prior and the full model (22.0 mm) are 4.9–5.0 mm below the
    body-frame average and Kalman-RTS fusion and 22.5–27.5 mm below CanonPose
    and MetaPose stage 1, in all five participants. The jitter-weighted rule
    is level with them: 22.2 mm, 0.26 mm above the full model (95 % interval
    −2.07 to 2.58), with the lower error in two of five participants.
    CanonPose is far from its private value (44.5 against 28.0 mm) and
    unstable: its five lifters differ by up to 4.6 mm for a participant, and
    P02 is at 58.9 mm. Its lifters saw only the private camera placements;
    the laboratory cameras looked further down (Limits).

14. **A reference built from the two input views favours the prior and the
    full model (post hoc).** Scored against the same-source reference of the
    laboratory takes, the same predictions reproduce the order of the
    private column: 14.5 and 14.7 mm for the prior and the full model, and
    23.4–24.5 mm for the three classical rules, 8.7–9.8 mm above the full
    model in all five participants (private recordings: 8.7–9.3 mm). Against
    the 10-camera reference the prior and the full model are at 22.0 mm, the
    distance to the body-frame average and Kalman-RTS fusion is 5 mm, and
    the distance to the jitter-weighted rule is gone. The same-source
    reference therefore understates the error of the prior and the full
    model by about 7 mm and widens their distance to the classical rules by
    4–8 mm. A plausible reason, not tested here: the reference triangulates
    the 2D keypoints of the same two detections, and the prior also keeps
    each view's image-plane position and replaces its depth. What does not
    depend on the reference: two views are better than one, and CanonPose
    and MetaPose stage 1 are worse than every fusion rule.

## Limits

- Five participants, one standard take each. Statements across participants
  are descriptive; the intervals are wide.
- The reference is markerless. Its ROM depends on the cameras used by
  5–7.5°, which is the resolution of every ROM statement above.
- None of the participants belongs to the older-adult or student cohorts of
  the private data, so a bias that differs between cohorts cannot be
  excluded.
- The frontal camera looked down on the participants by 13–17°, outside the
  range of the private recordings (−10.8° to 3.4°); the lateral camera's
  elevation is outside it in four of five takes. The horizontal angles and
  the angle between the two cameras are inside the private range, except one
  lateral camera by 1.7°.
- P02 take01 was filmed from behind (non-standard) and is reported
  separately: ROM errors 15.0°, 30.6°, 16.1° and 16.4°.

## Reproduction

```bash
# SAM 3D Body on the original frames of both views (GPU, one job per take)
qsub -v SUBJECT=9001 pegasus/benchmark_lab_sam3d_qsub.sh   # 9001-9005, 9102
# everything else (CPU, about 35 minutes)
bash pegasus/benchmark_lab_analysis.sh
```

- Output: `local/runs/lab_validation/` (`results/tables.md`, one
  `summary.json` and the per-cycle CSV files per analysis; log in
  `joblogs/analysis_20261215_0927.log`).
- The comparators (`analysis comparators`, the last step of the script, about
  30 minutes on the CPU; logs `joblogs/comparators*_20261215.log`) need the
  CanonPose lifters of the private folds
  (`local/runs/external_published/canonpose/gymnastics`), the released
  VideoPose3D checkpoint and the MetaPose TensorFlow environment; the
  same-view rows need `fusion.analysis.same_view` and its retrained models.
  The scoring loop reproduces the stored private per-participant errors of
  the three classical rules exactly (three participants of fold 1).
- Checkpoints: the five `last.ckpt` of
  `local/runs/cycle_aware/gymnastics_v1_1_equal_reliability_5fold_seed0`,
  SHA-256 as in the paper's run manifest
  (`predictions/field/provenance.json`).
- The code path reproduces the paper's per-cycle private descriptors to
  2.2e-4 (three test participants of fold 1), re-checked on the working tree
  the analysis ran on. That tree carried uncommitted changes of an unrelated
  analysis (same-view controls) that leave the default data path unchanged.
- Deviations from the frozen protocol: section 11 of the protocol.

## Figures

![Descriptor errors and biases per participant](../figures/lab_validation_descriptor_errors.png)

![Bland-Altman plots of the rotation range](../figures/lab_validation_bland_altman_rom.png)

## Tables

Generated by `python -m fusion benchmark-lab report`. View A = frontal,
view B = lateral, prior = geometric fusion without the network's residual.

#### Cycles

| Id | Take | Rows | Detected | Before onset | Analysed | Length (frames) | Eligible (native) | Excluded |
|---|---|---|---|---|---|---|---|---|
| 9001 | P01 | 2483 | 10 | 0 | 10 | 143-149 | 10 | none |
| 9002 | P02 | 3466 | 13 | 0 | 13 | 135-461 | 13 | none |
| 9003 | P03 | 3298 | 13 | 0 | 13 | 158-176 | 13 | none |
| 9004 | P04 | 2728 | 13 | 0 | 13 | 122-142 | 13 | none |
| 9005 | P05 | 2740 | 14 | 0 | 14 | 115-133 | 14 | none |
| 9102 | P02 take01 | 2927 | 12 | 0 | 12 | 136-166 | 12 | none |

#### Input check

Distance in the upright input image between the projected 10-camera reference and the SAM3D 2D keypoints (median over the 12 comparison joints, per row):

| Take | View | Rows | Rows without input | Median (px) | P95 (px) | Max (px) | Rows over 100 px | Of which in analysed cycles | Arm joints at lag -2 / -1 / 0 / +1 / +2 rows (px) | Best lag |
|---|---|---|---|---|---|---|---|---|---|---|
| P01 | View A | 2483 | 0 | 7.1 | 10.0 | 11.3 | 0 | 0 / 1460 | 24.9 / 13.2 / 6.0 / 13.6 / 25.0 | 0 |
| P01 | View B | 2483 | 0 | 9.9 | 14.2 | 18.9 | 0 | 0 / 1460 | 22.5 / 12.4 / 6.2 / 13.1 / 23.4 | 0 |
| P02 | View A | 3466 | 0 | 8.4 | 12.9 | 18.5 | 0 | 0 / 2210 | 25.7 / 15.4 / 9.4 / 15.7 / 26.2 | 0 |
| P02 | View B | 3466 | 0 | 10.7 | 16.2 | 22.0 | 0 | 0 / 2210 | 26.3 / 16.2 / 9.4 / 16.1 / 27.0 | 0 |
| P03 | View A | 3298 | 0 | 7.3 | 10.6 | 15.6 | 0 | 0 / 2163 | 19.1 / 11.5 / 6.0 / 10.8 / 19.2 | 0 |
| P03 | View B | 3298 | 0 | 9.4 | 14.1 | 20.9 | 0 | 0 / 2163 | 20.5 / 12.1 / 6.3 / 11.5 / 20.4 | 0 |
| P04 | View A | 2728 | 0 | 5.6 | 7.4 | 9.6 | 0 | 0 / 1716 | 24.6 / 14.6 / 5.9 / 13.4 / 23.9 | 0 |
| P04 | View B | 2728 | 0 | 7.3 | 12.4 | 16.3 | 0 | 0 / 1716 | 22.0 / 13.0 / 6.2 / 12.1 / 21.4 | 0 |
| P05 | View A | 2740 | 0 | 7.1 | 16.1 | 17.7 | 0 | 0 / 1716 | 23.9 / 14.3 / 6.8 / 13.0 / 23.3 | 0 |
| P05 | View B | 2740 | 0 | 11.5 | 23.1 | 24.4 | 0 | 0 / 1716 | 25.4 / 15.2 / 7.6 / 14.3 / 24.2 | 0 |
| P02 take01 | View A | 2927 | 0 | 9.5 | 19.7 | 23.8 | 0 | 0 / 1835 | 24.5 / 14.0 / 7.9 / 12.6 / 24.0 | 0 |
| P02 take01 | View B | 2927 | 0 | 11.4 | 16.2 | 23.0 | 0 | 0 / 1835 | 26.1 / 15.9 / 9.3 / 14.7 / 25.7 | 0 |

#### A. Descriptor errors, five standard takes, field inputs, native protocol

| Descriptor | Source | Abs. error (mean of participants) | Participant range | Bias (mean of participants) | Reference (mean of participants) |
|---|---|---|---|---|---|
| ROM (deg) | View A | 12.00 | 5.27 to 26.66 | -9.89 | 77.29 |
| ROM (deg) | View B | 14.98 | 4.16 to 29.58 | -14.98 | 77.29 |
| ROM (deg) | Prior | 11.47 | 2.82 to 24.58 | -10.43 | 77.29 |
| ROM (deg) | Full model | 11.67 | 2.89 to 24.56 | -10.56 | 77.29 |
| Speed P95 (deg/s) | View A | 25.5 | 18.5 to 29.7 | -25.3 | 147.8 |
| Speed P95 (deg/s) | View B | 15.5 | 10.6 to 21.2 | -6.6 | 147.8 |
| Speed P95 (deg/s) | Prior | 20.0 | 14.0 to 28.2 | -17.0 | 147.8 |
| Speed P95 (deg/s) | Full model | 21.4 | 14.9 to 29.3 | -19.9 | 147.8 |
| Log jerk | View A | 1.400 | 0.819 to 1.811 | 1.400 | 8.270 |
| Log jerk | View B | 1.662 | 1.240 to 2.075 | 1.662 | 8.270 |
| Log jerk | Prior | 1.474 | 0.960 to 1.830 | 1.474 | 8.270 |
| Log jerk | Full model | 1.434 | 0.932 to 1.785 | 1.434 | 8.270 |

#### A. Absolute error per participant

| Descriptor | Source | P01 | P02 | P03 | P04 | P05 |
|---|---|---|---|---|---|---|
| ROM (deg) | View A | 9.65 | 9.26 | 5.27 | 26.66 | 9.16 |
| ROM (deg) | View B | 8.99 | 29.58 | 4.16 | 21.88 | 10.30 |
| ROM (deg) | Prior | 9.68 | 11.66 | 2.82 | 24.58 | 8.62 |
| ROM (deg) | Full model | 10.11 | 12.53 | 2.89 | 24.56 | 8.28 |
| Speed P95 (deg/s) | View A | 29.7 | 25.2 | 18.5 | 28.3 | 26.0 |
| Speed P95 (deg/s) | View B | 21.2 | 19.7 | 10.6 | 15.5 | 10.7 |
| Speed P95 (deg/s) | Prior | 24.8 | 14.3 | 14.0 | 18.4 | 28.2 |
| Speed P95 (deg/s) | Full model | 26.8 | 15.9 | 14.9 | 20.3 | 29.3 |
| Log jerk | View A | 1.588 | 1.507 | 0.819 | 1.811 | 1.274 |
| Log jerk | View B | 1.573 | 2.075 | 1.240 | 1.923 | 1.499 |
| Log jerk | Prior | 1.552 | 1.704 | 0.960 | 1.830 | 1.323 |
| Log jerk | Full model | 1.520 | 1.657 | 0.932 | 1.785 | 1.278 |

#### A. Bias per participant

| Descriptor | Source | P01 | P02 | P03 | P04 | P05 |
|---|---|---|---|---|---|---|
| ROM (deg) | View A | -9.65 | -9.26 | 5.27 | -26.66 | -9.16 |
| ROM (deg) | View B | -8.99 | -29.58 | -4.16 | -21.88 | -10.30 |
| ROM (deg) | Prior | -9.68 | -11.66 | 2.39 | -24.58 | -8.62 |
| ROM (deg) | Full model | -10.11 | -12.53 | 2.65 | -24.56 | -8.28 |
| Speed P95 (deg/s) | View A | -29.7 | -24.1 | -18.5 | -28.3 | -26.0 |
| Speed P95 (deg/s) | View B | -17.4 | -16.2 | -4.9 | 10.6 | -5.1 |
| Speed P95 (deg/s) | Prior | -21.5 | -4.2 | -13.2 | -18.1 | -28.2 |
| Speed P95 (deg/s) | Full model | -25.6 | -9.7 | -14.3 | -20.3 | -29.3 |
| Log jerk | View A | 1.588 | 1.507 | 0.819 | 1.811 | 1.274 |
| Log jerk | View B | 1.573 | 2.075 | 1.240 | 1.923 | 1.499 |
| Log jerk | Prior | 1.552 | 1.704 | 0.960 | 1.830 | 1.323 |
| Log jerk | Full model | 1.520 | 1.657 | 0.932 | 1.785 | 1.278 |

#### A. Full model against each other source

| Descriptor | Compared with | Participants with lower model error | Other - model (participant mean) | Mixed model estimate [95% CI, t] | Wald interval (normal) | Wording before the noise rule | Below the split-half difference, ungated (value) | Below the split-half difference, gated (value) | Reported as (noise rule, ungated floor) |
|---|---|---|---|---|---|---|---|---|---|
| ROM (deg) | View A | 3/5 | 0.33 | 0.33 [-2.53, 3.19] | [-1.69, 2.35] | no lower error was observed | yes (7.53) | yes (15.05) | within the reference's noise |
| ROM (deg) | View B | 3/5 | 3.31 | 3.31 [-6.51, 13.13] | [-3.62, 10.24] | no lower error was observed | yes (7.53) | yes (15.05) | within the reference's noise |
| ROM (deg) | Prior | 2/5 | -0.20 | -0.20 [-0.78, 0.38] | [-0.61, 0.21] | no lower error was observed | yes (7.53) | yes (15.05) | within the reference's noise |
| Speed P95 (deg/s) | View A | 4/5 | 4.1 | 4.1 [-2.3, 10.4] | [-0.4, 8.6] | mixed | yes (24.8) | yes (123.2) | within the reference's noise |
| Speed P95 (deg/s) | View B | 1/5 | -5.9 | -5.9 [-16.1, 4.2] | [-13.1, 1.2] | no lower error was observed | yes (24.8) | yes (123.2) | within the reference's noise |
| Speed P95 (deg/s) | Prior | 0/5 | -1.5 | -1.5 [-2.6, -0.3] | [-2.3, -0.7] | no lower error was observed (the model's error was higher; interval excludes zero) | yes (24.8) | yes (123.2) | within the reference's noise |
| Log jerk | View A | 2/5 | -0.034 | -0.035 [-0.150, 0.080] | [-0.116, 0.046] | no lower error was observed | yes (0.296) | yes (0.317) | within the reference's noise |
| Log jerk | View B | 5/5 | 0.228 | 0.228 [0.052, 0.404] | [0.104, 0.352] | lower error than this source in this sample | yes (0.296) | yes (0.317) | within the reference's noise |
| Log jerk | Prior | 5/5 | 0.039 | 0.039 [0.028, 0.050] | [0.032, 0.047] | lower error than this source in this sample | yes (0.296) | yes (0.317) | within the reference's noise |

#### A. Agreement with the reference (repeated-measures Bland-Altman)

| Descriptor | Source | Cycles | Bias (all cycles) | 95% limits of agreement | Within-participant SD | Between-participant SD |
|---|---|---|---|---|---|---|
| ROM (deg) | View A | 63 | -9.89 | -33.44 to 13.65 | 3.59 | 11.46 |
| ROM (deg) | View B | 63 | -15.19 | -36.90 to 6.51 | 3.57 | 10.48 |
| ROM (deg) | Prior | 63 | -10.44 | -30.64 to 9.76 | 3.38 | 9.74 |
| ROM (deg) | Full model | 63 | -10.55 | -30.96 to 9.86 | 3.32 | 9.87 |
| Speed P95 (deg/s) | View A | 63 | -25.1 | -49.0 to -1.2 | 11.9 | 2.7 |
| Speed P95 (deg/s) | View B | 63 | -6.1 | -41.3 to 29.2 | 14.7 | 10.3 |
| Speed P95 (deg/s) | Prior | 63 | -17.0 | -48.0 to 14.0 | 13.4 | 8.4 |
| Speed P95 (deg/s) | Full model | 63 | -19.7 | -49.4 to 9.9 | 13.3 | 7.2 |
| Log jerk | View A | 63 | 1.389 | 0.597 to 2.181 | 0.139 | 0.379 |
| Log jerk | View B | 63 | 1.664 | 0.940 to 2.387 | 0.145 | 0.339 |
| Log jerk | Prior | 63 | 1.467 | 0.734 to 2.201 | 0.139 | 0.348 |
| Log jerk | Full model | 63 | 1.428 | 0.705 to 2.151 | 0.140 | 0.341 |

#### A. Between-fold spread

| Descriptor | Source | Largest between-fold SD of a participant's error | Mean between-fold SD |
|---|---|---|---|
| ROM (deg) | Prior | 0.000 | 0.000 |
| ROM (deg) | Full model | 0.235 | 0.129 |
| Speed P95 (deg/s) | Prior | 0.00 | 0.00 |
| Speed P95 (deg/s) | Full model | 0.87 | 0.45 |
| Log jerk | Prior | 0.0000 | 0.0000 |
| Log jerk | Full model | 0.0084 | 0.0058 |

#### A. Per-frame Procrustes error

| Joints | Source | PA-MPJPE (mm, mean of participants) | P01 | P02 | P03 | P04 | P05 | Between-fold SD |
|---|---|---|---|---|---|---|---|---|
| 12 comparison joints | View A | 32.6 | 29.7 | 36.2 | 32.0 | 30.1 | 35.1 | 0.00 |
| 12 comparison joints | View B | 33.8 | 26.7 | 36.2 | 34.1 | 31.7 | 40.3 | 0.00 |
| 12 comparison joints | Prior | 22.0 | 19.6 | 23.4 | 20.6 | 20.1 | 26.5 | 0.00 |
| 12 comparison joints | Full model | 22.0 | 19.5 | 23.2 | 20.6 | 20.1 | 26.5 | 0.04 |
| 20 major joints | View A | 31.4 | 30.1 | 35.9 | 31.0 | 27.7 | 32.6 | 0.00 |
| 20 major joints | View B | 35.3 | 31.4 | 38.9 | 35.9 | 31.3 | 38.9 | 0.00 |
| 20 major joints | Prior | 23.7 | 23.4 | 25.7 | 22.3 | 20.2 | 26.8 | 0.00 |
| 20 major joints | Full model | 23.7 | 23.3 | 25.6 | 22.4 | 20.2 | 26.9 | 0.03 |

#### Sensitivity: measurement protocol

| Measurement | Descriptor | Cycles | View A | View B | Prior | Full model | Reference (mean of participants) |
|---|---|---|---|---|---|---|---|
| native (primary) | ROM (deg) | 63 | 12.00 | 14.98 | 11.47 | 11.67 | 77.29 |
| native (primary) | Speed P95 (deg/s) | 63 | 25.5 | 15.5 | 20.0 | 21.4 | 147.8 |
| native (primary) | Log jerk | 63 | 1.400 | 1.662 | 1.474 | 1.434 | 8.270 |
| every second frame | ROM (deg) | 63 | 11.97 | 14.90 | 11.40 | 11.62 | 76.98 |
| every second frame | Speed P95 (deg/s) | 63 | 36.1 | 22.2 | 31.0 | 32.7 | 142.9 |
| every second frame | Log jerk | 63 | 0.340 | 0.473 | 0.358 | 0.326 | 7.742 |
| 100 ms Savitzky-Golay | ROM (deg) | 63 | 12.01 | 15.09 | 11.47 | 11.69 | 77.29 |
| 100 ms Savitzky-Golay | Speed P95 (deg/s) | 63 | 36.6 | 21.3 | 30.9 | 33.3 | 146.8 |
| 100 ms Savitzky-Golay | Log jerk | 63 | 0.731 | 0.984 | 0.783 | 0.729 | 8.182 |

#### Sensitivity: input variant and non-standard take

| Analysis | Descriptor | Cycles / takes | View A error | View B error | Prior error | Full model error | View A bias | Full model bias |
|---|---|---|---|---|---|---|---|---|
| Field inputs, standard takes (primary) | ROM (deg) | 63 / 5 | 12.00 | 14.98 | 11.47 | 11.67 | -9.89 | -10.56 |
| Field inputs, standard takes (primary) | Speed P95 (deg/s) | 63 / 5 | 25.5 | 15.5 | 20.0 | 21.4 | -25.3 | -19.9 |
| Field inputs, standard takes (primary) | Log jerk | 63 / 5 | 1.400 | 1.662 | 1.474 | 1.434 | 1.400 | 1.434 |
| Packaged SAM3D inputs, standard takes | ROM (deg) | 47 / 5 | 11.54 | 14.66 | 11.08 | 11.32 | -9.64 | -10.29 |
| Packaged SAM3D inputs, standard takes | Speed P95 (deg/s) | 47 / 5 | 26.1 | 14.4 | 19.9 | 22.4 | -26.1 | -22.4 |
| Packaged SAM3D inputs, standard takes | Log jerk | 47 / 5 | 1.373 | 1.590 | 1.454 | 1.420 | 1.373 | 1.420 |
| Field inputs, P02 take01 (non-standard) | ROM (deg) | 12 / 1 | 15.04 | 30.59 | 16.05 | 16.42 | -15.04 | -16.42 |
| Field inputs, P02 take01 (non-standard) | Speed P95 (deg/s) | 12 / 1 | 17.1 | 35.9 | 23.1 | 24.3 | -13.0 | -19.9 |
| Field inputs, P02 take01 (non-standard) | Log jerk | 12 / 1 | 1.859 | 1.825 | 1.789 | 1.759 | 1.859 | 1.759 |
| Post hoc: field inputs without cycles longer than 1.5 x the take's median (P02 cycle 11 (461 frames)) | ROM (deg) | 62 / 5 | 12.01 | 14.95 | 11.49 | 11.67 | -9.91 | -10.56 |
| Post hoc: field inputs without cycles longer than 1.5 x the take's median (P02 cycle 11 (461 frames)) | Speed P95 (deg/s) | 62 / 5 | 25.7 | 15.5 | 20.2 | 21.7 | -25.4 | -20.0 |
| Post hoc: field inputs without cycles longer than 1.5 x the take's median (P02 cycle 11 (461 frames)) | Log jerk | 62 / 5 | 1.400 | 1.662 | 1.473 | 1.432 | 1.400 | 1.432 |

#### B. Same-source reference

Estimated relative pose of the two input cameras against the calibration:

| Take | Frame pairs | Inlier ratio | Held-out reprojection (px) | View angle, estimated (deg) | View angle, calibrated (deg) | Rotation error (deg) | Baseline, estimated (m) | Baseline, calibrated (m) | Translation direction error (deg) |
|---|---|---|---|---|---|---|---|---|---|
| P01 | 120 | 0.19 | 8.1 | 91.4 | 94.3 | 2.9 | 3.22 | 3.18 | 1.9 |
| P02 | 120 | 0.14 | 7.9 | 97.7 | 94.3 | 4.6 | 3.20 | 3.18 | 2.2 |
| P03 | 120 | 0.17 | 9.4 | 86.4 | 94.3 | 7.9 | 3.08 | 3.18 | 4.9 |
| P04 | 120 | 0.17 | 8.9 | 95.8 | 94.3 | 1.6 | 3.28 | 3.18 | 0.5 |
| P05 | 120 | 0.18 | 9.4 | 84.9 | 94.3 | 9.4 | 3.23 | 3.18 | 5.7 |
| P02 take01 | 120 | 0.16 | 7.1 | 75.8 | 94.3 | 19.0 | 3.00 | 3.18 | 10.9 |

Descriptors of the same-source references against the 10-camera reference (five standard takes, native protocol):

| Reference | Descriptor | Cycles | Abs. difference (mean of participants) | Signed difference | Its mean | 10-camera mean |
|---|---|---|---|---|---|---|
| Same-source, estimated relative pose (private recipe) | ROM (deg) | 63 | 10.61 | -8.65 | 68.63 | 77.29 |
| Same-source, estimated relative pose (private recipe) | Speed P95 (deg/s) | 63 | 13.4 | -1.3 | 146.5 | 147.8 |
| Same-source, estimated relative pose (private recipe) | Log jerk | 63 | 1.621 | 1.621 | 9.890 | 8.270 |
| Same-source, calibrated relative pose | ROM (deg) | 63 | 10.83 | -9.31 | 67.97 | 77.29 |
| Same-source, calibrated relative pose | Speed P95 (deg/s) | 63 | 13.0 | -1.5 | 146.3 | 147.8 |
| Same-source, calibrated relative pose | Log jerk | 63 | 1.638 | 1.638 | 9.907 | 8.270 |

Errors of the four sources under each reference (mean of participants, native protocol). The gain is the single view's error minus the full model's; the ratio divides the gain under a same-source reference by the gain under the 10-camera reference (unstable when the latter is near zero):

| Descriptor | Scored against | Cycles | View A | View B | Prior | Full model | Gain over view A | Gain over view B | Ratio, view A | Ratio, view B | Order (lowest error first) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ROM (deg) | 10-camera reference | 63 | 12.00 | 14.98 | 11.47 | 11.67 | 0.33 | 3.31 | 1 (definition) | 1 (definition) | Prior < Full model < View A < View B |
| ROM (deg) | same-source, estimated | 63 | 2.83 | 7.03 | 2.33 | 2.32 | 0.51 | 4.71 | 1.57 | 1.42 | Full model < Prior < View A < View B |
| ROM (deg) | same-source, calibrated | 63 | 2.74 | 6.51 | 1.73 | 1.65 | 1.09 | 4.87 | 3.35 | 1.47 | Full model < Prior < View A < View B |
| Speed P95 (deg/s) | 10-camera reference | 63 | 25.5 | 15.5 | 20.0 | 21.4 | 4.1 | -5.9 | 1 (definition) | 1 (definition) | View B < Prior < Full model < View A |
| Speed P95 (deg/s) | same-source, estimated | 63 | 24.0 | 15.1 | 15.8 | 18.6 | 5.5 | -3.5 | 1.33 | 0.58 | View B < Prior < Full model < View A |
| Speed P95 (deg/s) | same-source, calibrated | 63 | 23.9 | 15.0 | 15.6 | 18.5 | 5.4 | -3.6 | 1.33 | 0.60 | View B < Prior < Full model < View A |
| Log jerk | 10-camera reference | 63 | 1.400 | 1.662 | 1.474 | 1.434 | -0.034 | 0.228 | 1 (definition) | 1 (definition) | View A < Full model < Prior < View B |
| Log jerk | same-source, estimated | 63 | 0.229 | 0.137 | 0.148 | 0.186 | 0.043 | -0.050 | -1.24 | -0.22 | View B < Prior < Full model < View A |
| Log jerk | same-source, calibrated | 63 | 0.240 | 0.126 | 0.164 | 0.203 | 0.036 | -0.077 | -1.05 | -0.34 | View B < Prior < Full model < View A |

#### C. Synchronisation

Offset estimation on known offsets (6 takes x 7 offsets; errors in frames at 59.94 fps):

| Estimator | Estimates | Mean signed error | Mean abs. error | Median abs. error | Max abs. error | Within 1 frame (%) | Within 2 frames (%) |
|---|---|---|---|---|---|---|---|
| Keypoint DTW | 42 | -1.69 | 1.69 | 2.0 | 3 | 40 | 83 |
| Audio envelope cross-correlation | 42 | 0.00 | 0.00 | 0.0 | 0 | 100 | 100 |
| Chosen by the pipeline's rule | 42 | -0.81 | 0.81 | 1.0 | 2 | 88 | 100 |

Source chosen by the rule: {'kpt_audio_avg': 42}.

Per take: error of keypoint DTW / audio / chosen (frames) at each true offset:

| Take | -90 | -45 | -12 | +0 | +12 | +45 | +90 | Mean audio confidence |
|---|---|---|---|---|---|---|---|---|
| P01 | +0 / +0 / +0 | +0 / +0 / +0 | -2 / +0 / -1 | -2 / +0 / -1 | -2 / +0 / -1 | -2 / +0 / -1 | -2 / +0 / -1 | 0.71 |
| P02 | +0 / +0 / +0 | -2 / +0 / -1 | -2 / +0 / -1 | -2 / +0 / -1 | -2 / +0 / -1 | -2 / +0 / -1 | -2 / +0 / -1 | 0.84 |
| P03 | -2 / +0 / -1 | -3 / +0 / -1 | -3 / +0 / -2 | -3 / +0 / -2 | -3 / +0 / -2 | -3 / +0 / -1 | -3 / +0 / -2 | 0.94 |
| P04 | -1 / +0 / +0 | -1 / +0 / -1 | -1 / +0 / +0 | -1 / +0 / +0 | -1 / +0 / +0 | -1 / +0 / -1 | -1 / +0 / +0 | 0.80 |
| P05 | -2 / +0 / -1 | -2 / +0 / -1 | -3 / +0 / -2 | -2 / +0 / -1 | -2 / +0 / -1 | -2 / +0 / -1 | -2 / +0 / -1 | 0.89 |
| P02 take01 | -1 / +0 / +0 | -1 / +0 / -1 | -1 / +0 / +0 | -1 / +0 / +0 | -1 / +0 / +0 | -1 / +0 / -1 | -1 / +0 / +0 | 0.90 |

Sensitivity to a synchronisation error (side view shifted by the given number of frames; five standard takes, mean of participants):

| Shift (frames) | Cycles | ROM error, prior | ROM error, model | Speed error, prior | Speed error, model | Jerk error, prior | Jerk error, model | PA-MPJPE 12 joints, prior (mm) | PA-MPJPE 12 joints, model (mm) |
|---|---|---|---|---|---|---|---|---|---|
| -10 | 63 | 12.96 | 13.16 | 13.6 | 14.3 | 1.497 | 1.455 | 46.6 | 46.1 |
| -5 | 63 | 11.90 | 12.10 | 16.6 | 17.6 | 1.474 | 1.435 | 31.0 | 30.8 |
| -2 | 63 | 11.57 | 11.78 | 19.8 | 21.2 | 1.470 | 1.429 | 24.0 | 23.9 |
| -1 | 63 | 11.50 | 11.71 | 18.9 | 20.3 | 1.477 | 1.437 | 22.6 | 22.5 |
| +0 | 63 | 11.47 | 11.67 | 20.0 | 21.4 | 1.474 | 1.434 | 22.0 | 22.0 |
| +1 | 63 | 11.45 | 11.67 | 19.1 | 21.6 | 1.458 | 1.420 | 22.4 | 22.3 |
| +2 | 63 | 11.48 | 11.70 | 19.3 | 21.6 | 1.458 | 1.418 | 23.6 | 23.4 |
| +5 | 63 | 11.75 | 11.99 | 17.4 | 19.5 | 1.472 | 1.433 | 30.3 | 30.0 |
| +10 | 63 | 12.74 | 13.00 | 14.2 | 15.8 | 1.498 | 1.456 | 45.4 | 44.8 |

#### D. Dependence of the reference's descriptors on the cameras used

Ungated (every detection with score >= 0.35). Trunk joint positions, median distance in mm (all ten cameras re-triangulated against the packaged reference / half A against half B):

| Take | Left shoulder | Right shoulder | Left hip | Right hip |
|---|---|---|---|---|
| P01 | 9.2 / 28.1 | 8.8 / 33.1 | 13.3 / 35.6 | 16.1 / 45.9 |
| P02 | 10.6 / 30.3 | 8.9 / 28.7 | 16.3 / 51.9 | 17.9 / 64.4 |
| P03 | 11.0 / 29.5 | 8.0 / 37.1 | 19.7 / 46.3 | 16.0 / 59.3 |
| P04 | 9.1 / 32.2 | 8.4 / 34.4 | 20.7 / 48.4 | 20.9 / 60.8 |
| P05 | 8.1 / 31.6 | 7.7 / 34.9 | 16.5 / 45.4 | 18.2 / 57.7 |
| P02 take01 | 10.7 / 31.7 | 10.0 / 25.9 | 22.9 / 58.5 | 15.0 / 43.9 |

Ungated (every detection with score >= 0.35). Descriptor differences, mean of participants: absolute (signed); then the two participant-mean values being compared:

| Comparison | Measurement | Cycles | ROM (deg) | Speed P95 (deg/s) | Log jerk | ROM means | Speed means | Jerk means |
|---|---|---|---|---|---|---|---|---|
| All ten cameras (per frame) against the packaged reference | native (primary) | 63 | 5.39 (-3.86) | 21.1 (10.6) | 1.608 (1.608) | 73.43 / 77.29 | 158.4 / 147.8 | 9.878 / 8.270 |
| All ten cameras (per frame) against the packaged reference | every second frame | 63 | 5.30 (-3.74) | 19.8 (-7.2) | 0.456 (0.443) | 73.23 / 76.98 | 135.7 / 142.9 | 8.184 / 7.742 |
| All ten cameras (per frame) against the packaged reference | 100 ms Savitzky-Golay | 63 | 5.38 (-3.86) | 20.5 (-4.5) | 0.983 (0.983) | 73.43 / 77.29 | 142.3 / 146.8 | 9.165 / 8.182 |
| Half A against half B | native (primary) | 63 | 7.52 (-3.12) | 32.3 (0.2) | 0.257 (0.020) | 72.98 / 76.09 | 213.0 / 212.8 | 10.240 / 10.220 |
| Half A against half B | every second frame | 63 | 7.59 (-3.16) | 23.6 (-2.7) | 0.285 (0.137) | 72.68 / 75.84 | 170.7 / 173.4 | 8.629 / 8.492 |
| Half A against half B | 100 ms Savitzky-Golay | 63 | 7.53 (-3.05) | 24.8 (0.0) | 0.296 (0.097) | 72.99 / 76.04 | 184.3 / 184.2 | 9.579 / 9.482 |

Gated (pairwise consensus, 20 px). Trunk joint positions, median distance in mm (all ten cameras re-triangulated against the packaged reference / half A against half B):

| Take | Left shoulder | Right shoulder | Left hip | Right hip |
|---|---|---|---|---|
| P01 | 9.7 / 42.8 | 9.4 / 40.4 | 12.5 / 49.0 | 11.4 / 55.0 |
| P02 | 11.5 / 40.1 | 10.2 / 44.8 | 14.4 / 63.7 | 20.2 / 69.0 |
| P03 | 8.0 / 38.8 | 8.8 / 33.6 | 11.5 / 58.4 | 12.7 / 54.9 |
| P04 | 9.3 / 38.3 | 8.9 / 34.1 | 11.6 / 59.5 | 8.6 / 67.9 |
| P05 | 8.2 / 30.4 | 10.2 / 34.1 | 9.0 / 42.6 | 12.1 / 49.1 |
| P02 take01 | 11.0 / 41.3 | 10.1 / 40.9 | 14.1 / 56.5 | 16.0 / 61.0 |

Gated (pairwise consensus, 20 px). Descriptor differences, mean of participants: absolute (signed); then the two participant-mean values being compared:

| Comparison | Measurement | Cycles | ROM (deg) | Speed P95 (deg/s) | Log jerk | ROM means | Speed means | Jerk means |
|---|---|---|---|---|---|---|---|---|
| All ten cameras (per frame) against the packaged reference | native (primary) | 63 | 4.94 (3.18) | 417.9 (417.9) | 3.356 (3.356) | 80.46 / 77.29 | 565.7 / 147.8 | 11.626 / 8.270 |
| All ten cameras (per frame) against the packaged reference | every second frame | 63 | 4.99 (2.93) | 194.3 (194.3) | 1.998 (1.998) | 79.91 / 76.98 | 337.2 / 142.9 | 9.740 / 7.742 |
| All ten cameras (per frame) against the packaged reference | 100 ms Savitzky-Golay | 63 | 4.55 (2.18) | 217.9 (217.9) | 2.649 (2.649) | 79.46 / 77.29 | 364.8 / 146.8 | 10.830 / 8.182 |
| Half A against half B | native (primary) | 63 | 13.97 (-10.70) | 177.5 (-115.4) | 0.275 (-0.027) | 85.28 / 95.98 | 652.3 / 767.7 | 11.649 / 11.676 |
| Half A against half B | every second frame | 63 | 14.39 (-11.04) | 110.1 (-68.1) | 0.310 (-0.059) | 84.38 / 95.42 | 399.4 / 467.5 | 9.740 / 9.800 |
| Half A against half B | 100 ms Savitzky-Golay | 63 | 15.05 (-10.81) | 123.2 (-75.5) | 0.317 (-0.054) | 84.14 / 94.95 | 434.1 / 509.6 | 10.825 / 10.879 |

#### Camera geometry

| Quantity (deg, body frame) | Private, median [5th, 95th] (n = 137) | Private range | P01 | P02 | P03 | P04 | P05 | P02 take01 |
|---|---|---|---|---|---|---|---|---|
| View A: horizontal angle to the antero-posterior axis, folded to 0-90 | 2.6 [0.3, 7.5] | 0.0 to 14.1 | 2.1 | 4.3 | 0.8 | 2.9 | 6.6 | 1.4 |
| View A: elevation | -5.0 [-8.6, -0.1] | -10.8 to 3.4 | -13.0 | -12.9 | -16.3 | -14.2 | -16.5 | -15.6 |
| View B: horizontal angle to the antero-posterior axis, folded to 0-90 | 86.6 [80.6, 89.6] | 78.2 to 89.9 | 84.1 | 80.7 | 88.2 | 81.9 | 76.5 | 84.8 |
| View B: elevation | -3.1 [-4.8, -0.6] | -7.3 to 0.3 | -8.5 | -8.3 | -9.0 | -5.8 | -8.6 | -9.3 |
| Angle between the two optical axes | 90.7 [86.4, 95.2] | 82.9 to 101.4 | 91.7 | 93.0 | 90.0 | 93.6 | 94.1 | 91.1 |
| View A: unfolded azimuth (0 = seen from the front, 180 = from behind) | see range | -14.1 to 12.2 | -2.1 | -4.3 | 0.8 | -2.9 | -6.6 | 178.6 |
| View B: unfolded azimuth (sign = side of the body) | 94 of 137 positive | n/a | -95.9 | -99.3 | -91.8 | -98.1 | -103.5 | 84.8 |

#### Post hoc: per-frame pose error of the label-free comparators

| Method | PA-MPJPE (mm, mean of participants) | SD of participants | P01 | P02 | P03 | P04 | P05 | Method minus full model (mm, 95 % t interval) | Participants with lower model error | Models | Largest between-model SD | P02 take01 (non-standard) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Single view A | 32.6 | 3.0 | 29.7 | 36.2 | 32.0 | 30.1 | 35.1 | 10.66 [8.58, 12.74] | 5/5 | 1 | 0.00 | 31.0 |
| Single view B | 33.8 | 5.1 | 26.7 | 36.2 | 34.1 | 31.7 | 40.3 | 11.85 [8.45, 15.24] | 5/5 | 1 | 0.00 | 37.9 |
| Ours (A+A, frozen) | 32.5 | 2.9 | 29.4 | 36.1 | 31.9 | 30.0 | 34.9 | 10.50 [8.36, 12.64] | 5/5 | 5 | 0.11 | 30.8 |
| Ours (B+B, frozen) | 33.7 | 5.1 | 26.5 | 36.1 | 34.0 | 31.6 | 40.2 | 11.72 [8.31, 15.12] | 5/5 | 5 | 0.12 | 37.8 |
| Ours (A+A, retrained) | 32.5 | 3.0 | 29.5 | 36.1 | 32.0 | 30.0 | 35.1 | 10.56 [8.49, 12.64] | 5/5 | 5 | 0.08 | 30.8 |
| Ours (B+B, retrained) | 33.7 | 5.1 | 26.6 | 36.1 | 34.0 | 31.6 | 40.3 | 11.78 [8.36, 15.21] | 5/5 | 5 | 0.04 | 37.9 |
| Body-frame average | 27.0 | 3.8 | 22.6 | 28.9 | 27.0 | 24.3 | 32.2 | 5.03 [3.34, 6.73] | 5/5 | 1 | 0.00 | 28.1 |
| Kalman-RTS fusion | 26.8 | 3.3 | 23.6 | 28.4 | 26.7 | 23.8 | 31.6 | 4.86 [3.70, 6.02] | 5/5 | 1 | 0.00 | 27.5 |
| Jitter-weighted fusion | 22.2 | 3.9 | 17.1 | 25.3 | 22.6 | 19.5 | 26.6 | 0.26 [-2.07, 2.58] | 3/5 | 1 | 0.00 | 24.7 |
| CanonPose | 44.5 | 8.5 | 37.8 | 58.9 | 41.5 | 39.3 | 44.8 | 22.51 [13.23, 31.79] | 5/5 | 5 | 4.61 | 78.9 |
| MetaPose (stage 1) | 49.4 | 5.2 | 52.4 | 57.1 | 47.1 | 45.8 | 44.7 | 27.46 [19.55, 35.36] | 5/5 | 1 | 0.00 | 52.7 |
| Optical-axis prior alone | 22.0 | 2.9 | 19.6 | 23.4 | 20.6 | 20.1 | 26.5 | 0.08 [-0.07, 0.22] | 3/5 | 5 | 0.00 | 23.6 |
| Ours (A+B) | 22.0 | 2.9 | 19.5 | 23.2 | 20.6 | 20.1 | 26.5 | reference row |  | 5 | 0.13 | 23.5 |

Twelve comparison joints, 10-camera reference, field inputs. Methods with weights use the five private-fold models and are averaged over them; no method saw a laboratory recording or a 3D target. The two views, the prior and the full model differ from the primary analysis by at most 0.000 mm. The rows the same-view loop shares with this table differ by at most 0.000 mm per participant.

#### Post hoc: the comparators against the two references

| Method | Against the 10-camera reference (mm) | Minus full model (mm) | Against the same-source reference (private recipe) (mm) | Minus full model (mm) |
|---|---|---|---|---|
| Single view A | 32.6 | 10.7 (5/5) | 31.3 | 16.7 (5/5) |
| Single view B | 33.8 | 11.8 (5/5) | 32.7 | 18.1 (5/5) |
| Ours (A+A, frozen) | 32.5 | 10.5 (5/5) | 31.3 | 16.6 (5/5) |
| Ours (B+B, frozen) | 33.7 | 11.7 (5/5) | 32.7 | 18.0 (5/5) |
| Ours (A+A, retrained) | 32.5 | 10.6 (5/5) | 31.3 | 16.6 (5/5) |
| Ours (B+B, retrained) | 33.7 | 11.8 (5/5) | 32.7 | 18.0 (5/5) |
| Body-frame average | 27.0 | 5.0 (5/5) | 23.8 | 9.1 (5/5) |
| Kalman-RTS fusion | 26.8 | 4.9 (5/5) | 24.5 | 9.8 (5/5) |
| Jitter-weighted fusion | 22.2 | 0.3 (3/5) | 23.4 | 8.7 (5/5) |
| CanonPose | 44.5 | 22.5 (5/5) | 44.7 | 30.0 (5/5) |
| MetaPose (stage 1) | 49.4 | 27.5 (5/5) | 46.6 | 32.0 (5/5) |
| Optical-axis prior alone | 22.0 | 0.1 (3/5) | 14.5 | -0.1 (1/5) |
| Ours (A+B) | 22.0 |  | 14.7 |  |

The same predictions and joint-frames scored against two references; in brackets the participants in which the full model has the lower error. The same-source reference is built from the two input views themselves, like the reference of the private recordings.

#### Post hoc: structure of the errors across and within participants

Post hoc, not part of the protocol; 5 participants, descriptive. Between participants: line of the participants' mean estimate on their mean reference (slope below 1 = differences between people are compressed). Within participants: cycle values after removing each participant's means.

| Descriptor | Source | Bias, mean of participants [95% CI, t] | Between: slope | Between: Pearson r | Between: Spearman | Within: slope | Within: Pearson r |
|---|---|---|---|---|---|---|---|
| ROM (deg) | View A | -9.89 [-23.94, 4.15] | 0.60 | 0.85 | 0.80 | 0.77 | 0.78 |
| ROM (deg) | View B | -14.98 [-27.94, -2.02] | 0.57 | 0.91 | 0.60 | 0.48 | 0.77 |
| ROM (deg) | Prior | -10.43 [-22.37, 1.51] | 0.63 | 0.91 | 0.80 | 0.69 | 0.79 |
| ROM (deg) | Full model | -10.56 [-22.66, 1.53] | 0.61 | 0.92 | 0.80 | 0.67 | 0.79 |
| Speed P95 (deg/s) | View A | -25.3 [-30.7, -19.9] | 0.87 | 0.99 | 1.00 | 0.39 | 0.52 |
| Speed P95 (deg/s) | View B | -6.6 [-20.6, 7.4] | 0.82 | 0.88 | 0.70 | 0.32 | 0.35 |
| Speed P95 (deg/s) | Prior | -17.0 [-28.2, -5.8] | 1.09 | 0.95 | 1.00 | 0.22 | 0.33 |
| Speed P95 (deg/s) | Full model | -19.9 [-29.8, -9.9] | 1.02 | 0.95 | 1.00 | 0.20 | 0.32 |

#### Exploratory: shoulder line and hip line

Exploratory, not part of the protocol. Azimuth of the shoulder line, the hip line and their difference about the participant's long axis; range = Q95 - Q05 per cycle, slope = regression of the view's azimuth on the reference's (1 = same amplitude):

| Take | Source | Shoulder range (deg) | Hip range (deg) | Shoulder - hip range (deg) | Shoulder slope | Hip slope | Shoulder - hip slope |
|---|---|---|---|---|---|---|---|
| P01 | 10-camera reference | 211.8 | 129.1 | 83.3 | n/a | n/a | n/a |
| P01 | View A | 205.9 | 132.1 | 73.8 | 0.95 | 0.99 | 0.86 |
| P01 | View B | 202.8 | 128.4 | 74.3 | 0.96 | 0.95 | 0.93 |
| P02 | 10-camera reference | 216.0 | 120.3 | 96.7 | n/a | n/a | n/a |
| P02 | View A | 198.2 | 110.9 | 87.6 | 0.91 | 0.93 | 0.87 |
| P02 | View B | 200.2 | 133.7 | 67.3 | 0.93 | 1.08 | 0.72 |
| P03 | 10-camera reference | 170.4 | 119.2 | 51.8 | n/a | n/a | n/a |
| P03 | View A | 173.9 | 117.2 | 56.8 | 0.99 | 1.00 | 0.92 |
| P03 | View B | 164.0 | 116.7 | 47.9 | 0.99 | 1.01 | 0.92 |
| P04 | 10-camera reference | 160.3 | 65.9 | 95.2 | n/a | n/a | n/a |
| P04 | View A | 154.0 | 86.1 | 68.3 | 0.94 | 1.31 | 0.67 |
| P04 | View B | 154.1 | 81.4 | 73.4 | 1.00 | 1.26 | 0.81 |
| P05 | 10-camera reference | 151.0 | 98.5 | 59.2 | n/a | n/a | n/a |
| P05 | View A | 145.2 | 96.5 | 49.6 | 0.94 | 1.05 | 0.71 |
| P05 | View B | 143.4 | 95.2 | 49.1 | 0.97 | 1.06 | 0.79 |
| P02 take01 | 10-camera reference | 210.2 | 116.8 | 96.5 | n/a | n/a | n/a |
| P02 take01 | View A | 206.0 | 124.8 | 81.7 | 0.98 | 1.05 | 0.85 |
| P02 take01 | View B | 203.2 | 137.2 | 65.9 | 0.96 | 1.16 | 0.68 |
| standard takes, mean | 10-camera reference | 181.9 | 106.6 | 77.2 | n/a | n/a | n/a |
| standard takes, mean | View A | 175.4 | 108.6 | 67.2 | 0.95 | 1.05 | 0.81 |
| standard takes, mean | View B | 172.9 | 111.1 | 62.4 | 0.97 | 1.07 | 0.83 |

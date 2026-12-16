# Laboratory validation: analysis protocol

Written 2026-12-14 and committed before any pose source was compared with the
laboratory reference. Changes after that commit go in the deviations log at
the end, with the reason and the date.

## 1. Question

The manuscript's statement that the fused pose measures trunk rotation with
lower error than either camera rests on the private recordings, whose only
reference is triangulated from the same two videos (agreement, not
accuracy). The laboratory recording repeats the field layout next to a
reference that does not use the two input videos. It answers four questions:

- **A.** Against an independent reference, how large are the errors of the
  trunk descriptors from view A, view B, the optical-axis prior and the full
  model, and does the full model have the lowest error?
- **B.** How far does a same-source reference, built the way the private one
  was, differ from the independent reference, and does it rank the four
  sources the same way?
- **C.** How accurate is the offline synchronisation used for the field
  videos, and how sensitive are the descriptors to a synchronisation error?
- **D.** How large is the random error of the reference's own descriptors?

## 2. Data

Package `$GYMNASTICS_DATA_ROOT/lab_20261204_torso_rotation` (recorded
2026-12-04, distribution version 2026-12-07). Five participants (P01–P05),
none in the private recordings, perform standing → T-pose → repeated trunk
rotation. Twelve Sony RX0 cameras share one hardware synchronisation and one
calibration.

| Role | Camera | Use |
|---|---|---|
| View A ("face") | `trunk2`, portrait, frontal | pipeline input |
| View B ("side") | `trunk1`, portrait, on the participant's right | pipeline input |
| Reference | `CAM1`–`CAM10` | 10-camera triangulated reference (`v20_opt`), never shown to the pipeline |

The two input cameras' optical axes are 93° apart.

**Takes.** The primary analysis uses the five takes with the standard frontal
+ lateral layout: P01 take01, P02 take02, P03 take01, P04 take01, P05 take01
(pipeline ids 9001–9005). P02 take01 (id 9102) starts facing away from the
frontal camera; it is processed the same way and reported separately, never
pooled with the primary takes.

## 3. Processing

Every step below reuses the private pipeline's code and settings unless
stated.

1. **Time base.** Pipeline frame `i` is row `i` of the package's
   `frame_mapping.npz` for both views, so the views are paired by the
   hardware synchronisation (offset 0). The native rate is 60000/1001 fps.
2. **SAM3D-Body inputs.**
   - *Primary ("field").* The stage-1 model stack of the private recordings
     (`src/configs/pose_estimation/sam3d_body.yaml`: ViTDet detection, MoGe-2
     field of view, largest person, per frame) run on the original frames
     turned upright. Lens distortion is left in and the focal length is
     estimated, as for the field videos.
   - *Sensitivity ("packaged").* The package's SAM3D-Body results
     (undistorted images, calibrated focal length), converted without
     inference. They contain runs of 23 missing frames (1–9 runs per file),
     found while testing the cycle detector on them; this is why they are not
     the primary input.
3. **Cycles.** The private detector with its settings
   (`segment_cycles_from_fused_body`: fused right-wrist azimuth,
   `min_period_sec=0.8`, both directions, automatic reference angle), then the
   turn-around middles of `cycle_alignment cycles private`. Cycles are
   detected once, on the field inputs, and the same boundaries are used for
   every analysis and input variant.
   - Cycles that start earlier than 1.0 s before the package's visually
     reviewed rotation onset (`rotation_approx`, ±0.5 s) are dropped: they
     belong to the standing and T-pose phases.
   - No other cycle is removed by hand.
4. **Models.** The five fold checkpoints of the paper's private model
   (`local/runs/cycle_aware/gymnastics_v1_1_equal_reliability_5fold_seed0`,
   `last.ckpt`, the files hashed in the 2026-10-31 revision manifest). No
   training, fine-tuning or selection on the laboratory data. Each fold model
   predicts every laboratory participant. Each fold model is treated as one
   realisation of the method: errors are computed per fold model and then
   averaged over the five; the between-fold spread is reported. Poses are not
   ensembled.
5. **Reference.** `gt_mhr70.npz` (metres, calibrated world frame), attached
   per cycle in the format of the private triangulated reference and read
   only after prediction. It is canonicalised from its own hips and shoulders,
   independently of the inputs, exactly as the private and public references
   are.

## 4. Analysis A: trunk descriptors against the independent reference

**Measurement.** `fusion.analysis.native_measurement`, protocol version 2,
unchanged: axial rotation = canonical x–z shoulder-versus-pelvis angle; ROM =
Q95 − Q05; speed = P95 of |dθ/dt|; log dimensionless angular jerk; native
timestamps; at least 60 valid frames and 80 % valid coverage; edge gaps
excluded; internal gaps up to 10 % of a cycle bridged; the four sources and
the reference share one validity mask per cycle; each physical cycle counted
once. The raw native protocol is primary; `decimate2` and `savgol100ms` are
the fixed sensitivity checks.

**Sources.** View A, view B, prior (the model without its residual), full
model.

**Primary outcome.** Absolute ROM error of the full model versus each of the
other three sources: field inputs, hardware synchronisation, five standard
takes, mean over the five fold models. Speed and jerk are secondary outcomes
with the same layout.

**Statistics.** Five participants cannot support subject-level tests (the
smallest two-sided Wilcoxon p is 0.0625), so none is reported.

- Per participant and source: mean absolute error and signed bias over the
  participant's eligible cycles; the five values are shown individually.
- Across participants: mean of the participant means, with the number of
  participants in which the full model's error is the lower one.
- Paired difference (other source − full model) per cycle, summarised by a
  linear mixed model with a random intercept per participant (estimate and
  95 % CI). The CI is descriptive: cycles within a participant are not
  independent replicates of the population.
- Agreement of each source with the reference: Bland–Altman bias and 95 %
  limits of agreement for repeated measurements (between- and
  within-participant variance components, Bland and Altman 2007).
- Between-fold spread of every participant-level error.

**Wording fixed in advance.** For a descriptor, the full model is described
as having "lower error than source X in this sample" only when its
participant-mean error is lower in at least four of the five participants
**and** the mixed-model 95 % CI of the paired difference excludes zero. If
only one of the two holds, the result is described as "mixed". Otherwise the
result is "no lower error was observed". A difference smaller than the
reference's own split-half difference (analysis D) is described as within the
reference's noise, whatever the above gives. No claim of population-level
superiority, accuracy equivalence or clinical validity is made from five
participants.

**Pose accuracy (secondary).** Per-frame Procrustes-aligned error on the 12
comparison joints and on the 20 major joints against the reference, through
the model protocol's evaluator (phase-normalised two-cycle windows), for the
same four sources, per participant and fold.

**Camera geometry (descriptive).** Each view's optical-axis direction in the
body frame, compared with the private recordings, to show whether the
laboratory layout lies inside the training distribution.

## 5. Analysis B: same-source reference

A reference is built for the laboratory takes with the private recipe
(`pseudo_gt`): calibrated intrinsics of each input camera (the RX0
calibration, rotated to the upright image, in place of the chessboard
intrinsics), per-participant extrinsics estimated from the 2D keypoints of
the two videos (essential matrix, scale from the monocular depth), then
triangulation of the SAM3D 2D keypoints.

- **B1.** Descriptors of the same-source reference against the independent
  reference: bias and absolute difference per descriptor.
- **B2.** Errors of the four sources against the same-source reference, next
  to their errors against the independent reference (analysis A): per
  descriptor, whether the ordering of the four sources is the same, and the
  ratio of the full model's apparent gain over each single view under the two
  references.
- **B3.** The same triangulation with the package's calibrated extrinsics in
  place of the estimated ones, to separate the effect of extrinsic estimation
  from that of sharing the 2D keypoints.

## 6. Analysis C: synchronisation

- **C1. Offset estimation.** The side stream of each take is cropped to
  create known offsets of −90, −45, −12, 0, +12, +45 and +90 frames. The
  field method (`cycle_alignment.offset`: DTW on the right-hand angle, audio
  envelope cross-correlation, `choose_alignment_offset` with a 10-frame
  tolerance) estimates the offset from the SAM3D sequences and the cameras'
  own audio. Reported: signed and absolute error in frames per estimator
  (DTW, audio, chosen) and which source the rule chose.
- **C2. Sensitivity.** Analysis A is repeated with the side stream shifted
  by ±1, ±2, ±5 and ±10 frames, cycle boundaries fixed. Reported: descriptor
  errors of the prior and the full model against the shift.

## 7. Analysis D: random error of the reference's descriptors

The package's processing scripts are not distributed, so the reference cannot
be recomputed with cameras left out. Instead the four trunk joints are
re-triangulated per frame from the distributed Sapiens2 2D points
(score ≥ 0.35, undistorted with the RX0 calibration, linear triangulation
with a 20 px inlier gate) for two disjoint camera halves: CAM1, 3, 5, 7, 9
and CAM2, 4, 6, 8, 10.

- The descriptors of the two halves are compared per cycle under the
  `savgol100ms` protocol (per-frame triangulation is unsmoothed). Their mean
  absolute difference per descriptor is reported as the split-half
  difference.
- The same triangulation with all ten cameras is compared with the packaged
  reference, to check the re-implementation.
- Limit: an error common to both halves (for example the hip definition of
  the 2D detector) is not captured. The packaged reference is also smoothed
  in time (acceleration prior), which lowers its jerk; jerk errors are read
  with that in mind.

## 8. Sensitivity analyses

- Packaged SAM3D inputs in place of the field inputs (same cycles; cycles
  that fail eligibility because of the missing runs are counted).
- P02 take01 (non-standard start orientation), reported on its own.
- `decimate2` and `savgol100ms` measurement variants.

## 9. What was known when this was written

Read before writing: the package's documentation and accuracy summary, the
array layouts of its files, one review-video frame, two upright input frames,
and the output of the cycle detector on the packaged SAM3D results (which
exposed the missing runs). No pose source had been compared with the
laboratory reference, and no descriptor had been computed from either.

## 10. Outputs

`local/runs/lab_validation/` (inputs, cycle records, references, results,
job logs). The results are summarised in
`docs/research/lab_validation_results_2026-12-14.md`.

## 11. Deviations log

None at the time of the freezing commit.

### 2026-12-14, before the primary (field) inputs were complete

Made after an independent review of the analysis code and a shake-down of the
chain on the package's own SAM3D results (the sensitivity input of section 8),
while the SAM3D rerun that feeds the primary analysis was still running. No
field-input result existed.

1. **Wording rule (section 4), clarified.** "The CI excludes zero" is read as
   excluding zero in the full model's favour. Read literally, an interval that
   excludes zero *against* the model with no participant in its favour would
   be "mixed"; it is reported as "no lower error was observed (the model's
   error was higher; interval excludes zero)".
2. **Interval of the mixed model (section 4).** The interval is the mixed
   model's estimate ± t(participants − 1) × its standard error instead of the
   model's normal-quantile Wald interval, which covered about 89 % in a
   simulation with five participants. The wider interval decides the wording;
   the Wald interval is tabulated next to it.
3. **Rotation onset (section 3.3).** The package's onset marker is on the
   reference camera's clock, which starts up to 0.18 s before mapping row 0.
   The first version of the code compared it with the time since row 0; the
   cut now uses the reference clock.
4. **Loading (section 3).** The lab takes are read by mapping row, a missing
   row being an invalid frame. The private raw loader stacks the frames that
   exist, so a gap in one view would shift the pairing of every later frame.
   The two are identical when no row is missing.
5. **Same-source reference (section 5).** The per-take fit is used directly.
   The private recipe's fallback to a consensus pose of the rig cluster is
   not applied: the laboratory has one rig and six takes.
6. **Synchronisation (section 6).** `librosa` is not installed on this
   system. `estimate_offset_by_dtw` then silently replaces its DTW by a
   cross-correlation although the DTW does not need the library; the DTW
   branch, which the private records were written with, is forced. The audio
   is decoded and resampled by ffmpeg and the RMS envelope (same frame and
   hop length, centred frames) is computed with NumPy.
7. **Reference noise (section 7).** The 20 major joints are re-triangulated
   (the trunk angle uses four of them), so the reference halves pass through
   the same canonicalisation as every other pose. Each camera pair proposes a
   triangulation and the proposal with the most cameras within 20 px defines
   the inliers; a plain gate after one all-camera solution lets a single
   outlier camera spoil the solution it is gated against.
8. **Per-frame Procrustes error (section 4).** Each source is scored on its
   own valid joints, as in the paper's evaluator.
9. **Camera geometry.** Reported as the horizontal angle to the
   antero-posterior axis folded to 0–90° (what the fusion rule sees), the
   unfolded azimuth, the elevation and the unfolded angle between the two
   optical axes.
10. **SAM3D rerun.** An eight-row smoke job ran on the first rows of P01
    while that take's full job was starting; every input file is verified
    readable before the analysis (`benchmark-lab sam3d --check`).

### 2026-12-14, second entry, still before the primary inputs were complete

Made after the second pass of the independent review, which re-ran analysis D
on the scratch cycles. Analysis D uses the ten reference cameras and the
cycle boundaries only; no pose source enters it.

11. **Reference noise (section 7): triangulation without the gate, and a
    correction of item 7.** The gated triangulation fails the check that
    section 7 itself prescribes. With all ten cameras it reproduces the
    packaged reference's joint positions (median 9–12 mm) but not its
    derivative descriptors: speed P95 365 deg/s against 147 deg/s under the
    100 ms filter. The cause is the hard gate. The packaged reference
    reprojects 20–30 px from the trunk detections of side-on cameras, so
    cameras enter and leave the inlier set from frame to frame (median
    frame-to-frame step of the trunk angle 3.3° gated, 1.1° ungated, 0.95°
    packaged). The statement in item 7 that a plain gate lets an outlier
    camera spoil the solution was not tested and is withdrawn.
    - Both variants are now computed and reported: *gated* (as first written)
      and *ungated* (one linear triangulation over every detection with score
      ≥ 0.35). On the scratch cycles the ungated all-camera triangulation
      gives speed P95 142 deg/s against 147 deg/s.
    - The split-half difference used by the noise rule of section 4 is the
      ungated one. The gated value is tabulated next to it, and the table
      shows whether each comparison falls below either.
    - The split-half difference is not only random error: on the scratch
      cycles most of the gated ROM difference was a same-sign offset between
      the two camera halves. The results therefore call it the dependence of
      the reference's descriptors on the cameras used.
    - Not applied: the package's rule that drops detections within 20 px of
      the image border.
12. **Noise rule in the tables.** The comparison table carries the wording
    before the noise rule, whether the difference is below each split-half
    difference, and the wording after the rule ("within the reference's
    noise"). The stored `summary.json` keeps the wording before the rule.
13. **Fewer than five participants.** The wording rule is not evaluated for a
    group with fewer than five participants (the single non-standard take).

### 2026-12-15, with the results

Results: [`lab_validation_results_2026-12-15.md`](lab_validation_results_2026-12-15.md).

14. **Input check (descriptive).** The 10-camera reference is projected into
    each input image and compared with the SAM 3D Body keypoints, also at
    lags of one and two rows. It was written before the inputs were complete;
    the lag scan was added while the analysis ran. It uses no prediction and
    excludes nothing.
15. **Post hoc analyses, labelled as such in the tables.** The summary
    without cycles longer than 1.5 times the take's median length was written
    before the inputs were complete, after one merged cycle (P02, 461 frames)
    had been seen on the scratch cycles. The structure of the errors across
    and within participants was added after the primary results had been
    read. The shoulder-line and hip-line comparison is exploratory (first
    entry of this log).
16. **Per-frame Procrustes error and the noise rule.** The rule of section 4
    is applied to the three descriptors only. The reference's own joint
    positions (8–23 mm between a per-frame re-triangulation and the packaged
    reference) are reported next to the Procrustes errors instead.
17. **Working tree.** The analysis ran on a tree that carried uncommitted
    changes of an unrelated analysis (same-view controls: an optional
    `single_source` setting of the data module, off by default). The check
    that this code path reproduces the paper's private per-cycle descriptors
    (2.2e-4) was repeated on that tree.

### 2026-12-15, second entry, after the results had been reported

18. **Per-frame pose error of the label-free comparators (post hoc).** The
    frozen protocol scored four sources (the two views, the prior, the full
    model). After the results had been read, the remaining rows of the
    paper's main table that need no 3D target were scored on the laboratory
    takes against the 10-camera reference: the three classical fusion rules,
    CanonPose with the five lifters trained on the private folds, MetaPose
    stage 1, and the four same-view controls. Nothing was trained or tuned on
    a laboratory recording, the settings are those of the private evaluation,
    and every row that was run is reported. Checks: the scoring loop
    reproduces the stored private per-participant errors of the classical
    rules exactly (three participants of fold 1), and the two views, the
    prior and the full model reproduce the primary analysis. Methods trained
    with 3D targets (MDVPose, MHFormer, VideoPose3D, the reference-supervised
    variant) have no private-fold weights, and five participants cannot
    train them, so they are not scored. The same-view rows need
    `fusion.analysis.same_view`, which was uncommitted work of another
    analysis when this ran (item 17); without it the stage skips those rows.
    Like item 16, the noise rule of section 4 is not applied to these errors.
19. **The same rows against the same-source reference (post hoc).** Analysis
    B scored only the descriptors against the same-source reference. After
    the rows of item 18 had been read, the same predictions were also scored
    against the estimated same-source reference (the private recipe applied
    to the two input views), on the same joint-frames. The question was
    whether the order of the methods on the private recordings, whose
    reference is built in that way, is also seen with an independent
    reference.

### 2026-12-15, third entry: leave-one-participant-out training (written before any of it was run)

20. **Retraining on the laboratory takes (post hoc).** Everything above
    scores models that were trained on the private recordings (transfer).
    The other columns of the paper's main table are within-dataset results:
    each method is trained on the training participants of a fold and tested
    on held-out participants. The laboratory takes are therefore also
    analysed as a dataset of their own (`data=lab`). Fixed before running:

    - **Folds.** The five standard takes; five folds; test = one participant,
      validation = the next one (P01 → P02 → … → P05 → P01), training = the
      other three. These are the 3:1:1 proportions of the private folds
      (81 / 28 / 28). P02 take01 is not used.
    - **Recipes.** Unchanged from the other datasets, nothing tuned on the
      laboratory takes. Full model: the saved configuration of the private
      fold runs (50 epochs, seed 0), only the data block changed; weights of
      the last epoch, as the sweeps report. Reference-supervised variant:
      the three settings in which the paper's reference-supervised runs
      differ (reliability head on, reference as the training target).
      CanonPose: released recipe, canonical average. MHFormer, MDVPose,
      VideoPose3D: released recipes as on FreeMan and Fit3D, trained on the
      10-camera reference of the training participants in each input
      camera's frame (calibrated rotations; no evaluation uses the
      calibration), Procrustes average of the two views, selection on the
      validation participant where the recipe selects.
    - **Rows without training** (the two views, the classical rules, the
      prior, MetaPose stage 1) are the same numbers as in item 18 by
      construction. The registered dataset reproduces them per participant
      (largest difference 4e-6 mm for the views and the classical rules).
    - **Sensitivity.** Three participants give 9 batches per epoch against
      108 in a private fold run, so the same recipe makes about a twelfth of
      the updates. The label-free model is also trained for 600 epochs
      (about 5,400 updates, as a private fold run). This run is reported as
      a sensitivity of our own model and is not the row compared with the
      other methods.
    - **Reported.** Every row that is run: mean and SD over the five folds,
      each participant, and the paired difference to the full model with its
      t interval, next to the transfer result of the same participant. The
      noise rule of section 4 is not applied (item 16).
    - **Not rerun.** The same-view controls (they need the uncommitted work
      of item 17).

    Known when this was written: findings 1–14 of the results document, and
    that the training inputs of the supervised methods are consistent (the
    camera-frame targets correlate with the 2D inputs at 0.98–1.00 in both
    image axes). Expected: the label-free model stays at the error of the
    prior, as it does on every dataset of the paper, so retraining should
    not separate it from the jitter-weighted rule; CanonPose should improve
    on its transfer result. Limits known in advance: three training
    participants and about 6,000 frames per view for every trained method.

### 2026-12-15, fourth entry: leave-one-participant-out as the reported protocol (written before any of it was run)

21. **Author's decision.** After item 20 had been written and while its
    training jobs were queued (no result existed), the author decided that
    the paper reports the laboratory takes with the leave-one-participant-out
    models and asked for the complete laboratory analysis in the paper. The
    transfer analysis stays the analysis that was specified before the data
    were seen, and it is reported next to the retrained one. Fixed before
    running:

    - **Descriptors.** Analysis A, the rescoring of analysis B, the
      synchronisation sensitivity (C2), the packaged-input and non-standard
      take sensitivities and the two post hoc analyses of item 15 are
      repeated with the label-free laboratory models of item 20. Each take
      is predicted by the one model whose fold tests its participant, so
      that model saw neither the participant's training nor validation
      windows; P02 take01 is predicted by P02's model. Inputs, cycles,
      references, eligibility rules and statistics are unchanged; with one
      model per take there is no between-model spread. Outputs:
      `local/runs/lab_validation_loso/`. Analyses that use no model (C1, D,
      input check, geometry, the exploratory line comparison) are not
      repeated.
    - **Same-view controls.** Rerun, replacing "not rerun" of item 20: the
      frozen rows feed one stream twice to the fold's label-free laboratory
      model; the retrained rows use the saved configurations of the private
      control runs (v1.2, one stream) on the laboratory folds. Weights of
      the last epoch, like the full laboratory model.
    - **Same-source reference.** The trained rows are also scored against
      the same-source reference of the laboratory takes (item 19) with the
      laboratory models.
    - Nothing is selected or tuned on the laboratory takes, and every row
      and analysis that is run is reported.

### 2026-12-15, fifth entry: outcome against the recorded expectation

22. **What was run and what came out.** All 13 training jobs of items 20
    and 21 finished (11 of item 20, the two same-view control variants of
    item 21); every row and analysis that was run is reported (results
    document, findings 15 to 17). Against the expectation written in item
    20: the label-free model stayed at the prior's error (22.1 against
    22.0 mm; 21.9 mm with 600 epochs), as expected; CanonPose did not
    improve when trained on the laboratory folds (45.8 against 44.5 mm with
    the private-fold weights), contrary to the expectation. One job
    (600 epochs, fold 5) was deleted while queued and submitted again
    unchanged with a shorter time limit, to test whether the limit delayed
    its start; it had not started, and nothing else differs. The 600-epoch
    run exists only for our label-free model. The published methods keep
    their released schedules, because their learning-rate schedules are tied
    to the number of epochs; the paper's main table therefore uses the
    unchanged 50-epoch recipe for our model and reports the 600-epoch run
    as a sensitivity check that no comparison uses.

### 2026-12-15, sixth entry: robustness analyses of the paper's Fig. 3 on the laboratory takes (fixed before running)

23. **Why.** The author asked whether the results of Fig. 3 exist for the
    laboratory recordings. They do not: items 20 and 21 covered the
    clean-input rows only. Both analyses of Fig. 3 evaluate finished
    models, so they are added without any training. Fixed before running:

    * **Synthetic corruption (Fig. 3a-c).** `external-published corruption`
      with the levels of the other datasets (0, 0.5, 1, 2) and the variants
      `model` (full model) and `rule` (optical-axis prior alone), 12
      comparison joints, the 10-camera reference, the five standard takes.
      Three sets of weights: (a) the leave-one-participant-out models of
      item 20 (the models of the paper's laboratory column; primary);
      (b) their 600-epoch versions (sensitivity, because 450 updates may
      leave the residual undertrained); (c) the five private fold models,
      each predicting all five participants, errors averaged over the five
      models (the transfer analysis of the frozen protocol).
    * **Real estimator failures (Fig. 3d).** `external-published analysis
      --what failures` with the models of (a) and the released thresholds
      (limb segment more than 60 degrees off, worse view more than twice
      the better one, view-disagreement percentiles).
    * **Statistics.** As for every laboratory analysis: per-participant
      values, the mean paired difference (prior alone minus full model;
      positive = the residual helps) with its 95 % t interval, and the
      number of participants with the lower model error. No significance
      test (five participants). The Wilcoxon test that the failure analysis
      prints is not reported for the laboratory.
    * **Reporting.** Every level, variant and set of weights is reported,
      whatever the outcome.
    * **Expectation, written before running.** No difference on clean input
      (known: 22.1 against 22.0 mm). Under corruption the residual should
      help, as on the other datasets, but less with the 450-update models
      of (a) than with (b) and (c); at level 2 the private data gave
      3.6 mm, FreeMan 2.6 mm and Fit3D 1.6 mm.

### 2026-12-15, seventh entry: the discount curve of the paper's Fig. 2a on the laboratory takes (fixed before running)

24. **Why.** After item 23 the author noted that the later analyses of the
    paper carry no laboratory data. The curve of Fig. 2a (error of the
    optical-axis prior as a function of its discount alpha) needs no model
    and no training, and the laboratory takes are the only recordings with
    both kinds of reference, so the two curves can be compared on the same
    predictions. Fixed before running:

    * `external-published alpha --dataset lab --joints comparison12` with
      the released grid of alpha (0 to 0.98), once against the 10-camera
      reference and once against the same-source reference of item 21
      (`reference_same_source/estimated`), five standard takes, all
      participants pooled as in the other datasets.
    * Reported: the two curves, the alpha with the lowest error on each,
      and the change from the plain average (alpha 0) to alpha 0.8 and to
      the largest alpha. The released value alpha = 0.8 is not changed by
      anything found here.
    * **Expectation, written before running.** Against the 10-camera
      reference the curve has an interior minimum near 0.8-0.9, as on
      FreeMan and Fit3D. Against the same-source reference it keeps
      falling up to the largest alpha, as on the private data, and its
      fall to alpha 0.8 is about twice as large.
    * Not added: the component ablation of the paper's Table 3. It needs
      30 more training runs (six ablated models on five folds), and its
      effects on the other datasets are 0.0-0.7 mm, which five
      participants cannot resolve. It is left to the author's decision.


### 2026-12-15, eighth entry: real-failure analysis with the other two sets of weights (fixed before running)

25. **Why.** Item 23 ran the failure analysis of Fig. 3d with the
    leave-one-participant-out models only, while the corruption sweep used
    three sets of weights. The paper reports the leave-one-participant-out
    and the transfer results side by side, and the sweep showed that the
    450-update residual does little; without the other weights the failure
    rows cannot tell an undertrained residual from a residual that has
    nothing to recover. Fixed before running:

    * `external-published analysis --what failures` on the same 4,224
      uncorrupted frames with (b) the 600-epoch leave-one-participant-out
      models and (c) the five private fold models (each predicts all five
      participants; the frames of the five models are pooled, so every
      frame counts five times and the frame shares are unchanged).
    * The strata are defined from the two input views and the reference
      only, so they are the same frames for every set of weights.
    * Statistics and reporting as in item 23: every row and every set of
      weights is reported; no test.
    * **Expectation, written before running.** The differences stay small
      (within 0.5 mm in the rows with at least 10 frames in several
      participants). With (b) and (c) they move towards the residual
      helping, as at level 0 of the sweep (+0.11 and +0.08 mm), but a
      clear gain on real failures is not expected.

### 2026-12-15, ninth entry: outcome of items 23 to 25 against the recorded expectations

26. **What was run and what came out.** All evaluations of items 23 to 25
    finished (corruption sweep and failure analysis with three sets of
    weights, two discount curves); every level, row and set of weights is
    reported (results document, findings 18 to 20; manuscript Figs. 2a, 3d
    and 3e and Supplementary Tables S27 to S29). Nothing was trained.

    * Item 23, corruption: as expected. No difference on clean input
      (-0.11, +0.11 and +0.08 mm for the three sets of weights); under
      corruption the residual helps, by 0.6 mm at level 2 with the
      450-update models and by 4.1 and 2.9 mm with the 600-epoch and the
      private-fold weights.
    * Items 23 and 25, real failures: the expectation of item 25 held for
      the participant means (all within 0.5 mm; the largest is +0.43 mm,
      600 epochs, one view with a limb off) but one frame mean is larger
      (+0.65 mm, same row). The 600-epoch weights moved towards the
      residual helping, the private-fold weights did not (+0.03 and
      -0.04 mm). No interval excludes zero, so the laboratory takes do not
      reproduce the small gain on real failures of FreeMan and Fit3D.
      This is reported as such.
    * Item 24, discount curve: the interior minimum against the 10-camera
      reference held (alpha 0.8-0.85), and the fall to alpha 0.8 is about
      twice as large against the same-source reference (38.7 against
      18.6 %). The same-source curve does not keep falling up to the
      largest alpha, as had been expected: its minimum is at 0.9 and it
      rises by 0.2 mm to 0.98.
    * Checks: the clean level of the sweep reproduces the reported errors
      (22.14 and 22.03 mm; 21.93 mm with 600 epochs). The outputs of the
      private data under `local/runs/external_published` were not
      overwritten (the private run is addressed through a symbolic link
      with its own name; checksum of its `failures.json` unchanged).
    * For the private-fold weights every frame is predicted by five
      models; frame counts and the ten-frame rule for participants refer
      to distinct frames (`MODELS_PER_FRAME` in
      `fusion.benchmarks.lab.robustness`).
    * Not run: the component ablation of the paper's Table 3 on the
      laboratory takes (item 24), left to the author's decision.

### 2026-12-16, tenth entry: module ablations of the paper's Table 3 on the laboratory takes (fixed before running)

27. **Why.** Item 26 left the component ablation of Table 3 to the author.
    On 2026-12-16 the author first decided against it and later the same
    day asked for it ("表3也在实验数据上做消融"), so that Table 3 covers the
    four datasets like Tables 2 and 4. Fixed before any ablation model is
    trained or scored on the laboratory takes:

    * **Models.** The six ablations of Table 3: `pose_only` (motion
      branches and FiLM), `no_film`, `no_cross_view`, `no_long_motion`,
      `no_short_motion`, `no_phase`. Two sets of weights, as for the
      analyses of items 23 to 25:
      (a) leave-one-participant-out: each ablation is trained per fold with
      the saved configuration of its private ablation run
      (`gymnastics_v1_2_<preset>_5fold_seed0/fold_01/config.yaml`), only the
      data block naming the laboratory takes; folds
      `src/configs/fusion/folds/lab`, seed 0, final-epoch weights, i.e. the
      recipe and the about 450 updates of the label-free laboratory model
      (`benchmark-lab loso train --variant ablation_<preset>`, sweeps
      `lab_v1_2_<preset>_loso_seed0`; 30 runs);
      (b) private-fold weights: the five fold models of each private
      ablation run predict every participant without retraining
      (`--folds-dir src/configs/fusion/folds/lab_transfer`, runs addressed
      through symbolic links `lab_transfer_gymnastics_v1_2_<preset>_5fold_seed0`
      so that the private outputs are not overwritten).
      The 600-epoch recipe is not ablated: it is a sensitivity run of the
      full model only (item 21).
    * **Scoring.** `external-published corruption --dataset lab` at levels
      0, 1 and 2 (Table 3 shows 0 and 2), variant `model`, 12 comparison
      joints, 10-camera reference, the settings of item 23. Each ablation
      is compared with the full model of the same set of weights
      (`lab_v1_1_equal_reliability_loso_seed0`,
      `lab_transfer_gymnastics_v1_1_equal_reliability_5fold_seed0`) on the
      same corrupted windows: ablation minus full model per participant
      (positive = the component helps), mean, 95 % t interval and the
      number of participants with the lower full-model error. Five
      participants allow no test and no significance marks.
    * **Reporting.** Every row, level and set of weights whatever the
      outcome. Main Table 3 gets two laboratory columns (clean, level 2)
      with the leave-one-participant-out models, the models of the
      laboratory column of Table 2; its residual row is the result of
      item 23 (-0.11 and +0.58 mm). A supplementary table gives both sets
      of weights with intervals and counts. The caption sentence of
      2026-12-16 that the laboratory takes are not ablated is removed.
    * **Expectation, written before running.** (a) With about 450 updates
      the whole residual is worth 0.6 mm at level 2 and nothing on clean
      input, so its components are expected within about 0.2 mm of zero at
      every level, most intervals including zero and no stable order of
      the rows. (b) With the private-fold weights the residual is worth
      2.9 mm at level 2, so the order of the private column is expected in
      direction at level 2: motion branches with FiLM, FiLM and cross-view
      attention largest (about +0.3 to +0.8 mm), the long- and short-motion
      branches smaller (+0.1 to +0.3 mm), the phase encoding near zero;
      clean input within 0.2 mm of zero. With five participants some of
      these intervals may include zero.

### 2026-12-16, eleventh entry: outcome of item 27 against the recorded expectation

28. **What was run and what came out.** All 30 leave-one-participant-out
    ablation models were trained (six GPU jobs, five final checkpoints
    each) and both sets of weights were scored at levels 0, 1 and 2; every
    row, level and set of weights is reported (results document, finding
    21).

    * Expectation (a), leave-one-participant-out models: **not met.** The
      components were expected within about 0.2 mm of zero at every level
      with no stable order. The two rows without FiLM cost 0.41 and
      0.38 mm at level 2, with intervals that exclude zero and all five
      participants; the other four rows are within 0.13 mm and every row
      is within 0.12 mm at levels 0 and 1. So most of the 0.58 mm that the
      residual is worth after about 450 updates comes through FiLM, and
      the cross-view attention contributes 0.06 mm.
    * Expectation (b), private-fold weights: **met.** Motion branches with
      FiLM, FiLM and cross-view attention +0.59, +0.67 and +0.74 mm at
      level 2 (expected +0.3 to +0.8), long- and short-motion branches
      +0.27 mm each (expected +0.1 to +0.3), phase encoding -0.01 mm, clean
      input within 0.04 mm. The intervals exclude zero for the first five
      rows.
    * Reporting in the paper: the laboratory columns of main Table 3 use
      the leave-one-participant-out models as fixed in item 27. Both sets
      of weights with intervals and counts are two blocks of the existing
      supplementary table of ablation statistics (S7 after the supplement
      was reordered that day, S9 before) instead of a table of their own, because the
      author asked for a shorter supplement on the same day; like the other
      blocks of that table they show levels 0 and 2, and level 1 is in the
      results document only. The caption sentence that the laboratory takes
      are not ablated was removed.
    * Checks: the full-model values and the residual row are those of
      item 26 (same sweep files; clean input 22.14 and 21.96 mm); each
      leave-one-participant-out fold tests its one held-out participant and
      each private fold model predicts all five; the checksums of the
      private ablation results under `local/runs/external_published` are
      unchanged (the private runs are addressed through symbolic links with
      their own names).
    * Not run: ablations of the 600-epoch recipe (item 27) and additional
      seeds.

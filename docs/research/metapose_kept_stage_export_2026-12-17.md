# MetaPose stage 2: export from the kept solver, 17 December 2026 JST

Recorded before the run. This is a post hoc correction of an export step.
Nothing is retrained.

## Problem

`train_metapose` adds refinement stages one at a time. After each attempt it
compares the validation metric with the best so far. If the metric improved,
it keeps the stage and saves the solver (`<run>_tb/model`). Otherwise it
drops the stage and trains it again. After the last attempt it exports the
test predictions with the solver in memory, which still contains the stage
of that attempt. When the last attempt was dropped, the exported predictions
therefore come from a model that the script's own rule rejected.

`<run>_best/model` is not the kept model either: it is the best epoch of
the last attempt, kept or not.

## Affected runs (from the job logs)

Decisions per fold, in order (k = kept, d = dropped):

| Run | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 |
|---|---|---|---|---|---|
| Private, student (`ts`) | k d d d k d | k d d d d d | k k k d d d | k d k d d d | k k d d d d |
| Private, reprojection (`fwd`) | k k k k | k d d d d d | k d k d k d | k k k k | k k k d d k |

* Private `ts`: all five folds end on a dropped attempt. This is the
  "MetaPose, stage 2" row of the private block in SI Table S3 (75.6 mm).
* Private `fwd`: folds 2 and 3 end on a dropped attempt. This is the
  14-joint value quoted in the SI text (127.8 mm).
* FreeMan `ts` (one kept stage per fold, no dropped attempt) and Fit3D `ts`
  (four kept, none dropped) are not affected. Stage 1 is not affected.

## Settings

* Weights: `s2_ts_fold_0X_tb/model` and `s2_fold_0X_tb/model`, as saved by
  the original runs in September. Stage models in the checkpoints: `ts`
  2, 1, 3, 2, 2; `fwd` 4, 1, 3, 4, 4. The number is read from the checkpoint.
* `python -m fusion external-published metapose --dataset gymnastics
  --stage predict --checkpoint-source kept --loss {ts,fwd}`, all five folds
  of both objectives, then `--stage evaluate` (12 comparison joints for
  `ts`; the method's 14 joints for both). Same test frames, folds, seed and
  evaluator as before. Job: `pegasus/metapose_kept_export_qsub.sh`.
* Paired statistics of the private block: the same reference file, the same
  nine comparisons, 10,000 bootstrap resamples, seed 0, Holm over nine.
* The earlier exports and summaries are kept in
  `local/runs/external_published/metapose/gymnastics/archive_last_attempt_export_20261217/`.

## Controls

* `fwd` folds 1, 4 and 5 end on a kept attempt. Their re-export from the
  saved solver must reproduce the earlier export (fold error within 0.1 mm
  of 93.5, 123.9 and 96.4 mm). If it does not, restoring a multi-stage
  solver is unreliable and no number is replaced.
* Before any file changes, the statistics command must reproduce the
  existing private statistics file from the existing summaries.

## Expectations

* `ts`, 12 joints: the participant mean falls below 75.6 mm and stays above
  stage 1 (43.4 mm), probably 50 to 60 mm. The network imitates the stage-1
  optimum, so it should not beat it.
* `fwd`, 14 joints: the fold mean falls below 127.8 mm, mainly through
  fold 2 (228.2 mm), and stays above stage 1 (44.3 mm).
* The Holm-adjusted p-values of the other eight private comparisons do not
  change.

## Reporting

The new values replace the private stage-2 row of SI Table S3 and the
14-joint value in the SI text whatever they turn out to be. If stage 2 does
not stay above stage 1, the statement that stage 1 is the more accurate
variant is revisited with the author before any text changes.

The training path now repeats the export from the kept solver whenever the
last attempt was dropped, so later runs do not need this step.

## Result (job 381345, 17 December 2026, 10:26 to 11:02 JST)

Controls

* `fwd` folds 1, 4 and 5: the re-exported predictions are identical to the
  earlier export (largest absolute difference 0). Fold errors stay at 93.5,
  123.9 and 96.4 mm.
* The statistics command reproduced the existing private statistics file
  exactly before the export.
* Test metric of the restored solvers against the stage-1 optimum, folds 1
  to 5: `ts` 0.018, 0.018, 0.017, 0.017, 0.018 (the dropped attempts gave
  0.022, 0.032, 0.032, 0.030, 0.045); `fwd` 0.029, 0.078, 0.027, 0.047, 0.027.

Private recordings, PA-MPJPE in mm (fold mean ± SD over five folds)

| Run | Joints | Last attempt (earlier) | Kept solver | Folds, kept solver |
|---|---:|---:|---:|---|
| `ts` | 12 | 75.5 ± 10.3 | 54.2 ± 2.6 | 51.0 / 57.6 / 51.9 / 53.8 / 56.6 |
| `ts` | 14 | 76.9 ± 9.1 | 55.1 ± 2.2 | 53.5 / 58.8 / 52.7 / 54.2 / 56.5 |
| `fwd` | 14 | 127.8 ± 51.4 | 113.7 ± 25.3 | 93.5 / 159.1 / 95.5 / 123.9 / 96.4 |
| `fwd` | 12 | not evaluated | 113.8 ± 21.0 | 96.7 / 148.9 / 97.7 / 127.5 / 98.4 |

Paired statistics over the 137 participants, 12 joints, ours 18.3 mm

| Comparison | Theirs | Diff [95 % CI] | Ours better | p_Holm |
|---|---:|---|---:|---:|
| MetaPose stage 2 (`ts`), earlier export | 75.6 | +57.33 [+55.18, +59.50] | 137/137 | 2.8e-23 |
| MetaPose stage 2 (`ts`), kept solver | 54.3 | +36.00 [+34.52, +37.44] | 137/137 | 2.8e-23 |

The other eight private comparisons are unchanged. Stage 1 (43.4 mm) stays
more accurate than stage 2 in all 137 participants (mean difference
10.9 mm), so main Table 2 and the choice of stage 1 stand. Both
expectations held.

`local/runs/external_published/stats/paper_gymnastics_all.json` was
regenerated. The older statistics files of the private data
(`gymnastics_*.json`, `v1_2_gymnastics_*.json`) still contain the earlier
export and are not used in the paper.

## Result (job 381345, 17 December 2026)

Both controls passed. The re-export of `fwd` folds 1, 4 and 5 is identical
to the earlier export (largest absolute difference 0). The statistics
command reproduced the stored file exactly before any file changed.

Test metric of the restored solvers against the stage-1 optimum, folds 1 to
5: `ts` 0.018, 0.018, 0.017, 0.017, 0.018 (earlier export 0.022, 0.032,
0.032, 0.030, 0.045); `fwd` folds 2 and 3: 0.078 and 0.027 (0.104 and
0.029).

| Private recordings, PA-MPJPE (mm) | Earlier export | Kept solver |
|---|---:|---:|
| `ts`, 12 joints, participant mean | 75.6 | 54.3 |
| `ts`, 12 joints, folds | 61.9 / 75.3 / 76.6 / 70.6 / 93.3 | 51.0 / 57.6 / 51.9 / 53.8 / 56.6 |
| `ts`, 14 joints, fold mean ± SD | 76.9 ± 9.1 | 55.1 ± 2.2 |
| `fwd`, 14 joints, fold mean ± SD | 127.8 ± 51.4 | 113.7 ± 25.3 |
| `fwd`, 14 joints, folds | 93.5 / 228.2 / 97.2 / 123.9 / 96.4 | 93.5 / 159.1 / 95.5 / 123.9 / 96.4 |

Paired comparison with our model (137 participants, 18.3 mm): stage 2
54.3 mm, difference +36.00 [+34.52, +37.44] mm, ours better in 137 of 137,
Holm-adjusted p = 2.8e-23 (earlier +57.33 [+55.18, +59.50]). The other
eight rows did not change.

Stage 1 (43.4 mm) is more accurate than stage 2 in 137 of 137 participants,
so main Table 2 and the choice to report stage 1 stand. All three
expectations held.

Files: `summary_s2.json`, `summary_s2_ts.json`, `summary_s2_ts_12joints.json`
and the new `summary_s2_12joints.json` under
`local/runs/external_published/metapose/gymnastics/`; statistics in
`local/runs/external_published/stats/paper_gymnastics_all.json`. The older
private statistics files that read the stage-2 summary (`gymnastics_all`,
`gymnastics_vs_external`, `v1_2_gymnastics_all`, `v1_2_gymnastics_table1`)
were refreshed after a control run with the archived summary returned their
stored numbers. Job log: `local/runs/external_published/joblogs/metapose_kept_export_gymnastics.log`.

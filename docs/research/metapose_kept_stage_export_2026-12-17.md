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

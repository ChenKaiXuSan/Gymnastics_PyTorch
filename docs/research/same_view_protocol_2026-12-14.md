# Same-view controls for Table 2

Protocol recorded on 2026-12-14 before inspecting full results. The private
fold 1 clean frozen comparison had already been piloted (28 participants,
103 test windows). Training was submitted at 16:58 JST. This is a post hoc
analysis. Keep the earlier comparison families unchanged.

## Question and design

What does a distinct second pose stream contribute when the network and
timing are held fixed? How much can a network trained for one stream recover?
Use the same five subject-disjoint folds, cycle records, 128-sample windows
and seed 0 as the manuscript for each of gymnastics, FreeMan repetitive
sessions and Fit3D. Keep the original timing and phase information, including
cycle detection using both cameras when applicable. This controls the inputs
of the fusion stage only. It cannot assess an end-to-end single-camera system.

- A and B are the original single streams. Prior AB and AB are the original
  geometric prior and full model. Reload the 15 published checkpoints,
  verifying their hashes against the paper revision manifest.
- AA and BB replace both inputs to the frozen AB network with the selected
  stream after corruption. Duplicate coordinates, validity and optical axis.
  The prior should reproduce that input, up to floating point error.
- Train-A and Train-B use the same architecture and separate initialisations
  from seed 0. Training, validation and test all use copies of the selected
  stream. The target is that stream's own clean pose wherever valid. Copy
  clean targets, validity and damage flags too. Disable cross-cycle targets.
  Fit 50 epochs per fold with the original v1.2 loss, optimizer and schedule,
  8 windows per batch, 8 workers. Private models use the lowest label-free
  validation loss and public models use epoch 50. Do not select by test error.
- Replay levels 0, 0.5, 1 and 2. Use the published per-window corruption
  seed and separate draws for A and B. Both copies of a stream always
  share one realisation, including missing data.

## Evaluation

Reproduce Table 2 on each method's available joints. Separately, require the
same valid joint-frames for all eight variants before Procrustes alignment
(intersection of both inputs, reference and the 12 comparison joints, at
least three joints per frame). Report both masks, coverage and 5-fold
mean and population SD with the original batch weighting. Use only matched
support for the new paired tests. For each participant, pool joint-frame
errors across their windows. Report pairwise differences, participant
bootstrap 95% intervals (10,000 resamples, seed 0), wins and two-sided
Wilcoxon signed-rank tests. For each dataset apply Holm across all 40 new
tests together (4 levels by 10 contrasts). At each level compare AB with
AA, BB, Train-A and Train-B, each of the four controls with its own raw
stream, and each separately trained model with the corresponding frozen
control. Report raw and adjusted p values. Private errors quantify agreement
with the same two videos. Keep the separate laboratory study independent.

## Reproduction

From the repository root, activate sam_3d_body and set PYTHONPATH=src.
The frozen runs in local/runs/paper_revision/scientific_reports_20261031/manifest.json
must be available. The jobs use the repository path from which they are
submitted. The scheduler scripts default to the HP260146 allocation.
The commands below describe a fresh run. Submission records and old runs
are protected against accidental overwrites.

```bash
for dataset in freeman fit3d gymnastics; do
    for view in a b; do
        bash pegasus/submit_same_view.sh train "$dataset" "$view" 1 2 3 4 5
    done
    bash pegasus/submit_same_view.sh eval "$dataset" frozen 1 2 3 4 5
done

# Once both training runs in a fold have written result.json, queue its evaluation.
# Repeat this command as further folds finish, or run it once after all training.
bash pegasus/submit_ready_same_view.sh

# After both evaluations exist for all fifteen folds:
python -m fusion same-view report
```

For a single evaluation without the scheduler, use
`python -m fusion same-view evaluate --dataset gymnastics --fold fold_01 --kind frozen --device cpu`.
Select `trained` to score the two newly fitted models. Models and logs are
under local/runs/cycle_aware/{dataset}_v1_2_only_{a,b}_5fold_seed0. The
training job deliberately skips the default final-epoch test to avoid
mixing it with the separately selected checkpoint evaluation.

All evaluation outputs are under local/runs/same_view. A fold file records
the weights, split and input hashes, errors and per-subject valid counts.
The report verifies all test sets, input hashes, checkpoint identity and
the original baseline errors (tolerance 0.005 mm before rounding). The
original AB sweep lacks FreeMan level 0.5, which is evaluated here.
The report exports scores.csv (both evaluation masks and each fold),
paired.csv (first minus second, with raw and adjusted p values),
replication.csv (deviations from earlier runs), training.csv
(checkpoint rule and epoch), and numeric rows in en/ and zh/ for the
manuscript. Keep participant-level files local.

## Completed analysis, 2026-12-14

The 15 frozen evaluations and 15 retrained evaluations covered all folds.
All 30 single-source models completed 50 epochs. The report reproduced 100
archived fold scores with a maximum absolute difference below 0.000001 mm.
The [aggregate results](../../local/runs/same_view/) contain 192 score rows
and 120 paired comparisons. The four CSVs and this protocol are bundled
in `local/runs/same_view/same_view_results.zip`.

Clean PA-MPJPE in mm, averaged over folds using each method's available
joints as in Table 2, with two decimals to show the small changes.

| Input and model | Private | FreeMan | Fit3D |
|---|---:|---:|---:|
| A | 31.71 | 48.62 | 53.23 |
| B | 37.59 | 49.38 | 53.37 |
| AA, frozen | 31.67 | 48.57 | 53.25 |
| BB, frozen | 37.54 | 49.34 | 53.42 |
| Train-A | 31.69 | 48.58 | 53.22 |
| Train-B | 37.57 | 49.33 | 53.35 |
| A+B, prior alone | 17.99 | 41.01 | 47.59 |
| A+B, full network | 18.16 | 40.97 | 47.65 |

On matched joint-frames, the four participant-level comparisons against
the full A+B network favoured A+B by 7.74–8.05 mm on FreeMan (36/37 in
each comparison, Holm p below 0.000000001) and 5.68–5.75 mm on Fit3D
(8/8, Holm p = 0.3125). The private difference of 13.61–19.45 mm is
agreement with a reference built from the same views. At level 2 the
retrained models reduced error relative to their own damaged streams in
all datasets. A+B still gave the lowest mean error of the eight variants
on the matched observations at that level, which retained 67.20–67.65%
of reference joint-frames. Differences in coverage and subject weighting
mean paired results should not be inferred by subtracting Table 2 rows.

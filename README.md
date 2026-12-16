# Gymnastics Motion Analysis

A SAM3D-Body-first pipeline for multi-view gymnastics motion analysis. Paired
face/side videos are converted into 3D keypoints, temporally aligned and split
into movement cycles, triangulated into a pseudo-reference, fused across views,
and analysed (fusion metrics, public benchmarks, cohort statistics).

## Active pipeline

```text
paired face/side videos
  -> SAM3D-Body keypoints
  -> temporal alignment and cycle segmentation
  -> triangulated 3D pseudo-reference
  -> deterministic or cycle-aware fusion
  -> analysis, benchmarks and cohort statistics
```

All active Python code is installed from one package:

```text
src/
├── pose_estimation/    # ① SAM3D-Body inference            python -m pose_estimation
├── cycle_alignment/    # ② offset, cycles, cycle records    python -m cycle_alignment {align,cycles}
├── pseudo_gt/          # ③ calibration, extrinsics, triangulated reference
│                       #                                    python -m pseudo_gt {calibrate,estimate-extrinsics,triangulate}
├── fusion/             # ④ the proposed cycle-aware fusion network   python -m fusion train
│   ├── keypoints/      #    shared 3D-keypoint representation (trial schema, skeleton, body frame, cache)
│   ├── baselines/      #    deterministic matrix + classical baselines   python -m fusion deterministic
│   ├── external/       #    external baselines: model.py = published architectures on our contract (python -m fusion train model=external_*)
│   │                   #                       published/ = the authors' own code, trained per fold (python -m fusion external-published)
│   ├── benchmarks/     #    FreeMan / Unity / Fit3D                      python -m fusion benchmark-*
│   ├── analysis/       #    metrics, reports, cohort statistics          python -m fusion analyze | cohort-cycle
│   └── archive/        #    frozen paper model (rotation_aware)          python -m fusion rotation-aware
├── common/             # shared library: paths, config helpers, MHR70 metadata, CLI dispatcher
└── configs/            # all configuration files, one sub-directory per stage
```

## Installation

```bash
git submodule update --init --recursive
python -m pip install -e ".[analysis,training,test]"
```

### Environment

Every command in this repository is written as a plain `python -m ...` call and
assumes the project conda environment is active (or is run through
`conda run -n <env> ...`). Which environment that is depends on the machine:

| Machine | Environment | Notes |
|---|---|---|
| Lab workstation | `gymnastic` | Full stack, installed with `pip install -e .`. |
| Pegasus / HP260146 | `sam_3d_body` | Used by every `pegasus/*.sh` job script; `direction` also works for fusion training. |

Neither cluster environment has the package installed, so set
`PYTHONPATH=src` there (the job scripts do this). The data root is resolved by
`src/common/paths.py` (see [Data and local assets](#data-and-local-assets)).

### Third-party checkouts

Most upstream repositories are pinned as submodules. Vendored components and local adapters are tracked here.

| Path | Contents |
|---|---|
| `src/pose_estimation/third_party/sam-3d-body` | SAM-3D-Body, pinned as a submodule; imported through the adapter in `pose_estimation`. |
| `src/fusion/external/third_party/{VideoPose3D,CanonPose,MHFormer,MDVPose}` | The published baselines, pinned as submodules and trained in place by `python -m fusion external-published`. |
| `src/fusion/external/third_party/metapose` | MetaPose, vendored rather than pinned (TensorFlow, local patches); see its `VENDORED.md`. |

`git submodule update --init --recursive` (above) fetches all of them. The
baseline submodules are configured with `ignore = untracked`, so the
checkpoints and caches written inside them during a run do not show up as
changes of this repository. Baseline weights live under `local/checkpoints`.

## Commands

Run commands from the repository root:

```bash
# Extract SAM3D-Body keypoints.
python -m pose_estimation run

# Align face/side timelines and segment cycles.
python -m cycle_alignment align

# Estimate per-person camera extrinsics.
python -m pseudo_gt estimate-extrinsics

# Build the triangulated pseudo-reference.
python -m pseudo_gt triangulate

# Run the deterministic fusion matrix.
python -m fusion deterministic --methods avg_body_current

# Train the cycle-aware dual-view fusion model (the active model; Hydra overrides).
python -m fusion train experiment=smoke

# Archived paper model (reproduction only; see src/fusion/archive/README.md).
python -m fusion rotation-aware --help

# Analyze saved sequences.
python -m fusion analyze

# Calibrate cameras.
python -m pseudo_gt calibrate
```

Configuration is grouped by domain under `src/configs/`.

## Reproducing the Scientific Reports manuscript

The manuscript *Markerless field assessment of trunk rotation from two
uncalibrated cameras* evaluates the cycle-aware model v1.2 on five
subject-disjoint folds per dataset
(`src/configs/fusion/folds/{gymnastics,freeman_all40,fit3d}`), seed 0,
50 epochs, phase-normalised two-cycle windows, and per-frame Procrustes-aligned
error (PA-MPJPE) on the 12 joints that every compared method predicts. Every
published method is retrained on each fold; no zero-shot result enters the
main comparison.

The private field recordings and the laboratory recordings show identifiable
participants and are not distributed with this repository; derived keypoint
data are available from the corresponding author on reasonable request, as
stated in the manuscript. FreeMan and Fit3D are obtained from their
maintainers. Figures and LaTeX tables are assembled from the outputs below in
the manuscript package, which is kept outside this repository.

| Manuscript item | Entry point | Details |
|---|---|---|
| Fusion model on the field and public datasets | `python -m fusion train data=<dataset> data.fold_json=src/configs/fusion/folds/<folds>/fold_0N.json`. On Pegasus use `bash pegasus/submit_fusion_5fold.sh <folds>` with `gymnastics`, `freeman_all40` or `fit3d`. | [Cycle-aware fusion](docs/cycle_aware_fusion.md) |
| Table 2, published methods; SI Tables S1, S3, S4 | `python -m fusion external-published {canonpose,metapose,mhformer,videopose3d-trained,mdvpose} --dataset ...`; our checkpoints through the same evaluator: `external-published model`; paired statistics: `external-published compare`; cost: `external-published cost` | [Strict external baselines](docs/research/strict_external_baselines_2026-09-21.md) |
| Table 2, classical fusion rules | `python -m fusion deterministic-protocol` | |
| Table 2, same-view rows; SI Tables S8, S9, S21–S23 | `python -m fusion same-view evaluate ...`, then `python -m fusion same-view report` | [Same-view protocol](docs/research/same_view_protocol_2026-12-14.md) |
| Fig. 2a, SI Table S5 (optical-axis discount) | `python -m fusion external-published alpha` | |
| Fig. 2b, Table 3, SI Table S7 (corruption, module ablations) | Train the [ablation presets](#ablation-studies), then run `python -m fusion external-published corruption`. Use `--checkpoint best` for the six private ablations and their laboratory transfer runs. | [Checkpoint selection](#module-ablations) |
| Fig. 2c, SI Table S6 (real failures, strata) | `python -m fusion external-published analysis --what strata,failures` | |
| Table 4, SI Tables S10–S12 (descriptors at native time) | `python -m fusion external-published analysis --what native-measurement` and `fusion.analysis.native_measurement_report.render_tables` | [FreeMan time scale](#freeman-descriptors) |
| Laboratory validation, Tables 2 and 4, SI Tables S13–S17 | `python -m fusion benchmark-lab {sam3d,cycles,reference,predict,evaluate,analysis,loso,robustness,ablation,paper-tables}` | [Protocol](docs/research/lab_validation_protocol_2026-12-14.md), [original results](docs/research/lab_validation_results_2026-12-15.md), [revised supervised run](#laboratory-reference-supervision) |
| SI Table S18 (two-view reference) | `python -m fusion external-published pseudo-reference` (FreeMan, Fit3D); laboratory: `python -m fusion benchmark-lab analysis bridge` | |
| Cohort section, Fig. 4, SI Tables S19 and S20 | Export the test folds, extract features for four pose sources and fit the cohort models. | [Cohort commands](#cohort-analysis) |

`python -m fusion.analysis.cohort_cycle.layout_sensitivity` refits the cohort
comparison by side-camera layout; it is a post-hoc check that the manuscript
does not report.

`python -m fusion.analysis.project_results` belongs to the archived 70-joint
protocol of an earlier manuscript and does not reproduce these numbers.

### Reproducing the revised tables

The commands below implement the [16 December 2026 corrections](docs/research/presubmission_fixes_2026-12-16.md).
They supersede the transfer commands and reference-supervised results in the
original laboratory report. Run them from the repository root with the data,
folds and trained models available locally. The examples use the sweep names
from the study. The private and FreeMan full models used the historical
`archive/equal_reliability` preset (the reliability head is disabled).
To train them on Pegasus under those names, use:

```bash
SWEEP=gymnastics_v1_1_equal_reliability_5fold_seed0 bash pegasus/submit_fusion_5fold.sh gymnastics archive/equal_reliability
SWEEP=freeman_rep_v1_1_equal_reliability_5fold_seed0 bash pegasus/submit_fusion_5fold.sh freeman_all40 archive/equal_reliability
```

#### FreeMan descriptors

For Table 4 and Tables S10–S12, the FreeMan 30FPS subset uses a nominal
30 Hz clock for descriptors after prediction and interpolation. Model inputs
keep their original timestamps. The full model's mean absolute error for
95th-percentile angular speed is 36.83°/s across 36 participants.

```bash
python -m fusion external-published analysis --dataset freeman \
  --run local/runs/cycle_aware/freeman_rep_v1_1_equal_reliability_5fold_seed0 \
  --what native-measurement --joints comparison12 --output-dir local/runs/sr_20261216/freeman
```

#### Module ablations

For Table 3 and Table S7, `auto` selects the lowest validation loss for
the private full model, its six ablations, single-view retrainings and
laboratory transfer aliases under the study's standard sweep names. Use
`--checkpoint best` explicitly for renamed private runs. For FreeMan, Fit3D
and laboratory leave-one-participant-out models, `auto` selects `final.ckpt`
when available. Explicit `--checkpoint final` always selects the last epoch.
The six ablations below specify `best` to produce the required `_best`
directories. Keep the full-model sweep on `auto` for its unsuffixed directory. Use the same private weights for transfer to the five laboratory
participants. The symlink gives each transfer sweep its own output directory.

```bash
(
  set -eu
  runs=local/runs/cycle_aware
  for preset in pose_only no_film no_cross_view no_long_motion no_short_motion no_phase; do
    run="gymnastics_v1_2_${preset}_5fold_seed0"
    transfer="$runs/lab_transfer_$run"
    if [ ! -e "$transfer" ]; then ln -s "$run" "$transfer"; fi
    test "$transfer" -ef "$runs/$run"
    python -m fusion external-published corruption --dataset gymnastics --run "$runs/$run" \
      --checkpoint best --variants model --levels 0,0.5,1,2 --joints comparison12
    python -m fusion external-published corruption --dataset lab --run "$transfer" \
      --folds-dir src/configs/fusion/folds/lab_transfer \
      --checkpoint best --variants model --levels 0,0.5,1,2 --joints comparison12
  done
)
```

These 12 sweeps produce 48 model summaries in
`local/runs/external_published/corruption/<run>_best/`. Each
`level_*_model.json` records the fold weights in `method.checkpoint_files`.
At level 2, removing the motion branches with FiLM, FiLM alone or cross-view
attention increases mean error by 0.58, 0.54 and 0.43 mm on the private
recordings and by 0.55, 0.63 and 0.73 mm on transfer to the laboratory.

For the separately trained laboratory leave-one-participant-out ablations, keep the default `auto`
and the original run names. Once the full-model and ablation sweeps for both
sets of weights are present, run `python -m fusion benchmark-lab ablation`
to collect the two laboratory sections of Table S7. Missing inputs stop the
collection before any output is written. The residual and six component
rows each require all five paired participants at levels 0, 1 and 2.

#### Laboratory reference supervision

For Tables 2, S13 and S18, the `refsup` variant keeps the reliability head
disabled and trains against the laboratory reference. It reads the private
recipe from `local/runs/cycle_aware/gymnastics_v1_1_equal_reliability_5fold_seed0/fold_01/config.yaml`.
On Pegasus, submit `qsub -v VARIANT=refsup pegasus/benchmark_lab_loso_qsub.sh`
and wait for all five folds to finish. With both references prepared,
score the final epoch (50) against each reference separately.

```bash
run=local/runs/cycle_aware/lab_v1_2_refsup_loso_seed0
python -m fusion external-published model --dataset lab --run "$run" --checkpoint final --joints comparison12
python -m fusion external-published model --dataset lab --run "$run" --checkpoint final --joints comparison12 \
  --override data.options.reference_root=local/runs/lab_validation/comparators/reference_same_source/estimated
```

The five-fold PA-MPJPE is 17.3 ± 2.9 mm against the ten-camera reference.
The 22.0 ± 3.2 mm error against the two-view reference measures consistency
with a reference derived from the same recordings.

#### Cohort analysis

Run these stages from the repository root with `GYMNASTICS_DATA_ROOT` set
to the private data directory. The cohort configuration uses `local/runs`
by default. Set `GYMNASTICS_SHARED_RUN_ROOT` to override its shared input
root. The study export needs a private CSV with `person_id` and `cohort`
columns. The example uses the original mapping for labels only.

```bash
out=local/runs/cohort_cycle/v1_2
python -m fusion.analysis.cohort_cycle.model_export \
  --run local/runs/cycle_aware/gymnastics_v1_1_equal_reliability_5fold_seed0 \
  --cohorts local/runs/cohort_cycle/oof_seed0/oof_provenance.csv --output "$out"
for source in fused face side deterministic; do
  python -m fusion cohort-cycle features --publication-root "$out/publication" \
    --pose-source "$source" --deterministic-root "$out/deterministic" \
    --output-root "$out/features_$source"
done
python -m fusion cohort-cycle analyze --primary-source ours \
  --feature-root "$out/features_fused" --output-root "$out/statistics" \
  --sensitivity-feature "face=$out/features_face" --sensitivity-feature "side=$out/features_side" \
  --sensitivity-feature "deterministic=$out/features_deterministic"
python -m fusion.analysis.cohort_cycle.within_person_report
python -m fusion.analysis.cohort_cycle.within_person_report tables
```

The measurement check for Table S20 also needs the private native-time
results at `local/runs/paper_revision/scientific_reports_20261031/gymnastics/native_measurement/cycles.csv`.
With those results in place, run `python -m fusion.analysis.cohort_cycle.assessment_report`
and repeat with `tables` to generate the table rows.

## Data and local assets

The external dataset root is resolved once in `src/common/paths.py`: set
`GYMNASTICS_DATA_ROOT` to override it, otherwise the first known machine root
that exists is used. Configs interpolate it with `${oc.env:GYMNASTICS_DATA_ROOT}`.

Large or generated local material is kept under the ignored `local/` root:

```text
local/
├── checkpoints/       # model weights
├── calibration_inputs/ # calibration videos
├── runs/              # alignment, fusion, training, and analysis outputs
└── cache/             # local caches and migration backups
```

These files remain on the workstation and are not tracked by Git.

### FreeMan data

FreeMan is a gated Hugging Face dataset of approximately 829 GB compressed.
`benchmark-freeman` downloads it, selects synchronized near-orthogonal camera
pairs of all 40 subjects and runs SAM3D-Body inference. Its original purpose,
evaluating the gymnastics-trained models zero-shot against FreeMan's markerless
multi-view 3D reference, is archived: the manuscript trains every model on the
subject-disjoint folds in `src/configs/fusion/folds/freeman_all40`. That
reference is not independent marker-based motion capture.

```bash
python -m fusion benchmark-freeman inspect
python -m fusion benchmark-freeman download
python -m fusion benchmark-freeman run
```

Downloaded archives, extracted subject workspaces, predictions, and reports all
remain under ignored `local/` paths.

## Cycle-aware dual-view fusion (Architecture v1.2)

`fusion` is a second, self-contained learned fusion
model that treats the repeated-cycle structure of the recorded motion as a
first-class signal. It is trained with PyTorch Lightning, configured with
Hydra, and shares the SAM3D-Body inputs, the canonical body frame, and the
skeleton metadata of the rest of the repository. The long-form description is
in [docs/cycle_aware_fusion.md](docs/cycle_aware_fusion.md).

### Research goal

Two uncalibrated monocular 3D pose estimates of the same person (View A/B)
fail at different joints and different times. The base pose combines the two
views with a calibration-free geometric prior (v1.1: each view's precision is
discounted along its own camera-depth axis, obtained from the view's own
canonicalisation), and the model learns, without any 3D labels, a small
bounded correction on top of that prior, using local motion (velocity) and
cycle-scale motion (phase, periodic recurrence) as the evidence. Since v1.2
(2026-09-25) both views get equal weight: the v1.1 head that learned *how
much to trust each view for every joint at every time step* lost to equal
weights and is switched off (`model=archive/v1_1 loss=archive/v3` restores it).
v1.2 is the final architecture; earlier configs are archived under
`src/configs/fusion/*/archive/`.

### Architecture

```text
View A/B 3D Kpts  [B, T, J, 3]
      ↓
Spatial Transformer            (attention over joints, per frame)      -> F_pose
      +
Short Temporal Transformer     (local band, ~0.25 cycle, per joint)    -> F_short
      +
Long Temporal Transformer      (whole window + phase encoding)         -> F_long
      ↓
Motion Fusion                  F_motion = MLP([F_short ; F_long])
      ↓
FiLM                           H = (1 + γ(F_motion)) · F_pose + β(F_motion)
      ↓
Motion-Guided A/B
      ↓
Bidirectional Cross-Attention  H_A <-> H_B (same frame, over joints)
      ↓
(Joint-Wise Reliability)       v1.1 only; v1.2: w_A = w_B = 1/2
      ↓
Depth-Aware Pose Fusion        Λ_v = w_v (I − α d_v d_vᵀ),  P_base = (Λ_A+Λ_B)⁻¹(Λ_A P_A + Λ_B P_B)
                               (original inputs, α = 0.8 fixed; zero parameters in v1.2)
      ↓
Residual Refinement            P_hat = P_base + ΔP,  ΔP = 0.25 tanh(MLP([½(C_A+C_B) ; |C_A−C_B| ; P_base]))
      ↓
Final 3D Pose
```

Both views go through the *same* encoder weights; the model is symmetric
under swapping the views.

### Project structure

```text
src/fusion/
├── skeleton.py           common joint set (mhr70 / mhr70_major), bones, mirrors
├── sample.py             DualViewSample + FusionBatch contracts, canonicalisation
├── phase.py              cycle phase, phase normalisation, phase encoding, cycle estimation
├── velocity.py           physical velocity from timestamps
├── outputs.py            PoseFusionOutput dataclass
├── modules/              spatial / short / long transformers, motion fusion, FiLM,
│                         cross-view attention, reliability, depth-aware fusion, residual
├── model.py              CycleAwareFusionModel + CycleAwareModelConfig (ARCHITECTURE_VERSION)
├── losses.py             recovery (v3), cross-cycle (v2), periodicity, symmetry, residual objectives
├── corruptions.py        joint/distal masks, noise, depth drift, frame dropouts
├── metrics.py            Procrustes / translation aligned MPJPE
├── data/                 base DataModule, windows, sample cache, and one adapter per
│                         dataset (gymnastics, freeman, unity, fit3d) plus synthetic
├── lightning_module.py   training / validation / test / predict steps
└── train.py              Hydra entry point (`python -m fusion train`)
src/configs/fusion/      Hydra groups: model, data, loss, corruption, trainer, optimizer, experiment
tests/fusion/        unit and integration tests
```

### Dataset interface

Every adapter returns `DualViewSample` objects: two `[T, J, 3]` views in the
pelvis-centred canonical body frame, `[T, J]` validity masks, strictly
increasing physical timestamps, optional complete-cycle ranges, and an
optional reference pose (evaluation only). The shared windowing code turns
samples into `[B, T, J, ·]` batches; the model never sees dataset-specific
structure.

| Adapter | Source | Cycles + middles (precomputed) | Reference |
|---|---|---|---|
| `gymnastics` | rotation-aware person cache or SAM3D + split-cycle records | `alignment_record_<id>.json` (`python -m cycle_alignment align`, middles via `python -m cycle_alignment cycles private`) | triangulated pseudo-reference |
| `freeman` | SAM3D cache of the FreeMan benchmark | `local/runs/cycle_records/freeman` (`python -m cycle_alignment cycles freeman`) | `keypoints3d_optim` (COCO17) |
| `unity` | Unity manifest + SAM3D camera cache | `local/runs/cycle_records/unity` (`python -m cycle_alignment cycles unity`) | native 3D (Unity22) |
| `fit3d` | Fit3D release + the external SAM3D cache (`python -m fusion benchmark-fit3d`) | `local/runs/cycle_records/fit3d` (`python -m cycle_alignment cycles fit3d`; bounds are the release's repetition annotations) | multi-view fitted 3D (25 joints, metres) |
| `synthetic` | generated in memory | exact | generating motion |

Cycle detection (cycle start = right-wrist azimuth crossing, middle =
turn-around extremum) lives entirely in `cycle_alignment`; the training
package only reads the record files, so run the `align cycles` step before
training:

```bash
python -m cycle_alignment cycles private      # adds "mid" to the 137 records
python -m cycle_alignment cycles freeman      # local/runs/cycle_records/freeman
python -m cycle_alignment cycles unity        # local/runs/cycle_records/unity
python -m cycle_alignment cycles fit3d        # local/runs/cycle_records/fit3d
python -m cycle_alignment cycles index        # unified tree + index.json + README.md
```

### Configuration

Hydra composes `src/configs/fusion/config.yaml` with the groups `model`,
`data`, `loss`, `corruption`, `trainer`, `optimizer`, and the optional
`experiment` presets. Every command-line argument is an override:

```bash
python -m fusion train print_config=true data=freeman
```

### Training

```bash
# Smoke run on synthetic data (CPU, seconds).
python -m fusion train experiment=smoke

# Private data, fold 1 of the manuscript's five subject-disjoint folds.
python -m fusion train data=gymnastics data.fold_json=src/configs/fusion/folds/gymnastics/fold_01.json

# FreeMan, fold 1 of the five folds over all 40 subjects
# (cycle records from `python -m cycle_alignment cycles freeman`).
python -m fusion train data=freeman data.fold_json=src/configs/fusion/folds/freeman_all40/fold_01.json

# Unity direction-transfer fold.
python -m fusion train data=unity data.options.fold=right_to_left

# Fit3D (prepare once: select the view pair, then the repetition records).
python -m fusion benchmark-fit3d select-views
python -m cycle_alignment cycles fit3d
python -m fusion train data=fit3d data.fold_json=src/configs/fusion/folds/fit3d/fold_01.json
```

Outputs (resolved config, CSV logs, checkpoints, `result.json`) are written
below `local/runs/cycle_aware/<run_name>`.

Objectives (loss v4, final): smooth-L1 recovery toward the equal-weight
depth-aware rule on the clean views (on synthetically corrupted joints this is
the recovery target) plus an L1 leash on the residual, `L_rec + 0.01 L_res`.
Earlier objectives (v1 recovery, v2 cross-cycle / periodicity / symmetry, v3
with the reliability cross-entropy) are archived under
`src/configs/fusion/loss/archive/`. See [docs/cycle_aware_fusion.md](docs/cycle_aware_fusion.md).

Cross-validation (5 folds, single seed, 50 epochs is the fixed protocol):
`folds_dir=src/configs/fusion/folds/gymnastics` runs the folds sequentially;
on the cluster use the job scripts in `pegasus/` (one gpu job per fold) and
`python -m fusion.summarize <sweep_dir>` afterwards.

### Testing

```bash
python -m pytest tests/fusion -q
```

### Ablation studies

Each module has a Hydra switch under `model.*` and a ready-made preset under
`src/configs/fusion/experiment/`:

```bash
python -m fusion train data=gymnastics experiment=no_film
python -m fusion train data=gymnastics model.cross_view.enabled=false
```

Module-ablation presets of the final v1.2 model: `no_film`, `no_cross_view`,
`no_short_motion`, `no_long_motion`, `no_phase`, `pose_only`; plus
`full_skeleton` and `full_context` (long-term context = whole sequence).
`equal_reliability` and `no_residual` were v1.1 ablations and are archived
(`experiment=archive/...`): v1.2 already has equal weights, and v1.2 without
the residual is the closed-form rule. The long-term context is
`num_cycles` (0.5, 1, 2, ... or `null` for the full sequence).

## Repository boundaries

- `src/`: active project-owned Python code.
- `tests/`: tests mirroring the active package.
- `src/configs/`: runtime configuration grouped by domain.
- `docs/`: current workflow, module, and runbook documentation.
- `pegasus/`: NQSV job scripts for the cluster (one per stage family); see `pegasus/README.md`.
- `paper/scientific_report_initial/`: the Scientific Reports submission package. `paper` is a
  git-ignored link to `../paper` (outside the repository since 2026-12-14); generated builds
  are not part of the Python package.

## Verification

```bash
python -m pytest -q
python -m compileall -q src
```

Unity integration tests skip when their local dataset, prediction cache
or archived weights are absent. Synthetic tests still run.

Additional workflow documentation:

- [Pipeline and runbook](docs/pipeline.md) (Chinese)
- [Module map](docs/modules.md)
- [Cycle-aware fusion](docs/cycle_aware_fusion.md) (the active model)
- [Triangulation](docs/triangulation.md)
- [docs/research/](docs/research/) protocols and results of the analyses cited above

## License

Apache License 2.0. See [LICENSE](LICENSE).

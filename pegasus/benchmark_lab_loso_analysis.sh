#!/bin/bash
# Laboratory validation with the leave-one-participant-out models (deviations log 20-21 of
# docs/research/lab_validation_protocol_2026-12-14.md). CPU only, about 40 minutes; run from the
# repository root after the training jobs of pegasus/benchmark_lab_loso_qsub.sh and
# pegasus/external_trained_qsub.sh (DATASET=lab) have finished:
#
#   bash pegasus/benchmark_lab_loso_analysis.sh 2>&1 | tee local/runs/lab_validation/joblogs/loso_analysis.log
#
# Inputs, cycles and references are those of the transfer analysis (pegasus/benchmark_lab_analysis.sh);
# only the model that predicts each take changes. Descriptor results go to local/runs/lab_validation_loso,
# the per-frame pose errors of every method to local/runs/lab_validation/results/loso.
set -euo pipefail
export PYTHONPATH="$PWD/src"
export GYMNASTICS_DATA_ROOT="${GYMNASTICS_DATA_ROOT:-/work/HP260146/chenkaixu/TrunkRotation_SciRep/Gymnastics_PyTorch_data}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export HF_HUB_OFFLINE=1
PY=/home/SKIING/chenkaixu/miniconda3/envs/sam_3d_body/bin/python
SHIFTS="-10 -5 -2 -1 1 2 5 10"
BASE=local/runs/lab_validation
OUT=local/runs/lab_validation_loso
LAB="$PY -m fusion benchmark-lab"
EXT="$PY -m fusion external-published"
SAME_SOURCE="data.options.reference_root=$BASE/comparators/reference_same_source/estimated"   # loso.SAME_SOURCE_OVERRIDE

PART="${PART:-all}"   # pose | descriptors | all (the descriptors need only the label-free laboratory models)

if [[ "$PART" != descriptors ]]; then
# --- per-frame pose errors of every row of the main table (12 comparison joints)
for sweep in lab_v1_1_equal_reliability_loso_seed0 lab_v1_1_equal_reliability_loso_matched_seed0 lab_v1_2_refsup_loso_seed0; do
  [ -d "local/runs/cycle_aware/$sweep" ] || continue
  $EXT model --dataset lab --run "local/runs/cycle_aware/$sweep" --joints comparison12 --device cpu
done
$EXT model --dataset lab --run local/runs/cycle_aware/lab_v1_1_equal_reliability_loso_seed0 --joints comparison12 --variant rule --device cpu
$LAB loso same-view
$LAB loso same-view --same-source
# the trained rows against the same-source reference of the same takes
$EXT model --dataset lab --run local/runs/cycle_aware/lab_v1_1_equal_reliability_loso_seed0 --joints comparison12 --device cpu --override "$SAME_SOURCE"
$EXT canonpose --dataset lab --stage evaluate --mode canonical_average --joints comparison12 --device cpu --override "$SAME_SOURCE"
for method in mhformer mdvpose videopose3d-trained; do
  $EXT "$method" --dataset lab --stage evaluate --mode procrustes_average --joints comparison12 --device cpu --override "$SAME_SOURCE"
done
$EXT model --dataset lab --run local/runs/cycle_aware/lab_v1_2_refsup_loso_seed0 --joints comparison12 --device cpu --override "$SAME_SOURCE"
$LAB loso report
fi

if [[ "$PART" != pose ]]; then
# --- descriptors: the pipeline of the transfer analysis with the laboratory models
mkdir -p "$OUT/results"
for name in inputs_field inputs_packaged cycles reference_gt; do
  [ -e "$OUT/$name" ] || ln -s "$(realpath "$BASE/$name")" "$OUT/$name"
done
for name in sync_estimation gt_noise input_check geometry exploratory_line_decomposition comparators loso; do   # no fold model involved, or collected above
  [ -e "$OUT/results/$name" ] || ln -s "$(realpath "$BASE/results/$name")" "$OUT/results/$name"
done
P="--output $OUT"
$LAB predict $P --source field --models loso
$LAB evaluate $P --name field
$LAB predict $P --source packaged --models loso
$LAB evaluate $P --name packaged
for shift in $SHIFTS; do
  $LAB predict $P --source field --side-shift "$shift" --models loso
done
$LAB analysis $P sync-sensitivity --shifts $SHIFTS
$LAB analysis $P bridge
$LAB analysis $P length-sensitivity   # post hoc
$LAB analysis $P bias-structure       # post hoc
$LAB report $P --figure-dir docs/figures/lab_loso
fi

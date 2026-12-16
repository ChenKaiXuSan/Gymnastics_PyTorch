#!/bin/bash
# Leave-one-participant-out training of the cycle-aware model on the laboratory takes
# (fusion.benchmarks.lab.loso; post hoc, deviations log 20 of the lab validation protocol).
#
#   qsub -v VARIANT=label_free pegasus/benchmark_lab_loso_qsub.sh
#   qsub -v VARIANT=label_free_matched,FOLDS=fold_01 pegasus/benchmark_lab_loso_qsub.sh
#
# VARIANT  label_free | refsup | label_free_matched | only_a | only_b   (required)
#          ablation_<preset> with preset = pose_only | no_film | no_cross_view | no_long_motion | no_short_motion | no_phase
#          (module ablations of the paper's Table 3, protocol item 27)
# FOLDS    "::"-separated fold names (default: all five)
#
# The trained baselines run through pegasus/external_trained_qsub.sh with DATASET=lab, e.g.
#   qsub -v METHOD=mhformer,DATASET=lab,EXTRA=--mode::procrustes_average::--joints::comparison12 pegasus/external_trained_qsub.sh
#   qsub -v METHOD=canonpose,DATASET=lab,EXTRA=--mode::canonical_average::--joints::comparison12 pegasus/external_trained_qsub.sh
# Scores and the table afterwards (CPU is enough):
#   python -m fusion external-published model --dataset lab --run local/runs/cycle_aware/<sweep> --joints comparison12 [--variant rule] --device cpu
#   python -m fusion benchmark-lab loso report
#
#PBS -A HP260146
#PBS -q gen_S
#PBS -l gpunum_job=1
#PBS -l elapstim_req=03:00:00
#PBS -b 1
#PBS -N lab_loso
#PBS -j o

set -u
REPO="${REPO:-/work/HP260146/chenkaixu/TrunkRotation_SciRep/Gymnastics_PyTorch}"
cd "$REPO" || exit 1
: "${VARIANT:?VARIANT must be passed via qsub -v}"
FOLDS="${FOLDS:-fold_01::fold_02::fold_03::fold_04::fold_05}"
export PYTHONPATH="$REPO/src"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export GYMNASTICS_DATA_ROOT=/work/HP260146/chenkaixu/TrunkRotation_SciRep/Gymnastics_PyTorch_data
ENVBIN=/home/SKIING/chenkaixu/miniconda3/envs/sam_3d_body/bin
export PATH="$ENVBIN:$PATH"
echo "[lab_loso] host=$(hostname) variant=$VARIANT folds=$FOLDS start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "[lab_loso] nvidia-smi unavailable"
status=0
for fold in ${FOLDS//::/ }; do
  echo "[lab_loso] $VARIANT $fold start=$(date -Is)"
  "$ENVBIN/python" -u -m fusion benchmark-lab loso train --variant "$VARIANT" --fold "$fold"
  status=$?
  [ $status -ne 0 ] && break
done
echo "[lab_loso] exit=$status end=$(date -Is)"
exit $status

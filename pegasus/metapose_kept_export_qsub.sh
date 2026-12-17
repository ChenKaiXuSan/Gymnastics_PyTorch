#!/bin/bash
# MetaPose stage 2: export the test predictions again from the solver saved after
# the last kept stage, then evaluate (docs/research/metapose_kept_stage_export_2026-12-17.md).
#
#   qsub -v DATASET=gymnastics pegasus/metapose_kept_export_qsub.sh
#
# DATASET  gymnastics | freeman | fit3d   (required)
# LOSSES   stage-2 objectives, "::"-separated (default ts::fwd). They share
#          opt_<fold>, so they run one after the other in a single job.
# REPO     checkout to run (default: the main working tree)
#
#PBS -A HP260146
#PBS -q gen_S
#PBS -l gpunum_job=1
#PBS -l elapstim_req=02:00:00
#PBS -b 1
#PBS -N mp_kept
#PBS -j o

set -u
REPO="${REPO:-/work/HP260146/chenkaixu/TrunkRotation_SciRep/Gymnastics_PyTorch}"
cd "$REPO" || exit 1
: "${DATASET:?DATASET must be passed via qsub -v}"
LOSSES="${LOSSES:-ts::fwd}"
export PYTHONPATH="$REPO/src"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export GYMNASTICS_DATA_ROOT=/work/HP260146/chenkaixu/TrunkRotation_SciRep/Gymnastics_PyTorch_data
ENVBIN=/home/SKIING/chenkaixu/miniconda3/envs/sam_3d_body/bin
export PATH="$ENVBIN:$PATH"
echo "[mp_kept] host=$(hostname) dataset=$DATASET losses=$LOSSES start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "[mp_kept] nvidia-smi unavailable"
run() {
  echo "[mp_kept] $* start=$(date -Is)"
  "$ENVBIN/python" -m fusion external-published metapose --dataset "$DATASET" "$@"
}
status=0
for loss in ${LOSSES//::/ }; do
  run --stage predict --checkpoint-source kept --loss "$loss" || { status=$?; break; }
  run --stage evaluate --loss "$loss" --joints all || { status=$?; break; }
  run --stage evaluate --loss "$loss" --joints comparison12 || { status=$?; break; }
done
echo "[mp_kept] exit=$status end=$(date -Is)"
exit $status

#!/bin/bash
# Laboratory validation: SAM3D-Body on the two portrait cameras of one take
# (the private stage-1 stack on the upright original frames).
#
#   qsub -A HP260146 -q gen_S -b 1 -l gpunum_job=1 -v SUBJECT=9001 pegasus/benchmark_lab_sam3d_qsub.sh
#
# SUBJECT (required): lab subject id (9001..9005, 9102); see
#   src/fusion/benchmarks/lab/takes.py.
# LIMIT (optional): only the first N rows of each view (smoke test).
# Existing per-frame files are skipped, so resubmitting resumes.
#
#PBS -A HP260146
#PBS -q gen_S
#PBS -l gpunum_job=1
#PBS -l elapstim_req=04:00:00
#PBS -b 1
#PBS -N lab_sam3d
#PBS -j o

set -u
REPO="${REPO:-/work/HP260146/chenkaixu/TrunkRotation_SciRep/Gymnastics_PyTorch}"
cd "$REPO" || exit 1

: "${SUBJECT:?SUBJECT (lab subject id) must be passed via qsub -v}"
EXTRA=()
if [ -n "${LIMIT:-}" ]; then
  EXTRA=(--limit "$LIMIT")
fi

export PYTHONPATH="$REPO/src"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export GYMNASTICS_DATA_ROOT=/work/HP260146/chenkaixu/TrunkRotation_SciRep/Gymnastics_PyTorch_data

echo "[lab_sam3d] host=$(hostname) subject=$SUBJECT limit=${LIMIT:-none} start=$(date -Is)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "[lab_sam3d] nvidia-smi unavailable"

ENVBIN=/home/SKIING/chenkaixu/miniconda3/envs/sam_3d_body/bin
export PATH="$ENVBIN:$PATH"
"$ENVBIN/python" -m fusion benchmark-lab sam3d --source field --subjects "$SUBJECT" "${EXTRA[@]}"
status=$?

echo "[lab_sam3d] subject=$SUBJECT exit=$status end=$(date -Is)"
exit $status

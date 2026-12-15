#!/bin/bash
# Laboratory validation: everything after the SAM3D inputs (CPU only, about
# 40 minutes on eight threads). Run from anywhere:
#
#   bash pegasus/benchmark_lab_analysis.sh
#
# Stages (protocol: docs/research/lab_validation_protocol_2026-12-14.md):
#   check -> cycles (field inputs) -> 10-camera reference -> predictions of the
#   five fold models (field, packaged, shifted side view) -> scoring ->
#   same-source reference, synchronisation, reference noise, geometry -> tables
# Output: local/runs/lab_validation/ (logs in joblogs/analysis_*.log).

set -eu
REPO="${REPO:-/work/HP260146/chenkaixu/TrunkRotation_SciRep/Gymnastics_PyTorch}"
cd "$REPO"
export PYTHONPATH="$REPO/src"
export GYMNASTICS_DATA_ROOT=/work/HP260146/chenkaixu/TrunkRotation_SciRep/Gymnastics_PyTorch_data
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
PY=/home/SKIING/chenkaixu/miniconda3/envs/sam_3d_body/bin/python
FFMPEG="${FFMPEG:-/home/SKIING/chenkaixu/miniconda3/envs/qwen/bin/ffmpeg}"
SHIFTS="-10 -5 -2 -1 1 2 5 10"
LAB="$PY -m fusion benchmark-lab"

$LAB sam3d --source field --check
$LAB cycles --source field
$LAB reference
$LAB predict --source field
$LAB evaluate --name field
$LAB predict --source packaged
$LAB evaluate --name packaged
$LAB analysis sync-estimation --ffmpeg "$FFMPEG" &
sync_pid=$!
for shift in $SHIFTS; do
  $LAB predict --source field --side-shift "$shift"
done
$LAB analysis sync-sensitivity --shifts $SHIFTS
$LAB analysis bridge
$LAB analysis gt-noise
$LAB analysis geometry
$LAB analysis input-check
$LAB analysis line-decomposition   # exploratory, not part of the protocol
$LAB analysis length-sensitivity   # post hoc
$LAB analysis bias-structure       # post hoc
$LAB analysis comparators          # post hoc: label-free rows of the main table (CanonPose, MetaPose stage 1 need their envs)
wait "$sync_pid"
$LAB report

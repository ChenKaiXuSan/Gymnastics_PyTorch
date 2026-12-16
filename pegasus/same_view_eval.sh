#!/bin/bash
#PBS -A HP260146
#PBS -q gen_S
#PBS -l gpunum_job=1
#PBS -l elapstim_req=00:30:00
#PBS -b 1
#PBS -j o
set -euo pipefail
cd "$REPO"
export PYTHONPATH="$REPO/src" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export GYMNASTICS_DATA_ROOT="$REPO/../Gymnastics_PyTorch_data"
export GYMNASTICS_DERIVED_ROOT=/work/HP260146/chenkaixu/derived/normal_camera
export GYMNASTICS_PUBLIC_DATASETS_ROOT=/work/HP260146/chenkaixu/public_datasets
export PATH="/home/SKIING/chenkaixu/miniconda3/envs/sam_3d_body/bin:$PATH"
python -u -m fusion same-view evaluate --dataset "$DATA" --fold "$FOLD" --kind "$KIND"

#!/bin/bash
# Evaluation only, existing checkpoints; WHAT=strata or native-measurement.
# qsub -v WHAT=strata pegasus/paper_sr_revision_qsub.sh
#PBS -A HP260146
#PBS -q gen_S
#PBS -l gpunum_job=1
#PBS -l elapstim_req=03:00:00
#PBS -b 1
#PBS -N sr_eval
#PBS -j o
set -euo pipefail
cd "${PBS_O_WORKDIR:?submit from the repository root}"
export PATH=/home/SKIING/chenkaixu/miniconda3/envs/sam_3d_body/bin:$PATH
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
WHAT="${WHAT:-strata}"
OUT="${OUT:-local/runs/paper_revision/scientific_reports_20261031}"
datasets=(gymnastics freeman fit3d)
runs=(gymnastics_v1_1_equal_reliability_5fold_seed0 freeman_rep_v1_1_equal_reliability_5fold_seed0 fit3d_v1_2_5fold_seed0)
for i in 0 1 2; do
    dataset="${datasets[$i]}"
    mkdir -p "$OUT/$dataset"
    python -u -m fusion external-published analysis --dataset "$dataset" \
        --run "local/runs/cycle_aware/${runs[$i]}" --what "$WHAT" \
        --joints comparison12 --device cuda --output-dir "$OUT/$dataset" \
        > "$OUT/$dataset/$WHAT.log" 2>&1
done

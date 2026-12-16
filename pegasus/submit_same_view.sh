#!/bin/bash
# Explicit jobs only. Each invocation records accepted IDs to avoid accidental resubmission.
# bash pegasus/submit_same_view.sh train freeman a 1 2 3 4 5
# bash pegasus/submit_same_view.sh eval freeman frozen 1 2 3 4 5
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo"
stage=${1:?train or eval}
data=${2:?dataset}
source_id=${3:?a or b for training, frozen or trained for evaluation}
shift 3
case "$data" in
  gymnastics) folds=gymnastics; tag=g; limit=00:40:00 ;;
  fit3d) folds=fit3d; tag=t; limit=00:55:00 ;;
  freeman) folds=freeman_all40; tag=f; limit=01:50:00 ;;
  *) exit 2 ;;
esac
root="$repo/local/runs/same_view"
mkdir -p "$root/joblogs"
for num in "$@"; do
  [[ "$num" =~ ^[1-5]$ ]] || exit 2
  fold=fold_0$num
  label="${stage}_${data}_${source_id}_${fold}"
  request="$root/joblogs/$label.request"
  if [[ -s "$request" ]]; then echo "Already submitted $label"; continue; fi
  vars="REPO=$repo,DATA=$data,FOLD=$fold"
  if [[ "$stage" == train && "$source_id" =~ ^[ab]$ ]]; then
    sweep="${data}_v1_2_only_${source_id}_5fold_seed0"
    test ! -e "$repo/local/runs/cycle_aware/$sweep/$fold"
    args="data.single_source=$source_id::data.cycle_target.enabled=false::test_after_fit=false::trainer.accelerator=gpu"
    # Avoid a race when two jobs both see an empty cache after the private data move.
    if [[ "$data" == gymnastics ]]; then args+="::data.cache_dir=null"; fi
    if [[ "$data" == fit3d ]]; then
      args+="::data.options.dataset_root=/work/HP260146/chenkaixu/public_datasets/multiview_human/Fit3D"
      args+="::data.options.sam3d_derived_root=/work/HP260146/chenkaixu/derived/normal_camera/sam3d_fit3d"
    fi
    vars+=",SWEEP=$sweep,FOLDS_DIR=src/configs/fusion/folds/$folds,OVERRIDES=$args,SEED=0,EPOCHS=50"
    script=pegasus/fusion_fold_qsub.sh
  elif [[ "$stage" == eval && "$source_id" =~ ^(frozen|trained)$ ]]; then
    limit=00:15:00
    vars+=",KIND=$source_id"
    script=pegasus/same_view_eval.sh
  else exit 2; fi
  echo "$label"
  qsub -A HP260146 -q gen_S -l "elapstim_req=$limit" -N "sv${stage:0:1}$tag${source_id:0:1}$num" \
    -o "$root/joblogs/$label.log" -v "$vars" "$script" | tee "$request"
done

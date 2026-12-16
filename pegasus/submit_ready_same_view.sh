#!/bin/bash
# Queue one evaluation per pair of finished single-source training runs.
# Re-running after more models finish skips previously submitted jobs.
set -euo pipefail
cd "$(dirname "$0")/.."
for data in gymnastics fit3d freeman; do
  for n in 1 2 3 4 5; do
    [[ ! -s local/runs/same_view/joblogs/eval_${data}_trained_fold_0${n}.request ]] || continue
    finished=0
    for view in a b; do
      if [[ -s local/runs/cycle_aware/${data}_v1_2_only_${view}_5fold_seed0/fold_0${n}/result.json ]]; then
        finished=$((finished + 1))
      fi
    done
    if [[ $finished == 2 ]]; then
      bash pegasus/submit_same_view.sh eval "$data" trained "$n"
    fi
  done
done

#!/usr/bin/env bash
set -euo pipefail
acceptance_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
dataset=$1
gpu=$2
checkout=${3:-repo}
keeper=/var/tmp/syx-a800-keeper/keeperctl
exec >>"$acceptance_dir/$dataset.runner.log" 2>&1
date --iso-8601=seconds
hostname
"$keeper" status "$gpu" >"$acceptance_dir/$dataset.gpu_before.json"
set +e
"$keeper" train "$gpu" -- flock -n "/tmp/syx-pan-gpu-${gpu}.lock" \
  env CUDA_VISIBLE_DEVICES="$gpu" bash "$acceptance_dir/run_dataset.sh" "$dataset" "$checkout"
return_code=$?
sleep 5
"$keeper" status "$gpu" >"$acceptance_dir/$dataset.gpu_after.json"
date --iso-8601=seconds
printf '%s\n' "$return_code" >"$acceptance_dir/$dataset.exit_code"
exit "$return_code"

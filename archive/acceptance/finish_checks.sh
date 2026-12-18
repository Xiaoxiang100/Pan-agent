#!/usr/bin/env bash
set -euo pipefail

acceptance_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
auto_root=/m2v_model/shengyu03/syx/auto_research
keeper=/var/tmp/syx-a800-keeper/keeperctl
revision=820b16f04eda4ba73ad9a581dcf82224bae51eb4
model_tree=7c0527c1b81a466b0be201ba464dc269f19f5ef1
metrics_tree=f10a1e86ea06367d88df93723b160ce83b3cfeb3

snapshot_original() {
  local original
  original=$(readlink -f "$auto_root/work/astra")
  local -a git_source=(env GIT_CONFIG_GLOBAL="$acceptance_dir/source-git.cfg" git -C "$original" --no-optional-locks)
  for tag in final final-gf2 final-wv3; do
    "${git_source[@]}" rev-parse "$tag^{commit}" "$tag:models"
  done
  "${git_source[@]}" status --porcelain
  sha256sum "$original/FINAL.md" "$original/reports/gf2/FINAL.md" "$original/reports/wv3/FINAL.md" \
    "$original/runs/w23-orbit8-mix/checkpoints/bestPSNR.pth" "$original/runs/gf2/short01/checkpoints/bestPSNR.pth" \
    "$original/runs/wv3/r2_short20/checkpoints/bestPSNR.pth"
}

snapshot_gpu() {
  /opt/conda/bin/python3 -B - "$acceptance_dir" "$keeper" "$1" "$2" <<'PY'
import json
import pathlib
import subprocess
import sys

root, keeper, dataset, gpu = sys.argv[1:]
root = pathlib.Path(root)
if dataset == "wv2":
    checkout = root / "repo"
    runs = [checkout / "runs" / "scene_300"]
elif dataset == "gf2":
    checkout = root / "repo_gf2"
    runs = [checkout / "runs/gf2" / name for name in ("scene_300", "scene_short20")]
else:
    raise ValueError(dataset)

previous_pids = []
owned_training_pids = []
for run in runs:
    status = run / "status.json"
    if not status.is_file():
        continue
    process_id = json.loads(status.read_text()).get("pid")
    if not process_id:
        continue
    previous_pids.append(process_id)
    try:
        working_directory = (pathlib.Path("/proc") / str(process_id) / "cwd").readlink()
    except FileNotFoundError:
        continue
    if working_directory.resolve() == checkout.resolve():
        owned_training_pids.append(process_id)

sample = json.loads(subprocess.check_output([keeper, "status", gpu], text=True))[gpu]
print(json.dumps({
    "dataset": dataset,
    "gpu": gpu,
    "recorded_training_pids": previous_pids,
    "owned_training_pids_still_alive": owned_training_pids,
    "keeper_status": sample,
}, indent=2))
PY
}

case "${1:-}" in
  --original) snapshot_original; exit ;;
  --gpu) snapshot_gpu "$2" "$3"; exit ;;
  "") ;;
  *) echo "Usage: bash finish_checks.sh" >&2; exit 2 ;;
esac

cd "$acceptance_dir"
for dataset in wv2 gf2; do
  if [[ ! -s $dataset.exit_code ]]; then
    echo "Waiting for $dataset.exit_code" >&2
    exit 2
  fi
done

snapshot_original > original_source.after.txt
diff -u original_source.before.txt original_source.after.txt

for checkout in "$acceptance_dir/repo" "$acceptance_dir/repo_gf2"; do
  test "$(git -C "$checkout" rev-parse HEAD)" = "$revision"
  test "$(git -C "$checkout" rev-parse final-wv3^{commit})" = "$revision"
  test "$(git -C "$checkout" rev-parse HEAD:models)" = "$model_tree"
  test "$(git -C "$checkout" rev-parse HEAD:newpan)" = "$metrics_tree"
  test -z "$(git -C "$checkout" --no-optional-locks status --porcelain)"
done

snapshot_gpu wv2 GPU-128e9136-5685-fbee-591e-7fcec03710d2 > wv2.gpu_verified.json
"$auto_root/operator/ssh/scripts/remote" \
  "bash '$acceptance_dir/finish_checks.sh' --gpu gf2 GPU-03a7f4c9-6842-03e3-6c34-e3a3115dde08" > gf2.gpu_verified.json

/opt/conda/bin/python3 -B - <<'PY'
import json
from pathlib import Path
for dataset in ("wv2", "gf2"):
    status = json.loads(Path(f"{dataset}.gpu_verified.json").read_text())
    assert not status["owned_training_pids_still_alive"], status
    exit_code = int(Path(f"{dataset}.exit_code").read_text())
    keeper = status["keeper_status"]
    mode = keeper["mode"]
    if keeper["business_nvml_pids"] or keeper["cooperative"] or keeper["training_lock_held"]:
        print(f"{dataset}: our training processes exited with code {exit_code}. GPU has a subsequent workload or reservation ({mode}).")
    else:
        print(f"{dataset}: our training processes exited with code {exit_code}. GPU returned to the keeper ({mode}).")
PY

temporary_result=$(mktemp "$acceptance_dir/verified_results.XXXXXX")
trap 'rm -f "$temporary_result"' EXIT
/opt/conda/bin/python3 -B "$acceptance_dir/verify_result.py" > "$temporary_result"
mv "$temporary_result" "$acceptance_dir/verified_results.json"
echo "Verified metrics and weights: $acceptance_dir/verified_results.json"

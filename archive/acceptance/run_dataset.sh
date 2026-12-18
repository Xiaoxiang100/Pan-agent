#!/usr/bin/env bash
set -euo pipefail

acceptance_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
dataset=$1
checkout=${2:-repo}
auto_root=/m2v_model/shengyu03/syx/auto_research
python="$auto_root/runtime/python/bin/python"
model=tide_orbit8_scene
revision=820b16f04eda4ba73ad9a581dcf82224bae51eb4
main=scene_300
short=scene_short20

case "$dataset" in
  wv2) learning_rate=0.0004; minimum_rate=0.000001 ;;
  gf2) learning_rate=0.0005; minimum_rate=0.0000001 ;;
  *) echo "Unknown dataset $dataset" >&2; exit 2 ;;
esac

cd "$acceptance_dir/$checkout"
test "$(git rev-parse HEAD)" = "$revision"
test -z "$(git status --porcelain)"
test "$(git rev-parse HEAD:models)" = 7c0527c1b81a466b0be201ba464dc269f19f5ef1
test "$(git rev-parse HEAD:newpan)" = f10a1e86ea06367d88df93723b160ce83b3cfeb3
set -x
"$python" -B -u run.py train --dataset "$dataset" --model "$model" --run "$main" \
  --epochs 300 --batch-size 4 --workers 0 --seed 123 --lr "$learning_rate" --eta-min "$minimum_rate" \
  --weight-decay 0.000001 --clip-norm 1.0 --eval-every 5 --optimizer adamw \
  --loss model --augmentation none --device cuda:0
if [[ $dataset == gf2 ]]; then
  best_epoch=$("$python" -B -c 'import json; print(json.load(open("runs/gf2/scene_300/status.json"))["best_epoch"])')
  if (( best_epoch < 300 )); then
    "$python" -B -u run.py train --dataset gf2 --run "$short" --resume "$main"
  else
    echo "GF2 main best checkpoint at epoch 300. Short resume skipped."
  fi
fi
test "$(git rev-parse HEAD)" = "$revision"
test -z "$(git status --porcelain)"

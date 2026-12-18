#!/usr/bin/env bash
set -euo pipefail
source_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
target=/var/tmp/syx-a800-keeper
host=$(hostname -s)
case "$host" in
    rack-wlf2-ge26-26)
        cid=79ae20e81048888c7af72d5cc5dabbf3b9411144d95687a255bed5df8f5be8cc
        python=/usr/bin/python3
        gpus=(GPU-128e9136-5685-fbee-591e-7fcec03710d2)
        ;;
    rack-wlf2-ge26-176)
        cid=c8fbf4a57d1b844e0ecabe910cc9ee1c0cfdaabfcb6c85336f32c8f1de60b9a9
        python=/opt/conda/bin/python3
        gpus=(GPU-d8bbd066-af6a-9ee7-8eff-1de1b53ddc25 GPU-03a7f4c9-6842-03e3-6c34-e3a3115dde08)
        ;;
    *)
        printf 'This keeper was configured for ge26-26 and ge26-176.\n' >&2
        exit 1
        ;;
esac
grep -Fq "cri-containerd-${cid}.scope" /proc/self/cgroup
if /usr/bin/tmux -L syx-a800-keeper has-session -t '=syx-a800-keeper' 2>/dev/null; then
    printf 'Stop the existing keeper before updating its files.\n' >&2
    exit 1
fi
install -d -m 0700 "$target"
install -m 0600 "$source_dir/keeper.py" "$target/keeper.py"
"$python" -B -c '
import json, sys
host, cid, *gpus = sys.argv[1:]
print(json.dumps(dict(host=host, cid=cid, gpus=gpus), indent=2))
' "$host" "$cid" "${gpus[@]}" > "$target/node.json"
touch "$target/supervisor.lock"
for gpu in "${gpus[@]}"; do
    touch "$target/$gpu.worker.lock" "$target/$gpu.handoff.lock" "$target/$gpu.cooperative.lock"
done
printf '#!/bin/sh\nexport PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1\nexec %s -B %s/keeper.py "$@"\n' \
    "$python" "$target" > "$target/keeperctl"
chmod 0700 "$target/keeperctl"
"$target/keeperctl" doctor

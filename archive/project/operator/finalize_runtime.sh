#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
base=$(pwd -P)
[[ $(hostname -s) == rack-wlf2-ge26-176 ]]
for name in gemini astra; do
  r="$base/rooms/$name"
  [[ -f "$r/.runtime-ready" ]]
  # Torch cu118 runs with the host 535 user-mode driver, which needs no live host procfs.
  libs="$r/usr/lib/x86_64-linux-gnu"
  torchlibs=/opt/env/lib/python3.10/site-packages/torch/lib
  ln -sfn "$torchlibs/libnvrtc-672ee683.so.11.2" "$libs/libnvrtc.so"
  ln -sfn "$torchlibs/libnvrtc-builtins.so.11.8" "$libs/libnvrtc-builtins.so.11.8"
  for lib in cuda nvidia-ptxjitcompiler nvidia-ml; do
    f="lib$lib.so.535.129.03"
    if [[ -f "/usr/lib/x86_64-linux-gnu/$f" ]]; then
      cp -n "/usr/lib/x86_64-linux-gnu/$f" "$libs/$f"
      ln -sfn "$f" "$libs/lib$lib.so.1"; ln -sfn "$f" "$libs/lib$lib.so"
    fi
  done
  for f in /sys/devices/system/cpu/online /sys/devices/system/cpu/possible /proc/stat /proc/sys/vm/mmap_min_addr /proc/devices; do
    mkdir -p "$r${f%/*}"; cat "$f" > "$r$f"
  done
  mkdir -p "$r/proc/self"; touch "$r/proc/self/maps"
  for ds in wv2 gf2 wv3; do
    for split in train128 test128; do
      cmp "$base/inputs/${ds^^}_data/${split}_order.txt" "$r/data/$ds/${split}_order.txt"
    done
    ln -sfnT "../../data/$ds" "$r/work/$name/$ds"
  done
done

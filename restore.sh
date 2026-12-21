#!/usr/bin/env bash
# Run in a fresh location using GitHub CLI or pre-downloaded release assets.
set -euo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd)"
dest="${1:-pan-restored}"
assets="${2:-pan-download}"
if [[ -e "$dest" || -L "$dest" ]]; then echo "请选择一个尚不存在的恢复目录。"; exit 1; fi
mkdir -p "$assets"
assets="$(cd "$assets" && pwd)"
if [[ ! -f "$assets/paired.tar.zst.000" ]]; then
  gh release download auto-research-20261221 --repo Xiaoxiang100/Pan-agent --dir "$assets" --skip-existing
fi
(cd "$assets" && sha256sum --check --quiet "$here/SHA256SUMS")
mkdir "$dest"
cd "$dest"
for name in paired isowave; do
  echo "Restoring $name"
  while read -r hash part; do
    if [[ $part == "$name".tar.zst.[0-9][0-9][0-9] ]]; then cat "$assets/$part"; fi
  done < "$here/SHA256SUMS" | zstd -dc | tar --no-same-owner -xf -
  sha256sum --check --quiet "$assets/$name.sha256"
done
python3 "$here/relocate.py" "$assets"
for agent in astra gemini; do
  git -C "auto_research/work/$agent" fsck --full
  git -C "auto_research/work/$agent" log -1 --oneline
done
echo "文件校验通过，已恢复到 $PWD"

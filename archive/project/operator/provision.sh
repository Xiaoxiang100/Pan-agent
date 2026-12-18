#!/bin/bash
# Run as operator on the two-card host. Re-running preserves all workspace files.
set -euo pipefail
cd "$(dirname "$0")/.."
base=$(pwd -P)
[[ $(hostname -s) == rack-wlf2-ge26-176 && $(id -u) == 0 ]]
mkdir -p "$base/rooms"
chmod 700 "$base/rooms"
for agent in gemini astra; do
  root="$base/rooms/$agent"
  if [[ $agent == gemini ]]; then uid=41751; minor=4; else uid=41752; minor=5; fi
  /opt/conda/bin/python -B "$base/operator/prepare_data.py" --room "$agent"
  if [[ -f "$root/.runtime-ready" ]]; then continue; fi
  mkdir -p "$root"/{usr/bin,usr/lib64,usr/lib/x86_64-linux-gnu,dev/shm,etc,proc/driver/nvidia/gpus,sys,home/agent,opt/env/bin,data,tmp,etc/ssl/certs,work}
  chmod 755 "$root"
  ln -sfn usr/bin "$root/bin"; ln -sfn usr/lib "$root/lib"; ln -sfn usr/lib64 "$root/lib64"
  install -m 755 /lib64/ld-linux-x86-64.so.2 "$root/usr/lib64/"
  # Build the public interpreter and data tree from immutable read-only files.
  cp -al "$base/runtime/python/lib" "$root/opt/env/"
  cp -L "$base/runtime/python/bin/python3.10" "$root/opt/env/bin/python3.10"
  ln -sfn python3.10 "$root/opt/env/bin/python"; ln -sfn python3.10 "$root/opt/env/bin/python3"
  if find "$root/opt/env" "$root/data" -type f -perm /022 -print -quit | grep -q .; then
    echo "Read-only runtime or source data has a writable file" >&2; exit 1
  fi
  # Copy distro tools and their system dependencies without host configuration or homes.
  copylib() { local src=$1 dst="$root/usr/lib/x86_64-linux-gnu/"; [[ -f "$dst${src##*/}" ]] || cp -L "$src" "$dst"; }
  binaries=(bash sh env git ls cat find head tail mkdir cp mv rm touch date sleep nohup timeout tee ps sort uniq wc cut sed awk grep diff patch xargs sha256sum tar gzip chmod readlink stat basename dirname du pwd id tr printf test true false kill ln whoami less more vi dd realpath file nano mktemp)
  liblist=$(mktemp); trap 'rm -f "$liblist"' EXIT
  for bin in "${binaries[@]}"; do
    [[ -f /usr/bin/$bin ]] || continue
    cp -L "/usr/bin/$bin" "$root/usr/bin/$bin"
    ldd "/usr/bin/$bin" >> "$liblist" 2>/dev/null || true
  done
  for file in /usr/lib/x86_64-linux-gnu/lib{cuda,nvidia-ml,nvidia-ptxjitcompiler,nvidia-nvvm,GL,GLX,GLdispatch,glib-2.0,gthread-2.0,gomp,gcc_s,pthread,dl,rt,m,util,resolv,nss_dns,z,crypt,numa}.so.*; do
    [[ -f $file ]] || continue; copylib "$file"; ldd "$file" >> "$liblist" 2>/dev/null || true
  done
  ldd "$root/opt/env/lib/python3.10/site-packages/cv2/cv2.abi3.so" >> "$liblist" 2>/dev/null || true
  ldd "$root/opt/env/bin/python3.10" >> "$liblist" || true
  while read -r lib; do copylib "$lib"; done < <(awk '/=> \/(usr\/)?lib/{print $3}' "$liblist" | sort -u)
  # ldd on Python packages can resolve local bundled libraries. Those live in /opt/env.
  cp -L /etc/ssl/certs/ca-certificates.crt "$root/etc/ssl/certs/"
  cp /etc/{hosts,resolv.conf,nsswitch.conf} "$root/etc/"
  printf 'root:x:0:0:operator:/root:/bin/false\nagent:x:%s:%s:research:/home/agent:/bin/bash\n' "$uid" "$uid" > "$root/etc/passwd"
  printf 'root:x:0:\nagent:x:%s:\n' "$uid" > "$root/etc/group"
  for dev in null zero random urandom nvidiactl nvidia-uvm nvidia-uvm-tools "nvidia$minor"; do
    [[ -e "$root/dev/$dev" ]] && continue
    mknod -m 666 "$root/dev/$dev" c "$((16#$(stat -c %t "/dev/$dev")))" "$((16#$(stat -c %T "/dev/$dev")))"
  done
  for f in version params registry; do cat "/proc/driver/nvidia/$f" > "$root/proc/driver/nvidia/$f"; done
  for card in /proc/driver/nvidia/gpus/*; do
    if grep -Eq "Device Minor:[[:space:]]+$minor$" "$card/information"; then
      mkdir -p "$root$card"; cat "$card/information" > "$root$card/information"
    fi
  done
  cat /proc/cpuinfo > "$root/proc/cpuinfo"; cat /proc/meminfo > "$root/proc/meminfo"
  install -d -m 700 -o "$uid" -g "$uid" "$root/work/$agent" "$root/home/agent" "$root/tmp" "$root/dev/shm"
  /sbin/ldconfig -r "$root" 2>/dev/null
  touch "$root/.runtime-ready"
done

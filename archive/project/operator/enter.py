#!/usr/bin/env python3
"""Operator-only launcher. The external model client supplies no host environment."""
import ctypes
import os
from pathlib import Path
import socket
import sys

from prepare_data import COUNTS, GROUPS

ROOMS = {
    "gemini": (41751, "GPU-d8bbd066-af6a-9ee7-8eff-1de1b53ddc25"),
    "astra": (41752, "GPU-03a7f4c9-6842-03e3-6c34-e3a3115dde08"),
}


def main():
    name, *command = sys.argv[1:]
    uid, uuid = ROOMS[name]
    root = Path(__file__).resolve().parents[1] / "rooms" / name
    if os.geteuid() or socket.gethostname().split(".")[0] != "rack-wlf2-ge26-176":
        sys.exit("Use the operator entry on ge26-176.")
    if not (root / ".runtime-ready").is_file():
        sys.exit("Room runtime incomplete")
    sec = ctypes.CDLL("libseccomp.so.2")
    sec.seccomp_init.restype = ctypes.c_void_p
    sec.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    sec.seccomp_load.argtypes = [ctypes.c_void_p]
    filt = sec.seccomp_init(0x7fff0000)
    # Inference is handled by the client; room commands only need local files/devices.
    for call in [b"connect", b"sendto", b"sendmsg", b"sendmmsg",
                 b"ptrace", b"process_vm_readv", b"process_vm_writev", b"keyctl",
                 b"add_key", b"request_key", b"bpf", b"perf_event_open", b"io_uring_setup"]:
        nr = sec.seccomp_syscall_resolve_name(call)
        if nr >= 0 and sec.seccomp_rule_add(filt, 0x00050001, nr, 0):
            sys.exit("Failed to configure room restriction")
    # The native NVIDIA driver binds a local AF_UNIX socket during cuInit.
    # Restrict socket creation to that family; the connection restrictions above still apply.
    class Comparison(ctypes.Structure):
        _fields_ = [("arg", ctypes.c_uint), ("op", ctypes.c_uint),
                    ("a", ctypes.c_uint64), ("b", ctypes.c_uint64)]
    rule_array = sec.seccomp_rule_add_array
    rule_array.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint,
                           ctypes.POINTER(Comparison)]
    condition = Comparison(0, 1, socket.AF_UNIX, 0)  # SCMP_CMP_NE
    if rule_array(filt, 0x00050001, sec.seccomp_syscall_resolve_name(b"socket"),
                  1, ctypes.byref(condition)):
        sys.exit("Failed to restrict network address families")
    libc = ctypes.CDLL(None, use_errno=True)
    os.umask(0o077)
    os.chroot(root)
    os.chdir("/work/" + name)
    dataset = os.environ.get("PAN_DATASET", "wv2")
    if dataset not in COUNTS:
        sys.exit("Unknown satellite")
    os.setgroups([GROUPS[dataset]] if dataset in GROUPS else [])
    os.setgid(uid)
    os.setuid(uid)
    if libc.prctl(38, 1, 0, 0, 0) or sec.seccomp_load(filt):
        sys.exit("Failed to restrict child process")
    os.closerange(3, 1048576)
    env = dict(PAN_DATASET=dataset, HOME="/home/agent", USER="agent", LOGNAME="agent", TERM="xterm-256color",
               PATH="/opt/env/bin:/usr/bin", LD_LIBRARY_PATH="/opt/env/lib:/usr/lib/x86_64-linux-gnu",
               CUDA_VISIBLE_DEVICES=uuid, CUDA_DEVICE_ORDER="PCI_BUS_ID",
               LANG="C.UTF-8", TMPDIR="/tmp", PYTHONDONTWRITEBYTECODE="1",
               PYTHONUNBUFFERED="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="4",
               OMP_NUM_THREADS="4", CUBLAS_WORKSPACE_CONFIG=":4096:8",
               GIT_CONFIG_NOSYSTEM="1", GIT_AUTHOR_NAME="Research", GIT_AUTHOR_EMAIL="research@localhost",
               GIT_COMMITTER_NAME="Research", GIT_COMMITTER_EMAIL="research@localhost")
    if "PAN_PROPOSAL_END" in os.environ:
        env["PAN_PROPOSAL_END"] = os.environ["PAN_PROPOSAL_END"]
    cmd = command or ["/bin/bash"]
    os.execvpe(cmd[0], cmd, env)


if __name__ == "__main__":
    main()

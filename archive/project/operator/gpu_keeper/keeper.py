#!/usr/bin/env python3
"""Local A800 utilization and memory keeper. Training always takes priority."""

import argparse
import ctypes as C
import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import re
import shlex
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass

ROOT = Path(__file__).resolve().parent
SESSION = "syx-a800-keeper"
MIB = 1 << 20
CHUNK = 64 * MIB
SLACK = 384 * MIB
MIN_FREE = 16 * 1024 * MIB
UTIL_FLOOR = 10
MEM_FLOOR = 5
MEM_TARGET = 5.5
IDLE_MEM_TARGET = 6.25
BUSY_GRACE = 5
IDLE_GRACE = 3
POLL = 0.2
STATUS_MAX_AGE = 2


class DriverError(RuntimeError):
    pass


def bind(lib, name, *argtypes):
    function = getattr(lib, name)
    function.argtypes = argtypes
    function.restype = C.c_int

    def checked(*args):
        result = function(*args)
        if result:
            raise DriverError(f"{name} returned {result}")

    return checked


class NvMemory(C.Structure):
    _fields_ = [("version", C.c_uint)] + [
        (name, C.c_ulonglong) for name in ("total", "reserved", "free", "used")]


class NvUtil(C.Structure):
    _fields_ = [(name, C.c_uint) for name in ("gpu", "memory")]


class NvProcess(C.Structure):
    _fields_ = [("pid", C.c_uint), ("used", C.c_ulonglong)]


@dataclass
class Sample:
    total: int
    free: int
    used: int
    util: int
    apps: dict


class Nvml:
    def __init__(self, gpu):
        lib = self.lib = C.CDLL("libnvidia-ml.so.1")
        bind(lib, "nvmlInit_v2")()
        self.device = C.c_void_p()
        bind(lib, "nvmlDeviceGetHandleByUUID", C.c_char_p, C.POINTER(C.c_void_p))(
            gpu.encode(), C.byref(self.device))
        gpu_name = C.create_string_buffer(128)
        bind(lib, "nvmlDeviceGetName", C.c_void_p, C.c_void_p, C.c_uint)(
            self.device, gpu_name, len(gpu_name))
        self.name = gpu_name.value.decode()
        if "A800" not in self.name:
            raise DriverError(f"Expected A800 on {gpu}, got {self.name}")
        self.mem_info = bind(lib, "nvmlDeviceGetMemoryInfo_v2", C.c_void_p, C.POINTER(NvMemory))
        self.util_info = bind(lib, "nvmlDeviceGetUtilizationRates", C.c_void_p, C.POINTER(NvUtil))
        self.app_queries = []
        for kind in ("Compute", "Graphics"):
            # The 535 driver on ge26-26 returns a 32-byte v3 entry, unlike the
            # current header. The v1 symbol has the same validated ABI on both nodes.
            function = getattr(lib, f"nvmlDeviceGet{kind}RunningProcesses")
            function.argtypes = [C.c_void_p, C.POINTER(C.c_uint), C.POINTER(NvProcess)]
            function.restype = C.c_int
            self.app_queries.append(function)

    def apps(self):
        processes = {}
        for query in self.app_queries:
            count = C.c_uint(64)
            entries = (NvProcess * count.value)()
            result = query(self.device, C.byref(count), entries)
            if result:
                raise DriverError(f"{query.__name__} returned {result}")
            for entry in entries[:count.value]:
                if not entry.pid or entry.used == 2**64 - 1:
                    raise DriverError(f"Invalid NVML process record for PID {entry.pid}")
                processes[entry.pid] = max(entry.used, processes.get(entry.pid, 0))
        return processes

    def sample(self):
        memory, util = NvMemory(), NvUtil()
        memory.version = (2 << 24) | C.sizeof(NvMemory)
        self.mem_info(self.device, C.byref(memory))
        self.util_info(self.device, C.byref(util))
        # Match nvidia-smi's memory.used. Firmware reservation is a separate metric.
        used = memory.total - memory.free - memory.reserved
        return Sample(memory.total, memory.free, used, util.gpu, self.apps())


PTX = b"""
.version 7.0
.target sm_80
.address_size 64
.visible .entry keeper_tick(.param .u64 dwell) {
    .reg .u64 begin, elapsed, now, limit;
    .reg .pred more;
    ld.param.u64 limit, [dwell];
    mov.u64 begin, %clock64;
loop:
    mov.u64 now, %clock64;
    sub.u64 elapsed, now, begin;
    setp.lt.u64 more, elapsed, limit;
    @more bra loop;
    ret;
}
"""


class Cuda:
    def __init__(self, gpu):
        lib = self.lib = C.CDLL("libcuda.so.1")
        bind(lib, "cuInit", C.c_uint)(0)
        dev = C.c_int()
        bind(lib, "cuDeviceGet", C.POINTER(C.c_int), C.c_int)(C.byref(dev), 0)
        uuid = C.create_string_buffer(16)
        bind(lib, "cuDeviceGetUuid", C.c_void_p, C.c_int)(uuid, dev)
        if uuid.raw.hex() != gpu.removeprefix("GPU-").replace("-", "").lower():
            raise DriverError(f"CUDA device does not match {gpu}")
        self.device = dev
        self.context = C.c_void_p()
        self.module = C.c_void_p()
        self.kernel = C.c_void_p()
        self.blocks = []
        self.alloc = bind(lib, "cuMemAlloc_v2", C.POINTER(C.c_uint64), C.c_size_t)
        self.free = bind(lib, "cuMemFree_v2", C.c_uint64)
        self.destroy = bind(lib, "cuCtxDestroy_v2", C.c_void_p)
        self.attr = bind(lib, "cuDeviceGetAttribute", C.POINTER(C.c_int), C.c_int, C.c_int)
        self.sync = bind(lib, "cuCtxSynchronize")
        self.launch = bind(lib, "cuLaunchKernel", C.c_void_p, *([C.c_uint] * 7),
                           C.c_void_p, C.c_void_p, C.c_void_p)
        bind(lib, "cuCtxCreate_v2", C.POINTER(C.c_void_p), C.c_uint, C.c_int)(
            C.byref(self.context), 4, dev)

    @property
    def padding(self):
        return len(self.blocks) * CHUNK

    def add(self):
        ptr = C.c_uint64()
        self.alloc(C.byref(ptr), CHUNK)
        self.blocks.append(ptr)

    def shrink(self, target):
        while self.padding > target:
            self.free(self.blocks[-1])
            self.blocks.pop()

    def clear(self):
        self.destroy(self.context)
        self.blocks.clear()

    def prepare_tick(self):
        if not self.kernel:
            bind(self.lib, "cuModuleLoadData", C.POINTER(C.c_void_p), C.c_char_p)(
                C.byref(self.module), PTX)
            bind(self.lib, "cuModuleGetFunction", C.POINTER(C.c_void_p), C.c_void_p, C.c_char_p)(
                C.byref(self.kernel), self.module, b"keeper_tick")
            self.sms = C.c_int()
            self.attr(C.byref(self.sms), 16, self.device)  # Multiprocessor count.

    def tick(self):
        cycles = C.c_uint64(3_000_000)
        params = (C.c_void_p * 1)(C.addressof(cycles))
        self.launch(self.kernel, self.sms.value, 1, 1, 32, 1, 1, 0, None, params, None)
        self.sync()


class IdleObserver:
    """Keep slow local NVML calls off the idle CUDA launch thread.

    Only used after the idle context has been identified. Ownership, handoff
    acknowledgement and business allocations always use synchronous samples.
    """
    MAX_AGE = .35

    def __init__(self, nvml):
        self.nvml = nvml
        self.active = threading.Event()
        self.latest = None
        threading.Thread(target=self.poll, daemon=True).start()

    def poll(self):
        while True:
            self.active.wait()
            try:
                sample = self.nvml.sample()
                self.latest = (time.monotonic(), sample)
            except (OSError, DriverError, ValueError):
                self.latest = None
            time.sleep(.01)

    def read(self):
        latest = self.latest
        if latest and time.monotonic() - latest[0] < self.MAX_AGE:
            return latest[1]
        return None

    def alone(self, owner):
        sample = self.read()
        return sample is not None and set(sample.apps) == {owner}


class Gate:
    """Use a fresh stable client set after every handoff or bad sample."""

    def __init__(self):
        self.signature = None
        self.since = 0

    def mode(self, now, apps, unexplained, reservation, blocked):
        observed = frozenset(apps) if apps or not unexplained else None
        if blocked or observed is None or (reservation and not observed):
            self.signature = None
            return blocked or ("reserved" if reservation else "unidentified")
        if observed != self.signature:
            self.signature = observed
            self.since = now
        if observed:
            return "memory_only" if now - self.since >= BUSY_GRACE else "business_warmup"
        return "idle_keeper" if now - self.since >= IDLE_GRACE else "idle_wait"


def desired_padding(sample, own, current, target_percent=MEM_TARGET):
    external = max(0, sample.used - own)
    context = max(0, own - current)
    need = math.ceil(sample.total * (target_percent / 100)) - external - context
    return min(6 * 1024 * MIB, max(0, -(-need // CHUNK) * CHUNK))


def identify_owner(before, initial, challenge, restored):
    """Verify the same new NVML PID responds to both allocation changes."""
    old = set(before)
    new = set(initial) - old
    if len(new) != 1 or any(set(apps) != old | new
                            for apps in (initial, challenge, restored)):
        raise DriverError("NVML CUDA context creation had ambiguous PID ownership")
    pid = new.pop()
    delta = (challenge[pid] - initial[pid]) / MIB
    if abs(delta - CHUNK / MIB) > 2:
        raise DriverError(f"NVML observed a {delta:g} MiB allocation change, expected 64 MiB")
    if restored[pid] != initial[pid]:
        raise DriverError("NVML did not observe reversal of the keeper's allocation")
    return pid


def pid_binding(nvml, cuda, before):
    # A small first allocation ensures the CUDA context is visible to NVML.
    cuda.add()
    initial = nvml.apps()
    cuda.add()
    challenge = nvml.apps()
    cuda.shrink(CHUNK)
    return identify_owner(before, initial, challenge, nvml.apps())


@dataclass
class Hour:
    start: int
    covered: float = 0
    gpu_seconds: float = 0
    both_seconds: float = 0


class Hourly:
    def __init__(self):
        self.current = self.previous = self.last = None

    def update(self, now, sample):
        hour = int((now + 8 * 3600) // 3600) * 3600 - 8 * 3600
        if self.current is None or self.current.start != hour:
            self.previous, self.current = self.current, Hour(hour)
        if self.last is not None:
            before, util, both = self.last
            if 0 < now - before < 2:
                elapsed = now - max(before, hour)
                self.current.covered += elapsed
                self.current.gpu_seconds += elapsed * util
                self.current.both_seconds += elapsed * both
                if before < hour and self.previous is not None:
                    elapsed = hour - before
                    self.previous.covered += elapsed
                    self.previous.gpu_seconds += elapsed * util
                    self.previous.both_seconds += elapsed * both
        memory_percent = sample.used / sample.total * 100
        self.last = now, sample.util, sample.util > UTIL_FLOOR and memory_percent > MEM_FLOOR

    def report(self):
        result = []
        for hour in (self.previous, self.current):
            if hour and hour.covered:
                tz = datetime.timezone(datetime.timedelta(hours=8))
                result.append({
                    "hour_beijing": datetime.datetime.fromtimestamp(hour.start, tz).isoformat(),
                    "coverage_seconds": round(hour.covered, 1),
                    "utilization_average": round(hour.gpu_seconds / hour.covered, 1),
                    "both_thresholds_percent": round(100 * hour.both_seconds / hour.covered, 1),
                })
        return result


def config():
    settings = json.loads((ROOT / "node.json").read_text())
    cgroups = Path("/proc/self/cgroup").read_text()
    cid = set(re.findall(r"cri-containerd-([a-f0-9]{64})\.scope", cgroups))
    if cid != {settings["cid"]} or socket.gethostname().split(".")[0] != settings["host"]:
        raise RuntimeError("Node hostname or full container ID does not match the installed config")
    return settings


def endpoint(gpu):
    return "\0" + SESSION + "." + gpu


def serve_status(gpu, state, ready):
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(endpoint(gpu))
        listener.listen(8)
        ready.set()
        while True:
            try:
                sock, _ = listener.accept()
                with sock:
                    sock.settimeout(0.3)
                    creds = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12)
                    if struct.unpack("3i", creds)[1] == os.geteuid():
                        sock.sendall(json.dumps(state[0]).encode() + b"\n")
            except OSError:
                continue


def status(gpu):
    with socket.socket(socket.AF_UNIX) as conn:
        conn.settimeout(0.6)
        conn.connect(endpoint(gpu))
        data = conn.makefile("rb").readline(65536)
    return json.loads(data)


def pause_file(gpu):
    return ROOT / f"{gpu}.PAUSE"


def handoff_lock(gpu):
    return ROOT / f"{gpu}.handoff.lock"


def cooperative_lock(gpu):
    return ROOT / f"{gpu}.cooperative.lock"


def lock_held(path):
    with path.open("r") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def training_reserved(gpu):
    # The experiment shell keeps FD 9 locked across training and scoring.
    # proc locks can omit inherited locks or show overlayfs' backing inode.
    # Inspect the actual holder without trying to acquire the experiment lock.
    path = f"/tmp/syx-pan-gpu-{gpu}.lock"
    if not os.path.exists(path):
        return False
    with os.scandir("/proc") as processes:
        for process in processes:
            if not process.name.isdecimal():
                continue
            try:
                if os.readlink(f"{process.path}/fd/9") == path:
                    info = (Path(process.path) / "fdinfo/9").read_text()
                    if any(line.startswith("lock:") and " FLOCK " in line
                           for line in info.splitlines()):
                        return True
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                continue
    return False


def stopping():
    return (ROOT / "STOP").exists()


def blocked(gpu):
    if stopping():
        return "stopped"
    if pause_file(gpu).exists():
        return "paused"
    if lock_held(handoff_lock(gpu)) and not lock_held(cooperative_lock(gpu)):
        return "handoff"
    return None


def worker(gpu, parent):
    libc = C.CDLL(None, use_errno=True)
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) or os.getppid() != parent:
        raise RuntimeError("Could not bind CUDA worker lifetime to the local supervisor")
    lock = (ROOT / f"{gpu}.worker.lock").open("r")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    state, ready = [{}], threading.Event()
    threading.Thread(target=serve_status, args=(gpu, state, ready), daemon=True).start()
    if not ready.wait(2):
        raise RuntimeError("Could not start GPU status socket")
    gate, hourly = Gate(), Hourly()
    observer = None
    cuda = nvml = owner = None
    attempts_after = 0
    kernel_count = 0
    next_tick = 0
    duty = .25
    last_feedback = 0
    mode = "starting"
    last_foreign = None
    pending_release = None
    last_error = None
    while not stopping():
        now = time.monotonic()
        error = None
        sample = None
        foreign = {}
        reservation = False
        block = None
        release_for = None
        try:
            block = blocked(gpu)
            reservation = training_reserved(gpu)
            if nvml is None:
                nvml = Nvml(gpu)
                if socket.gethostname().split(".")[0] == "rack-wlf2-ge26-26":
                    observer = IdleObserver(nvml)
            cached = (observer.read() if observer and observer.active.is_set()
                      and mode == "idle_keeper" and cuda and not block and not reservation else None)
            sample = cached or nvml.sample()
            if pending_release not in sample.apps:
                pending_release = None
            if cuda and owner not in sample.apps:
                raise DriverError("Keeper CUDA context no longer has a verified NVML PID")
            foreign = {pid: used for pid, used in sample.apps.items() if pid != owner}
            own = sample.apps.get(owner, 0)
            unexplained = not foreign and (sample.used - own > 64 * MIB or (not cuda and sample.util > 0))
            mode = gate.mode(now, foreign, unexplained, reservation, block)
            if observer and mode != "idle_keeper":
                observer.active.clear()
            if cuda and (mode not in ("memory_only", "idle_keeper")
                         or (last_foreign is not None and last_foreign != set(foreign))):
                release_for = owner
                cuda.clear()
                cuda = owner = None
            last_foreign = set(foreign)
            current = cuda.padding if cuda else 0
            target = desired_padding(sample, own, current,
                                     IDLE_MEM_TARGET if mode == "idle_keeper" else MEM_TARGET)
            # If external memory already satisfies the floor, retain no CUDA context.
            if mode == "memory_only" and sample.used - own >= sample.total * MEM_TARGET / 100:
                target = 0
                if cuda:
                    release_for = owner
                    cuda.clear()
                    cuda = owner = None
            if mode in ("memory_only", "idle_keeper") and now >= attempts_after:
                if cuda and sample.free < MIN_FREE:
                    release_for = owner
                    cuda.clear()
                    cuda = owner = None
                    attempts_after = now + 15
                elif (not cuda and target and sample.free > MIN_FREE + target
                      and not release_for and not pending_release):
                    if (set(nvml.apps()) != set(sample.apps) or blocked(gpu)
                            or (mode == "idle_keeper" and training_reserved(gpu))):
                        raise DriverError("GPU activity changed immediately before CUDA allocation")
                    cuda = Cuda(gpu)
                    owner = pid_binding(nvml, cuda, sample.apps)
                if cuda:
                    if cuda.padding > target + SLACK:
                        cuda.shrink(target)
                    elif cuda.padding < target:
                        if sample.free > MIN_FREE + target - cuda.padding:
                            # Bound the ramp and recheck ownership between batches.
                            for _ in range(min(12, (target - cuda.padding) // CHUNK)):
                                cuda.add()
            if observer and mode == "idle_keeper" and cuda:
                observer.active.set()
            if mode == "idle_keeper" and cuda and time.monotonic() - last_feedback >= 1:
                if sample.util < UTIL_FLOOR + 10:
                    duty = min(.35, duty + .02)
                elif sample.util > UTIL_FLOOR + 14:
                    duty = max(.19, duty - .01)
                last_feedback = time.monotonic()
            elif mode != "idle_keeper":
                duty = .25
            if release_for:
                sample = nvml.sample()
            hourly.update(time.time(), sample)
        except (DriverError, OSError, ValueError) as exc:
            error = str(exc)
            mode = "error"
            attempts_after = now + 15
            gate.signature = None
            hourly.last = None
            if cuda:
                release_for = owner
                cuda.clear()
                cuda = owner = None
        if release_for:
            pending_release = release_for if sample and release_for in sample.apps else None
        utc = time.time()
        if error:
            last_error = {"sample_utc": utc, "message": error}
        state[0] = {
            "idle_observer": bool(observer and observer.active.is_set()),
            "policy": "training-first-v2", "cooperative": lock_held(cooperative_lock(gpu)),
            "gpu": gpu, "hostname": socket.gethostname(), "worker_pid": os.getpid(),
            "sample_monotonic": time.monotonic(), "sample_utc": utc, "mode": mode,
            "training_lock_held": reservation, "block": block, "error": error,
            "last_error": last_error,
            "released": bool(block and sample and not cuda and not error and not pending_release),
            "business_nvml_pids": sorted(foreign), "keeper_nvml_pid": owner,
            "kernel_count": kernel_count, "padding_mib": cuda.padding // MIB if cuda else 0,
            "keeper_total_mib": sample.apps.get(owner, 0) // MIB if sample else None,
            "used_mib": sample.used // MIB if sample else None,
            "total_mib": sample.total // MIB if sample else None,
            "util_percent": sample.util if sample else None,
            "hourly": hourly.report(),
        }
        until = now + POLL
        while cuda and mode == "idle_keeper" and time.monotonic() < until:
            time.sleep(max(0, min(next_tick, until) - time.monotonic()))
            if time.monotonic() >= until:
                break
            # Observe foreign contexts and both launch locks before every burst.
            try:
                cuda.prepare_tick()
                if blocked(gpu) or training_reserved(gpu):
                    break
                if observer:
                    if not observer.alone(owner):
                        time.sleep(.01)
                        break
                elif set(nvml.apps()) != {owner}:
                    break
                started = time.monotonic()
                cuda.tick()
                kernel_count += 1
                end = time.monotonic()
                next_tick = end + max(.003, (end - started) * (1 / duty - 1))
            except (DriverError, OSError):
                # Exit this worker and let the local supervisor reopen a clean context.
                cuda.clear()
                raise
        else:
            time.sleep(max(0, until - time.monotonic()))
    if cuda:
        cuda.clear()


def stop_process(proc):
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def daemon(settings):
    lock = (ROOT / "supervisor.lock").open("r")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    processes = {}
    try:
        while not stopping():
            for gpu in settings["gpus"]:
                proc, started = processes.get(gpu, (None, 0))
                if proc is not None and proc.poll() is None:
                    if time.monotonic() - started < 25:
                        continue
                    try:
                        if time.monotonic() - status(gpu)["sample_monotonic"] < 8:
                            continue
                    except (OSError, KeyError, ValueError):
                        pass
                    stop_process(proc)
                processes[gpu] = (subprocess.Popen(
                    [sys.executable, "-B", __file__, "worker", gpu, str(os.getpid())],
                    cwd=ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL), time.monotonic())
            time.sleep(1)
    finally:
        for proc, _ in processes.values():
            stop_process(proc)


def tmux(*args, check=True, quiet=False):
    return subprocess.run(["/usr/bin/tmux", "-L", SESSION, *args], check=check,
                          stderr=subprocess.DEVNULL if quiet else None)


def start():
    if tmux("has-session", "-t", f"={SESSION}", check=False, quiet=True).returncode == 0:
        if stopping():
            raise RuntimeError("Stop is in progress. Wait for this tmux session to exit first")
        return
    (ROOT / "STOP").unlink(missing_ok=True)
    python = shlex.quote(sys.executable)
    keeper = shlex.quote(str(ROOT / "keeper.py"))
    stop = shlex.quote(str(ROOT / "STOP"))
    directory = shlex.quote(str(ROOT))
    command = (f"cd {directory}; export PYTHONDONTWRITEBYTECODE=1 CUDA_CACHE_DISABLE=1; "
               f"while [ ! -e {stop} ]; do {python} -B {keeper} daemon; sleep 2; done")
    tmux("new-session", "-d", "-s", SESSION, "/bin/bash", "-c",
         f"{command} >/dev/null 2>&1")


def wait_released(gpus, reasons):
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline:
        live = False
        try:
            live = all((item := status(gpu))["block"] in reasons and item["released"]
                       and time.monotonic() - item["sample_monotonic"] < STATUS_MAX_AGE
                       for gpu in gpus)
        except (OSError, KeyError, ValueError):
            pass
        if live:
            return
        time.sleep(.2)
    raise RuntimeError(f"No current GPU release acknowledgment for {', '.join(gpus)}")


def stop(gpus):
    (ROOT / "STOP").touch()
    timeout = time.monotonic() + 25
    while time.monotonic() < timeout:
        locks = [ROOT / "supervisor.lock", *(ROOT / f"{gpu}.worker.lock" for gpu in gpus)]
        if not any(lock_held(lock) for lock in locks):
            return
        time.sleep(.2)
    raise RuntimeError("A keeper process is still holding its local lock")


def handoff(gpu, command, detached, cooperative=False):
    with handoff_lock(gpu).open("r") as lock:
        for attempt in range(4):
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if attempt == 3:
                    raise RuntimeError(f"Another launcher is already reserving {gpu}") from None
                time.sleep(.05)
        wait_released([gpu], {"handoff", "paused"})
        if not detached and not cooperative:
            return subprocess.run(command, pass_fds=(lock.fileno(),)).returncode
        before = status(gpu)
        if (before["training_lock_held"] or before["business_nvml_pids"]
                or before["used_mib"] > 64):
            raise RuntimeError(f"{gpu} still has an active or reserved workload")
        if cooperative:
            # The exclusive handoff still rejects a second launcher. Only this
            # foreground command authorizes the worker to fill spare memory.
            with cooperative_lock(gpu).open("r") as permit:
                fcntl.flock(permit, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return subprocess.run(command, pass_fds=(lock.fileno(), permit.fileno())).returncode
        result = subprocess.run(command).returncode
        if result:
            return result
        timeout = time.monotonic() + 45
        while time.monotonic() < timeout:
            try:
                current = status(gpu)
                if (time.monotonic() - current["sample_monotonic"] < STATUS_MAX_AGE
                        and current["training_lock_held"] and current["business_nvml_pids"]):
                    print(f"Training worker confirmed on {gpu}")
                    return 0
            except (OSError, ValueError, KeyError):
                pass
            time.sleep(.2)
        raise RuntimeError(f"Launcher returned success, but no GPU worker was confirmed on {gpu}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=(
        "start", "status", "doctor", "pause", "resume", "stop", "run", "train", "launch",
        "daemon", "worker"))
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    settings = config()
    gpus = settings["gpus"]
    action = args.action
    gpu = args.args[0] if args.args else "all"
    if gpu != "all" and gpu not in gpus:
        parser.error("Use 'all' or a GPU UUID listed in node.json")
    chosen = gpus if gpu == "all" else [gpu]
    if action == "start":
        start()
    elif action == "status":
        result = {gpu: status(gpu) for gpu in chosen}
        print(json.dumps(result, indent=2, sort_keys=True))
        return int(any(time.monotonic() - item["sample_monotonic"] > STATUS_MAX_AGE
                       or item.get("error") for item in result.values()))
    elif action == "doctor":
        print(json.dumps({gpu: vars(Nvml(gpu).sample()) for gpu in chosen}, indent=2))
    elif action == "stop":
        stop(gpus)
        print("Keeper stopped")
    elif action == "pause":
        for gpu in chosen:
            pause_file(gpu).touch()
        wait_released(chosen, {"paused"})
        print("Keeper released " + ", ".join(chosen))
    elif action == "resume":
        for gpu in chosen:
            pause_file(gpu).unlink(missing_ok=True)
    elif action in ("run", "train", "launch"):
        if gpu == "all" or len(args.args) < 3 or args.args[1] != "--":
            parser.error(f"Use: {action} GPU-UUID -- command [args]")
        return handoff(gpu, args.args[2:], detached=action == "launch", cooperative=action == "train")
    elif action == "daemon":
        daemon(settings)
    elif action == "worker":
        worker(gpu, int(args.args[1]))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (DriverError, OSError, RuntimeError, ValueError, KeyError) as error:
        print(error, file=sys.stderr)
        sys.exit(1)

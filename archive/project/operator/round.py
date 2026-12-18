"""Operator entry on ge26-176. A paired two-phase clock (running -> draining) and GPU reservations."""
import argparse
import contextlib
from datetime import datetime, timezone
import fcntl
import json
import math
import re
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time

from enter import ROOMS as ALL_ROOMS

ROOMS = ALL_ROOMS

BASE = Path(__file__).resolve().parents[1]
AUDIT = BASE / "audit"
CANARY = os.environ.get("PAN_CLOCK_CANARY") == "1"
STATE = AUDIT / ("setup_clock.json" if CANARY else "round.json")
KEEPER = "/var/tmp/syx-a800-keeper/keeperctl"
SELF = [sys.executable, str(Path(__file__).resolve())]
ENTER = [sys.executable, str(BASE / "operator/enter.py")]
DEFAULT_HOURS = 11.0
DEFAULT_GRACE_HOURS = 4.0


def persist(data):
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    proposal_end = data.get("proposal_end", data["end"])
    hard_end = data.get("hard_end", proposal_end)
    for name in ROOMS:
        clock_file = BASE / "rooms" / name / "etc" / STATE.name
        staging = clock_file.with_suffix(".new")
        public = {
            "status": data["status"],
            "stage": data.get("stage", "stage1_wv2"),
            "round": data.get("round", 1),
            "start": data["start"],
            "end": proposal_end,
            "proposal_end": proposal_end,
            "hard_end": hard_end,
            "budget_hours": data["budget_hours"],
            "grace_hours": data.get("grace_hours", 0.0),
            "start_utc": datetime.fromtimestamp(data["start"], timezone.utc).isoformat(),
            "end_utc": datetime.fromtimestamp(proposal_end, timezone.utc).isoformat(),
            "proposal_end_utc": datetime.fromtimestamp(proposal_end, timezone.utc).isoformat(),
            "hard_end_utc": datetime.fromtimestamp(hard_end, timezone.utc).isoformat(),
        }
        staging.write_text(json.dumps(public) + "\n")
        staging.chmod(0o444)
        staging.replace(clock_file)
    # Publish to panctl only after both room clocks are readable.
    tmp.replace(STATE)


def read():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def lock(path):
    handle = open(path, "a")
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return handle


def preflight(names):
    status = json.loads(subprocess.check_output([KEEPER, "status"]))
    for name in names:
        card = status[ROOMS[name][1]]
        if card["business_nvml_pids"] or card["training_lock_held"] or card["error"] or card.get("block"):
            raise SystemExit(f"{name} GPU unavailable, existing work left running")


def command_after_release(names, command):
    # Check once more after the keeper's context exits and the per-GPU locks are held.
    apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
                                    "--format=csv,noheader"], text=True)
    if any(ROOMS[n][1] in apps for n in names):
        raise SystemExit("GPU has an existing compute process")
    if command[:len(SELF)+1] != SELF + ["_clock"]:
        return subprocess.call(command)
    # Keep both training reservations for the full round. After exclusive
    # startup checks, allow idle compute and memory-only top-ups per card.
    with contextlib.ExitStack() as stack:
        for name in names:
            permit = Path(KEEPER).parent / f"{ROOMS[name][1]}.cooperative.lock"
            handle = stack.enter_context(permit.open("r"))
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return subprocess.call(command)


def reserve(names, command):
    preflight(names)
    with contextlib.ExitStack() as stack:
        for name in names:
            uuid = ROOMS[name][1]
            stack.enter_context(lock(f"/tmp/syx-pan-gpu-{uuid}.lock"))
        args = SELF + ["_released", ",".join(names), *command]
        for name in reversed(names):
            args = [KEEPER, "run", ROOMS[name][1], "--", *args]
        return subprocess.call(args)


def kill_room(name):
    uid = ROOMS[name][0]
    for sig in [signal.SIGTERM, signal.SIGKILL]:
        for directory in Path("/proc").glob("[0-9]*"):
            try:
                if directory.stat().st_uid == uid:
                    os.kill(int(directory.name), sig)
            except (ProcessLookupError, FileNotFoundError):
                pass
        if sig == signal.SIGTERM:
            time.sleep(1)


def clock(hours, grace_hours, stage, round_num):
    started = time.time()
    if CANARY:
        duration = float(os.environ.get("PAN_CLOCK_CANARY_SECONDS", "25"))
        grace = float(os.environ.get("PAN_CLOCK_CANARY_GRACE_SECONDS", "0"))
    else:
        duration = 3600.0 * hours
        grace = 3600.0 * max(0.0, grace_hours)
    proposal_end = started + duration
    hard_end = proposal_end + grace
    state = dict(
        status="running",
        participants=list(ROOMS),
        stage=stage,
        round=round_num,
        pid=os.getpid(),
        start=started,
        end=proposal_end,
        proposal_end=proposal_end,
        hard_end=hard_end,
        budget_hours=duration / 3600.0,
        grace_hours=grace / 3600.0,
    )

    def stop(*_):
        raise SystemExit(1)

    signal.signal(signal.SIGTERM, stop)
    try:
        persist(state)
        # Phase 1: active proposal & research window
        while time.time() < proposal_end:
            time.sleep(min(5.0, max(0.0, proposal_end - time.time())))
        # Phase 2: draining/wrap-up window (existing training may finish naturally; no new launches)
        if grace > 0.0:
            state["status"] = "draining"
            persist(state)
            while time.time() < hard_end:
                time.sleep(min(5.0, max(0.0, hard_end - time.time())))
    finally:
        state["status"] = "finished" if time.time() >= hard_end else "stopped"
        try:
            persist(state)
        finally:
            for name in ROOMS:
                kill_room(name)


def clock_pid_alive(state):
    pid = state.get("pid")
    if not pid:
        return False
    try:
        argv = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
        return os.fsencode(SELF[1]) in argv and b"_clock" in argv
    except FileNotFoundError:
        return False


def live(state):
    status = state.get("status")
    if status not in {"running", "draining"}:
        return False
    hard_end = state.get("hard_end", state.get("end", 0))
    if time.time() >= hard_end:
        return False
    return clock_pid_alive(state)


def proposal_active(state):
    if state.get("status") != "running":
        return False
    proposal_end = state.get("proposal_end", state.get("end", 0))
    if time.time() >= proposal_end:
        return False
    return clock_pid_alive(state)


def parse_start_args(args):
    parser = argparse.ArgumentParser(prog="panctl start", add_help=False)
    parser.add_argument("--hours", type=float)
    parser.add_argument("--grace-hours", type=float, default=DEFAULT_GRACE_HOURS)
    parser.add_argument("--stage", choices=("stage1_wv2", "stage2_gf2", "stage3_wv3"), default="stage1_wv2")
    parser.add_argument("--round", dest="round_num", type=int, default=1)
    parsed = parser.parse_args(args)
    if parsed.hours is None:
        parsed.hours = DEFAULT_HOURS if parsed.stage == "stage1_wv2" else 24.0
    if (not math.isfinite(parsed.hours + parsed.grace_hours) or parsed.hours <= 0
            or parsed.grace_hours < 0 or parsed.round_num < 1):
        raise SystemExit("Invalid hours, grace-hours, or round number")
    return parsed


def wait_for_exit(state):
    # live() becomes false before the clock has finished killing room processes.
    # Moving the record too early lets the clock recreate it during shutdown.
    for _ in range(120):
        if not clock_pid_alive(state):
            return
        time.sleep(.25)
    raise SystemExit("Clock is still shutting down. Archive was not moved.")


def room_pids():
    # PIDs are meaningful only on this GPU host. Never inspect other users' command lines.
    agents = {uid: name for name, (uid, _) in ROOMS.items()}
    jobs = {name: [] for name in ROOMS}
    for proc in Path("/proc").glob("[0-9]*"):
        try:
            name = agents.get(proc.stat().st_uid)
            if name and (proc / "stat").read_text().rsplit(")", 1)[1].split()[0] != "Z":
                jobs[name].append(int(proc.name))
        except (FileNotFoundError, ProcessLookupError):
            pass
    return jobs


def archive_clock(label=None, expected_start=None):
    with lock(AUDIT / "start.lock"):
        if not STATE.exists():
            print(json.dumps({"archived": False, "reason": "no_clock_record"}))
            return 0
        state = read()
        if expected_start is not None and str(state.get("start")) != expected_start:
            raise SystemExit("Refusing to archive a different round")
        if live(state):
            raise SystemExit("Cannot archive an active clock. Stop it first.")
        wait_for_exit(state)
        state = read()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        stage = state.get("stage", "round")
        rnum = state.get("round", 1)
        tag = label or f"{stage}_r{rnum}_{stamp}"
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,159}", tag):
            raise SystemExit("Invalid archive label")
        dest = AUDIT / "rounds" / tag
        dest.mkdir(parents=True, exist_ok=False)
        shutil.move(str(STATE), str(dest / STATE.name))
        log_file = STATE.with_suffix(".log")
        if log_file.exists():
            shutil.move(str(log_file), str(dest / log_file.name))
        print(json.dumps({"archived": True, "path": str(dest)}))
        return 0


def select_scope(action, args):
    """Bind clock state, GPU reservation and shutdown to exactly the chosen UID."""
    global ROOMS, STATE, AUDIT
    scope = os.environ.get("PAN_ROOM_SCOPE", "")
    name = args[0] if action == "exec" and args else None
    if action == "status" and "--room" in args:
        name = args[args.index("--room") + 1]
    if name:
        if name not in ALL_ROOMS or (scope and scope != name):
            raise SystemExit("Mismatched room")
        if (AUDIT / "single" / name / STATE.name).exists():
            scope = name
    if scope:
        if scope not in ALL_ROOMS:
            raise SystemExit("Invalid room scope")
        os.environ["PAN_ROOM_SCOPE"] = scope
        ROOMS = {scope: ALL_ROOMS[scope]}
        AUDIT = AUDIT / "single" / scope
        AUDIT.mkdir(parents=True, exist_ok=True)
        STATE = AUDIT / STATE.name


def status_payload(state):
    return dict(state, active=live(state), proposal_active=proposal_active(state), phase=state.get("status"))


def main():
    if socket.gethostname().split(".")[0] != "rack-wlf2-ge26-176" or os.geteuid():
        raise SystemExit("Run on the paired GPU host as operator")
    if len(sys.argv) < 2:
        raise SystemExit("Expected start / stop / status / exec / smoke / archive")
    action, *args = sys.argv[1:]
    select_scope(action, args)
    if action == "start":
        opts = parse_start_args(args)
        with (BASE / "audit/start.lock").open("a") as startup:
            fcntl.flock(startup, fcntl.LOCK_EX)
            shared = BASE / "audit" / STATE.name
            conflicts = ([shared] if ROOMS is not ALL_ROOMS else
                         [shared.parent / "single" / n / STATE.name for n in ALL_ROOMS])
            if any(p.exists() for p in conflicts):
                raise SystemExit("Conflicting clock record, inspect panctl status")
            if STATE.exists():
                raise SystemExit("A round record exists. Run `panctl archive` before scheduling another round.")
            for n in ROOMS:
                if not (BASE / "rooms" / n / "work" / n / ".git").is_dir():
                    raise SystemExit("Incomplete workspace")
            with STATE.with_suffix(".log").open("a") as log:
                proc = subprocess.Popen(
                    SELF + ["_reserve", str(opts.hours), str(opts.grace_hours), opts.stage, str(opts.round_num)],
                    start_new_session=True, cwd=BASE,
                    stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                )
                for _ in range(180):
                    if live(read()):
                        print(STATE.read_text(), end="")
                        return 0
                    if proc.poll() is not None:
                        raise SystemExit("GPU reservation failed. See the corresponding audit clock log")
                    time.sleep(0.5)
                proc.terminate()
                raise SystemExit("Timed out waiting for both GPU reservations")
    if action == "_reserve":
        hours, grace_hours, stage, round_num = args
        return reserve(list(ROOMS), SELF + ["_clock", hours, grace_hours, stage, round_num])
    if action == "_released":
        return command_after_release(args[0].split(","), args[1:])
    if action == "_clock":
        hours, grace_hours, stage, round_num = float(args[0]), float(args[1]), args[2], int(args[3])
        return clock(hours, grace_hours, stage, round_num)
    if action == "status":
        state = read()
        if "--jobs" in args:
            state["room_pids"] = room_pids()
        payload = status_payload(state)
        if ROOMS is ALL_ROOMS and "--room" not in args:
            clocks = {}
            for name in ALL_ROOMS:
                path = AUDIT / "single" / name / STATE.name
                try:
                    clocks[name] = status_payload(json.loads(path.read_text()))
                except FileNotFoundError:
                    continue
            if clocks:
                payload.update(rooms=clocks, phase="independent",
                               active=any(s["active"] for s in clocks.values()),
                               proposal_active=any(s["proposal_active"] for s in clocks.values()))
        print(json.dumps(payload, ensure_ascii=False))
    elif action == "stop":
        state = read()
        if args and str(state.get("start")) != args[0]:
            raise SystemExit("Refusing to stop a different round")
        if live(state):
            os.kill(state["pid"], signal.SIGTERM)
        wait_for_exit(state)
    elif action == "archive":
        return archive_clock(args[0] if args else None, args[1] if len(args) > 1 else None)
    elif action in {"exec", "smoke"}:
        name, *command = args
        if name not in ROOMS or not command:
            raise SystemExit("Expected a room and a command")
        if action == "smoke":
            return reserve([name], ENTER + [name, *command])
        state = read()
        if not live(state):
            raise SystemExit("The research round is not active.")
        hard_end = state.get("hard_end", state.get("end", 0))
        os.environ["PAN_PROPOSAL_END"] = str(state.get("proposal_end", state["end"]))
        os.environ["PAN_DATASET"] = state.get("stage", "stage1_wv2").split("_", 1)[1]
        return subprocess.call(["timeout", "-k", "1", str(max(.01, hard_end - time.time())),
                                *ENTER, name, *command])
    else:
        raise SystemExit("Expected start / stop / status / exec / smoke / archive")


if __name__ == "__main__":
    sys.exit(main())

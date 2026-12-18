#!/usr/bin/env python3
"""Detached OS-level launcher & crash watchdog for operator/handoff.py.

Starts handoff.py inside a fully detached session (survives client/agent exit)
and supervises it with a zero-polling proc.wait() watchdog that sends a Feishu
alert immediately if the orchestrator ever dies abnormally (even SIGKILL).
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from notifier import notify

BASE = Path(__file__).resolve().parents[1]
OPERATOR = BASE / "operator"
AUDIT = BASE / "audit"
SCOPE = os.environ.get("PAN_ROOM_SCOPE", "")
if SCOPE:
    if SCOPE not in ("astra", "gemini"):
        raise SystemExit("Invalid single room")
    AUDIT = AUDIT / "single" / SCOPE
HANDOFF = str(OPERATOR / "handoff.py")
STATE_FILE = AUDIT / "orchestrator.json"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_state(payload: dict) -> None:
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(STATE_FILE)


def supervise(handoff_args: list[str], log_path: str) -> int:
    log_file = Path(log_path)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("ab", buffering=0) as lf:
        proc = subprocess.Popen(
            [sys.executable, "-u", HANDOFF, *handoff_args],
            cwd=str(BASE),
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        state = {
            "state": "running",
            "supervisor_pid": os.getpid(),
            "orchestrator_pid": proc.pid,
            "started_at_utc": utc_now(),
            "log_file": str(log_file),
            "command": [sys.executable, "-u", HANDOFF, *handoff_args],
        }
        write_state(state)
        rc = proc.wait()

    state["state"] = {0: "completed", 3: "incomplete", 75: "paused_low_quota"}.get(rc, "crashed")
    state["returncode"] = rc
    state["finished_at_utc"] = utc_now()
    write_state(state)

    if rc not in (0, 3, 75):
        tail = ""
        try:
            lines = [ln.strip() for ln in log_file.read_text(errors="replace").splitlines() if ln.strip()]
            tail = lines[-1][:140] if lines else ""
        except OSError:
            pass
        notify(
            "watchdog_crash",
            f"🚨 自动编排器进程异常退出 (rc={rc})",
            f"{tail}\n日志：{log_file}",
            state,
        )
    return rc


def main() -> int:
    if len(sys.argv) >= 3 and sys.argv[1] == "_supervise":
        log_path = sys.argv[2]
        return supervise(sys.argv[3:], log_path)

    handoff_args = sys.argv[1:] or ["run"]
    adopt_from_log = os.environ.pop("PAN_ADOPT_FROM_LOG", None)

    # Reserve the launch before forking. The supervisor inherits the same open
    # file description until its final state has been written.
    AUDIT.mkdir(parents=True, exist_ok=True)
    guard = (AUDIT / "launcher.lock").open("a")
    try:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("A supervisor is already starting or running") from None
    # Guard against accidental double-launch
    prev = json.loads(STATE_FILE.read_text()) if STATE_FILE.is_file() else {}
    if adopt_from_log is not None and (
        not SCOPE or prev.get("log_file") != adopt_from_log
        or prev.get("state") != "completed" or prev.get("returncode") != 0
    ):
        guard.close()
        raise SystemExit("The source orchestrator changed or did not complete")
    pid = prev.get("orchestrator_pid")
    if prev.get("state") == "running" and pid:
        try:
            os.kill(pid, 0)
            raise SystemExit(f"Orchestrator already running (pid={pid}). See {STATE_FILE}")
        except ProcessLookupError:
            pass

    AUDIT.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    log_path = AUDIT / f"orchestrator_{stamp}.log"
    sup_log = AUDIT / f"supervisor_{stamp}.log"

    with sup_log.open("ab", buffering=0) as sf:
        subprocess.Popen(
            [sys.executable, "-u", str(Path(__file__).resolve()), "_supervise", str(log_path), *handoff_args],
            cwd=str(BASE),
            stdin=subprocess.DEVNULL,
            pass_fds=(guard.fileno(),),
            stdout=sf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    guard.close()
    # Wait briefly for supervisor to write orchestrator.json and clock to start
    for _ in range(40):
        if STATE_FILE.is_file():
            st = json.loads(STATE_FILE.read_text())
            if st.get("log_file") == str(log_path):
                print(json.dumps(st, ensure_ascii=False, indent=2))
                return st.get("returncode", 0)
        time.sleep(0.25)
    raise SystemExit("Timed out waiting for supervisor startup")


if __name__ == "__main__":
    sys.exit(main())

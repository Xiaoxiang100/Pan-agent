#!/usr/bin/env python3
"""Adopt one round started by an older single-room orchestrator."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

from handoff import (
    STAGE_HOURS,
    RoundPlan,
    audit_room,
    client_session_id,
    dataset_label,
    route_after_round,
    submission_errors,
)
import notifier

BASE = Path(__file__).resolve().parents[1]
OPERATOR = BASE / "operator"
STAGES = ("stage1_wv2", "stage2_gf2", "stage3_wv3")
PRESERVE = ("grace-hours", "wv2-target", "continue-policy", "min-agy-weekly-pct",
            "on-low-quota", "gemini-model", "astra-model", "astra-effort")


def notify_room(room, event, title, body, extra=None):
    """Send a Feishu + local progress_events alert scoped to the adopted room."""
    audit_dir = BASE / "audit" / "single" / room
    prev_audit, prev_events = notifier.AUDIT, notifier.EVENTS_LOG
    try:
        notifier.AUDIT = audit_dir
        notifier.EVENTS_LOG = audit_dir / "progress_events.jsonl"
        return notifier.notify(event, title, body, extra)
    finally:
        notifier.AUDIT, notifier.EVENTS_LOG = prev_audit, prev_events


def read(path):
    return json.loads(path.read_text())


def same_path(left, right):
    try:
        return Path(os.fsdecode(left)).resolve() == Path(os.fsdecode(right)).resolve()
    except (OSError, TypeError, ValueError):
        return False


def same_best_run(current_best, summary_best):
    if not isinstance(current_best, dict) or not isinstance(summary_best, dict):
        return current_best == summary_best
    if "complete_mtime" not in summary_best:
        current_best = {k: v for k, v in current_best.items() if k != "complete_mtime"}
    return current_best == summary_best


def legacy_args(state, room):
    command = state["command"]
    if len(command) < 4 or not same_path(command[2], OPERATOR / "handoff.py") or command[3] != "run":
        raise ValueError("Expected a detached handoff.py run")
    parser = argparse.ArgumentParser(add_help=False, exit_on_error=False)
    parser.add_argument("--agents", default=room)
    parser.add_argument("--stage", choices=STAGES, default=STAGES[0])
    parser.add_argument("--start-round", type=int, default=1)
    for stage in STAGES:
        parser.add_argument(f'--max-{stage.split("_", 1)[1]}-rounds', type=int)
    parser.add_argument("--hours")
    parser.add_argument("--ignore-quota-check", action="store_true")
    parser.add_argument("--require-unstarted-round", action="store_true")
    for flag in PRESERVE:
        parser.add_argument("--" + flag)
    opts, unknown = parser.parse_known_args(command[4:])
    if unknown or opts.agents != room:
        raise ValueError("Expected the legacy command for the selected room")
    return opts


def locate_clock(directory, room, identity):
    active_path = directory / "round.json"
    try:
        active = read(active_path)
    except FileNotFoundError:
        active = None
    archives = [(p, read(p)) for p in (directory / "rounds").glob("*/round.json")]
    if active is not None:
        path, clock = active_path, active
    elif archives:
        path, clock = max(archives, key=lambda entry: entry[1]["start"])
    else:
        raise ValueError("Missing source clock")
    if clock["start"] != identity or clock["participants"] != [room]:
        raise ValueError("Source clock no longer identifies the latest round for this room")
    return path, clock


def timestamp(record, key):
    return datetime.fromisoformat(record[key]).timestamp()


def validate_source(state, options, clock):
    start = timestamp(state, "started_at_utc")
    if (clock["start"] < start or clock["stage"] != options.stage
            or clock["round"] < options.start_round):
        raise ValueError("Source clock does not belong to the recorded orchestrator")


def validate_handoff(directory, room, clock_path, clock, state):
    if (state["state"] != "completed" or state.get("returncode") != 0
            or clock_path.parent == directory or clock["status"] not in {"stopped", "finished"}):
        raise ValueError("Source orchestrator did not complete and archive the round")
    summary = read(directory / "handoff" / f"{clock_path.parent.name}_summary.json")
    archived = json.loads(summary["archive_stdout"])
    finished = timestamp(summary, "timestamp_utc")
    if (archived.get("archived") is not True or Path(archived["path"]).resolve() != clock_path.parent.resolve()
            or summary["clock"]["start"] != clock["start"] or summary["clock"]["participants"] != [room]
            or summary["stage"] != clock["stage"] or summary["round"] != clock["round"]
            or not int(clock["start"]) <= finished <= timestamp(state, "finished_at_utc")):
        raise ValueError("Summary does not match the archived source round and supervisor")
    if (summary["handoff_decision"] not in {"stop_max_rounds_reached", "target_reached_all", "target_reached"}
            or any(summary.get(key) is not None for key in ("next_command", "next_stage", "next_round", "next_plan"))
            or summary.get("submission_errors") != []):
        raise ValueError("Expected a clean terminal handoff from the legacy orchestrator")
    if any(set(summary[key]) != {room} for key in ("sessions", "audits", "target_reached")):
        raise ValueError("Summary must contain only the selected room")
    events = directory / "sessions" / clock_path.parent.name / f"{room}.events.jsonl"
    if Path(summary["sessions"][room]["events_log"]).resolve() != events.resolve():
        raise ValueError("Client event log does not match the source round")
    sessions = {room: dict(summary["sessions"][room], session_id=client_session_id(room, events))}
    current = audit_room(room, clock["stage"])
    if (submission_errors([room], sessions, {room: current}, {room: set()})
            or any(current[key] != summary["audits"][room][key]
                   for key in ("head", "expected_tag_sha"))
            or not same_best_run(current["best_run"], summary["audits"][room]["best_run"])):
        raise ValueError("Source submission changed or failed revalidation")
    reached = current["best_run"]["psnr"] >= summary["target_psnr"]
    if summary["target_reached"][room] is not reached:
        raise ValueError("Inconsistent target decision in the source summary")
    return reached, current


def highest_rounds_in_dir(directory, room, clock):
    highest = {clock["stage"]: int(clock["round"])}
    handoff_dir = directory / "handoff"
    if handoff_dir.is_dir():
        for stage in STAGES:
            for path in handoff_dir.glob(f"{stage}_r*_summary.json"):
                try:
                    summary = read(path)
                except (OSError, ValueError):
                    continue
                participants = summary.get("sessions") or summary.get("clock", {}).get("participants")
                if participants and set(participants) != {room}:
                    continue
                highest[stage] = max(highest.get(stage, 0), int(summary.get("round", 0)))
    return highest


def plan_next_round(directory, room, clock, options, current_audit, reached, *, use_router=True):
    stage = clock["stage"]
    number = int(clock["round"])
    hours = float(options.hours) if options.hours is not None else STAGE_HOURS[stage]
    plan = RoundPlan(stage, number, hours)
    highest = highest_rounds_in_dir(directory, room, clock)
    route_args = argparse.Namespace(
        continue_policy="both",
        single_stage=False,
        wv2_target=float(options.wv2_target) if options.wv2_target is not None else 42.6,
        gemini_model=options.gemini_model or "gemini-4-neon-high",
        astra_model=options.astra_model or "gpt-6.3-astra",
        astra_effort=options.astra_effort or "high",
        max_stagnant_rounds=0,
        router_mode="model" if use_router else "rule",
    )
    session_dir = directory / "sessions" / f"adopt_{stage}_r{number}_{int(clock['start'])}"
    return route_after_round(
        route_args,
        plan,
        {room: reached},
        [],
        agents=[room],
        audits={room: current_audit},
        session_dir=session_dir,
        highest_rounds=highest,
    )


def next_command(clock, options, next_plan):
    if next_plan is None:
        return None
    stage, number = next_plan.stage, next_plan.number
    cmd = [sys.executable, "-B", str(OPERATOR / "launch_auto.py"), "run",
           "--agents", options.agents, "--stage", stage, "--start-round", str(number),
           "--require-unstarted-round"]
    if next_plan.rollback_from:
        cmd.extend(["--rollback-from", f"{next_plan.rollback_from['stage']}:{next_plan.rollback_from['round']}"])
    if next_plan.cycle_cutoff:
        cmd.extend(["--cycle-cutoff", json.dumps(next_plan.cycle_cutoff, sort_keys=True, separators=(",", ":"))])
    for flag in PRESERVE:
        value = getattr(options, flag.replace("-", "_"))
        if value is not None:
            cmd.extend(["--" + flag, value])
    if options.ignore_quota_check:
        cmd.append("--ignore-quota-check")
    if stage == clock["stage"] and options.hours is not None:
        cmd.extend(["--hours", options.hours])
    return cmd


def supervisor_alive(state):
    try:
        command = Path(f"/proc/{state['supervisor_pid']}/cmdline").read_bytes().split(b"\0")
    except FileNotFoundError:
        return False
    if len(command) < 5 or command[3] != b"_supervise":
        return False
    return same_path(command[2], OPERATOR / "launch_auto.py") and same_path(command[4], state["log_file"])


def wait_for_round_notification(directory, identity, timeout=40):
    """Allow an old round's notification relay to finish before replacing its clock."""
    prefix = directory / f"feishu_{int(identity)}"
    try:
        lock = prefix.with_suffix(".lock").open("rb")
    except FileNotFoundError:
        return
    deadline = time.monotonic() + timeout
    with lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                pass
            journal = prefix.with_suffix(".jsonl")
            if journal.is_file():
                with journal.open(encoding="utf-8") as receipts:
                    for line in receipts:
                        if not line.endswith("\n"):
                            break
                        try:
                            record = json.loads(line)
                        except ValueError:
                            continue
                        if (isinstance(record, dict) and record.get("event") == "round_complete"
                                and record.get("ok") is True):
                            return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                print(f"Old notification relay is still active. Continuing after {timeout:g} seconds.", flush=True)
                return
            time.sleep(min(2, remaining))


def adopt(room, identity, check):
    directory = BASE / "audit" / "single" / room
    state_path = directory / "orchestrator.json"
    # A separate lock lets the old supervisor finish normally while we wait.
    with (nullcontext() if check else (directory / "adopt.lock").open("a")) as lock:
        if lock is not None:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = read(state_path)
        options = legacy_args(state, room)
        source_log = state["log_file"]
        path, clock = locate_clock(directory, room, identity)
        validate_source(state, options, clock)
        if state["state"] == "running" and supervisor_alive(state):
            if check:
                print(f"Legacy source verified for {room} {clock['stage']} R{clock['round']} at {identity}", flush=True)
                return 0
            print(f"Waiting for {room} {clock['stage']} R{clock['round']} to submit", flush=True)
        while state["state"] == "running" or (not check and supervisor_alive(state)):
            alive = supervisor_alive(state)
            if alive:
                time.sleep(2)
            state = read(state_path)
            if state["log_file"] != source_log:
                raise ValueError("Source supervisor changed while waiting")
            if not alive and state["state"] == "running":
                raise ValueError("Source supervisor exited without a terminal record")

        if not check and state["state"] == "completed":
            wait_for_round_notification(directory, identity)
        path, clock = locate_clock(directory, room, identity)
        validate_source(state, options, clock)
        reached, current_audit = validate_handoff(directory, room, path, clock, state)
        decision, next_plan, router_meta = plan_next_round(
            directory, room, clock, options, current_audit, reached, use_router=not check
        )
        cmd = next_command(clock, options, next_plan)
        if cmd is None:
            print(f"No pending transition for {room} {clock['stage']} R{clock['round']} ({decision})", flush=True)
            return 0
        if not check and decision == "auto_handoff_rollback" and next_plan:
            notify_room(
                room,
                "round_rollback",
                f"↩️ {room} | 从 {dataset_label(clock['stage'])} R{clock['round']} 全自动回撤至 {dataset_label(next_plan.stage)} R{next_plan.number}",
                str(router_meta.get("decisions", {}).get(room, {}).get("reason") or ""),
            )
        print(shlex.join(["env", f"PAN_ROOM_SCOPE={room}", *cmd]), flush=True)
        if check:
            return 0
        env = dict(os.environ, PAN_ROOM_SCOPE=room, PAN_ADOPT_FROM_LOG=source_log)
        # The launcher checks the source under its own launch lock as well.
        rc = subprocess.run(cmd, cwd=BASE, env=env, stdin=subprocess.DEVNULL).returncode
        if rc not in (0, 75):
            notify_room(
                room,
                "adopt_failed",
                f"🚨 {room} 过渡接管拉起新编排器失败 (rc={rc})",
                f"阶段 {clock['stage']} R{clock['round']} 交接失败，请查看 adopt 日志。",
            )
        return rc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--room", required=True, choices=("astra", "gemini"))
    parser.add_argument("--start", required=True, type=float, help="Exact start field from the previous clock")
    parser.add_argument("--check", action="store_true", help="Validate the source without starting a round")
    args = parser.parse_args()
    if not math.isfinite(args.start) or args.start <= 0:
        parser.error("Expected a positive clock start")
    if os.environ.get("PAN_ROOM_SCOPE") not in (None, "", args.room) or os.environ.get("PAN_CLOCK_CANARY") == "1":
        parser.error("Expected the selected production room")
    try:
        return adopt(args.room, args.start, args.check)
    except (OSError, ValueError, KeyError, TypeError, argparse.ArgumentError, subprocess.SubprocessError) as exc:
        print(f"Unable to adopt source round: {exc}", file=sys.stderr)
        if not args.check:
            notify_room(
                args.room,
                "adopt_failed",
                f"🚨 {args.room} 过渡接管异常中止",
                str(exc)[:200],
            )
        return 1


if __name__ == "__main__":
    sys.exit(main())

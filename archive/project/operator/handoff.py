#!/usr/bin/env python3
"""Autonomous paired-research orchestrator, AGY weekly quota gate & milestone notifier.

Manages:
  - Prompt rendering with strict placeholder verification (<工作区>, <物理GPU>, <轮次>)
  - Pre-round & inter-round AGY (Gemini) weekly quota gate (default: pause if < 2.0%)
  - Two-phase paired clock lifecycle (start -> running -> draining -> stop -> archive)
  - Fresh blank-context isolated CLI sessions for Gemini (agy) and GPT Astra (codex)
  - Live PROGRESS.md board + non-spammy milestone notifications (operator/notifier.py)
  - Post-round compliance auditing & automatic round-to-round handoff without manual prompting
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import fcntl
import math
import shlex
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time

from prepare_data import COUNTS, GROUPS, layout
from notifier import notify, write_progress_board

BASE = Path(__file__).resolve().parents[1]
OPERATOR = BASE / "operator"
PANCTL = str(OPERATOR / "panctl")
PROMPTS = BASE / "prompts"
AUDIT = BASE / "audit"
SCOPE = os.environ.get("PAN_ROOM_SCOPE", "")
if SCOPE:
    if SCOPE not in ("astra", "gemini"):
        raise SystemExit("Invalid single room")
    AUDIT = AUDIT / "single" / SCOPE
CLIENTS = OPERATOR / "clients"

AGY_BIN = os.environ.get("AGY_BIN", str(OPERATOR / "agy"))
CODEX_BIN = os.environ.get("CODEX_BIN", "/m2v_intern/gaozhenkun/gaozhenkun/.local/bin/codex")
MCP_SCRIPT = str(OPERATOR / "mcp_room.py")

CST = timezone(timedelta(hours=8))

AGENT_META = {
    "gemini": {"workspace": "/work/gemini", "gpu": "ge26-176 GPU 0"},
    "astra": {"workspace": "/work/astra", "gpu": "ge26-176 GPU 1"},
}

EXPECTED_NEWPAN_SHA256 = {
    "metrics.py": "3f13d4bbacbbdd8b431aaa1158a2cd5c4c3e56096a245237c5abdc2199bb6baf",
    "demo_deep_methods_cli.py": "c4b7983992b5c946ff8f4a2d91b294dd673009420a06c9a37c00809404d2ad22",
}

PLACEHOLDER_RE = re.compile(r"<(?:工作区|物理GPU|轮次)>")
MAX_MODEL_PARAMS = 1_500_000
ROUTER_ACTIONS = ("stage1_wv2", "stage2_gf2", "stage3_wv3", "done")
ROUTER_TIMEOUT_SEC = 120.0
ROUTER_MAX_BYTES = 85_000
MIN_ROUND_INTERVAL_SEC = 10.0


def parse_iso_timestamp(value) -> float:
    if not value:
        return 0.0
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except (ValueError, TypeError):
        return 0.0


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def update_progress_board(snapshot: dict) -> None:
    """A failed dashboard refresh must not interrupt monitoring or handoff."""
    try:
        write_progress_board(snapshot)
    except Exception:
        logging.exception("Progress board update failed for %s round %s (%s)",
                          snapshot.get("stage"), snapshot.get("round"), snapshot.get("clock_phase"))


def fmt_cst(ts_or_iso: float | str | None) -> str:
    if ts_or_iso is None:
        return "-"
    try:
        if isinstance(ts_or_iso, (int, float)):
            dt = datetime.fromtimestamp(ts_or_iso, timezone.utc)
        else:
            dt = datetime.fromisoformat(str(ts_or_iso).replace("Z", "+00:00"))
        return dt.astimezone(CST).strftime("%Y-%m-%d %H:%M CST")
    except Exception:
        return str(ts_or_iso)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_panctl(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    # Only replay read-only status queries on transient transport failures.
    attempts = 3 if args[0] == "status" else 1
    for attempt in range(attempts):
        try:
            result = subprocess.run([PANCTL, *args], text=True, capture_output=True, check=False,
                                    timeout={"start": 120, "status": 12}.get(args[0], 50))
        except subprocess.TimeoutExpired:
            if attempt + 1 == attempts:
                raise
        else:
            if result.returncode != 255 or attempt + 1 == attempts:
                if check:
                    result.check_returncode()
                return result
        time.sleep(1 + attempt)


def check_agy_quota(min_weekly_pct: float = 2.0) -> dict:
    """Query `agy usage --json` and enforce the Gemini weekly quota floor."""
    try:
        completed = subprocess.run(
            [AGY_BIN, "usage", "--json"],
            text=True,
            capture_output=True,
            timeout=30,
            check=True,
        )
        payload = json.loads(completed.stdout)
        groups = payload.get("command", {}).get("data", {}).get("groups", [])
        weekly_bucket = None
        five_hour_bucket = None
        for group in groups:
            for bucket in group.get("buckets", []):
                bid = bucket.get("id")
                if bid == "gemini-weekly":
                    weekly_bucket = bucket
                elif bid == "gemini-5h":
                    five_hour_bucket = bucket
        if weekly_bucket is None or not isinstance(weekly_bucket.get("remaining_fraction"), (int, float)):
            raise ValueError("gemini-weekly bucket missing from agy usage output")
        weekly_pct = round(float(weekly_bucket["remaining_fraction"]) * 100.0, 2)
        five_h_pct = (
            round(float(five_hour_bucket["remaining_fraction"]) * 100.0, 2)
            if five_hour_bucket and isinstance(five_hour_bucket.get("remaining_fraction"), (int, float))
            else None
        )
        reset_utc = weekly_bucket.get("reset_time")
        return {
            "ok": weekly_pct >= min_weekly_pct,
            "weekly_remaining_pct": weekly_pct,
            "five_hour_remaining_pct": five_h_pct,
            "weekly_reset_utc": reset_utc,
            "weekly_reset_cst": fmt_cst(reset_utc),
            "min_required_pct": min_weekly_pct,
            "error": None,
        }
    except Exception as exc:
        return {
            "ok": False,
            "weekly_remaining_pct": None,
            "five_hour_remaining_pct": None,
            "weekly_reset_utc": None,
            "weekly_reset_cst": "-",
            "min_required_pct": min_weekly_pct,
            "error": f"{type(exc).__name__}: {exc}",
        }


def render_prompt(agent: str, stage: str, round_num: int) -> str:
    meta = AGENT_META[agent]
    if stage == "stage1_wv2" and round_num == 1:
        text = (PROMPTS / f"{agent}.md").read_text()
    elif stage == "stage1_wv2" and round_num >= 2:
        text = (PROMPTS / "stage1_wv2_continue.md").read_text()
        text = (
            text.replace("<工作区>", meta["workspace"])
            .replace("<物理GPU>", meta["gpu"])
            .replace("<轮次>", f"Round {round_num}")
        )
    elif stage == "stage2_gf2":
        text = (PROMPTS / "stage2_gf2.md").read_text()
        text = text.replace("<工作区>", meta["workspace"]).replace("<物理GPU>", meta["gpu"])
    elif stage == "stage3_wv3":
        text = (PROMPTS / "stage3_wv3.md").read_text()
        text = text.replace("<工作区>", meta["workspace"]).replace("<物理GPU>", meta["gpu"])
    else:
        raise ValueError(f"Unsupported stage/round: {stage} r{round_num}")
    leftover = PLACEHOLDER_RE.findall(text)
    if leftover:
        raise RuntimeError(f"Unreplaced placeholders in rendered prompt ({agent}, {stage} r{round_num}): {leftover}")
    return text


def build_agent_command(
    agent: str,
    *,
    gemini_model: str,
    astra_model: str,
    astra_effort: str,
    last_message_file: Path,
) -> tuple[list[str], Path]:
    if agent == "astra":
        cwd = CLIENTS / "astra_workspace"
        cwd.mkdir(parents=True, exist_ok=True)
        proxy = os.environ.get("https_proxy") or os.environ.get("HTTPS_PROXY") or "http://127.0.0.1:7890"
        mcp_toml = (
            f'mcp_servers.pan_room={{command="/opt/conda/bin/python",'
            f'args=["-B","{MCP_SCRIPT}","astra"],startup_timeout_sec=30,tool_timeout_sec=600,'
            f'env={{https_proxy="{proxy}",HTTPS_PROXY="{proxy}",http_proxy="{proxy}",HTTP_PROXY="{proxy}"}}}}'
        )
        cmd = [
            CODEX_BIN, "exec",
            "--ignore-user-config",
            "--ignore-rules",
            "--ephemeral",
            "--skip-git-repo-check",
            "--disable", "shell_tool",
            "--disable", "browser_use",
            "--disable", "computer_use",
            "--disable", "apps",
            "--dangerously-bypass-approvals-and-sandbox",
            "-C", str(cwd),
            "-m", astra_model,
            "-c", f'model_reasoning_effort="{astra_effort}"',
            "-c", mcp_toml,
            "--json",
            "-o", str(last_message_file),
            "-",
        ]
        return cmd, cwd
    if agent == "gemini":
        cwd = CLIENTS / "gemini_workspace"
        if not (cwd / ".agents" / "mcp_config.json").is_file():
            raise RuntimeError(f"Missing Gemini isolated MCP config under {cwd}")
        settings_file = CLIENTS / "gemini_isolated_settings.json"
        cmd = [
            AGY_BIN,
            "--model", gemini_model,
            "--dangerously-skip-permissions",
            "--disable-slash-commands",
            "--output-format", "stream-json",
            "--settings", str(settings_file),
            "--print",
        ]
        return cmd, cwd
    raise ValueError(f"Unknown agent: {agent}")


def valid_score(folder, st, ds):
    """Use only complete, compliant training scores (<1.5M params, WV3 no aug)."""
    if not all((folder / p).is_file() for p in ("COMPLETE", "score/COMPLETE", "checkpoints/bestPSNR.pth")):
        return None
    try:
        result = json.loads((folder / "result.json").read_text())
        metrics = result["metrics"]
        if (st.get("dataset", "wv2") != ds or result["images"] != COUNTS[ds][1]
                or result.get("checkpoint") != "bestPSNR.pth" or result.get("checkpoint_epoch") != st.get("best_epoch")
                or set(metrics) != {"psnr", "ssim", "scc", "sam_rad", "ergas", "q"}
                or not all(type(x) in (int, float) and math.isfinite(x) for x in metrics.values())
                or st.get("newpan") != metrics):
            return None
        res_params = result.get("parameters")
        st_params = st.get("parameters")
        if res_params is not None and st_params is not None and res_params != st_params:
            return None
        params = res_params if res_params is not None else st_params
        recipe_path = folder / "recipe.json"
        if recipe_path.is_file():
            recipe_meta = json.loads(recipe_path.read_text())
            rec_params = recipe_meta.get("parameter_count")
            if rec_params is None:
                return None
            if params is not None and params != rec_params:
                return None
            params = rec_params
            if ds == "wv3" and recipe_meta.get("recipe", {}).get("augmentation") != "none":
                return None
        if params is not None and (type(params) is not int or not 0 < params < MAX_MODEL_PARAMS):
            return None
        return metrics
    except (OSError, KeyError, ValueError, TypeError, AttributeError):
        return None


def audit_room(agent: str, stage: str, pids=None, *, min_complete_mtime: float = 0.0) -> dict:
    repo = (BASE / "rooms" / agent / "work" / agent).resolve()

    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", "-c", f"safe.directory={repo}", "-C", str(repo), *args],
            text=True,
        ).strip()

    head = git("rev-parse", "HEAD")
    dirty = git("status", "--porcelain")
    tags = [t for t in git("tag", "-l").splitlines() if t]
    expected_tag = {"stage1_wv2": "final", "stage2_gf2": "final-gf2", "stage3_wv3": "final-wv3"}[stage]
    tag_sha = git("rev-parse", f"refs/tags/{expected_tag}^{{commit}}") if expected_tag in tags else None

    newpan_ok = True
    for fname, expected in EXPECTED_NEWPAN_SHA256.items():
        fpath = repo / "newpan" / fname
        actual = sha256_file(fpath) if fpath.is_file() else None
        if actual != expected:
            newpan_ok = False

    initial_info = json.loads((BASE / "audit/initial.json").read_text()) if (BASE / "audit/initial.json").is_file() else {}
    init_commit = initial_info.get("initial_commit")
    pipeline_changed = False
    if init_commit:
        try:
            diff_out = git("diff", init_commit, "HEAD", "--", "pan_pipeline.py", "newpan/")
            pipeline_changed = bool(diff_out)
        except subprocess.CalledProcessError:
            pipeline_changed = True

    runs_root = repo / "runs"
    if stage != "stage1_wv2":
        runs_root /= stage.split("_", 1)[1]
    # The clock kills remaining room processes on exit. Their last status can
    # still say "training". Preserve the files and classify only in this view.
    clock_file = "setup_clock.json" if os.environ.get("PAN_CLOCK_CANARY") == "1" else "round.json"
    clock_path = BASE / "rooms" / agent / "etc" / clock_file
    cutoff = 0
    if clock_path.is_file():
        clock = json.loads(clock_path.read_text())
        cutoff = clock["start"]
        if clock["status"] in {"finished", "stopped"}:
            cutoff = clock_path.stat().st_mtime

    rejected_runs = []
    completed_runs = []
    active_runs = []
    failed_runs = []
    if runs_root.is_dir():
        for status_path in sorted(runs_root.glob("*/status.json")):
            try:
                updated = status_path.stat().st_mtime
                st = json.loads(status_path.read_text())
                if not isinstance(st, dict):
                    continue
            except (OSError, ValueError):
                continue
            rname = status_path.parent.name
            state = st.get("state")
            if state in {"starting", "training", "validating", "scoring"}:
                if updated < cutoff:
                    state, st["error"] = "interrupted", "Last active status belongs to a closed round"
                elif pids is not None and st.get("pid") and st["pid"] not in pids:
                    state, st["error"] = "interrupted", "Runner exited without writing a final status"
            if state in {"starting", "training", "validating", "scoring"}:
                active_runs.append({"run": rname, "model": st.get("model"), "state": state, "epoch": st.get("epoch")})
            elif state in {"failed", "interrupted"}:
                failed_runs.append({"run": rname, "model": st.get("model"), "state": state, "error": st.get("error")})
            if state == "complete":
                metrics = valid_score(status_path.parent, st, stage.split("_", 1)[1])
                if metrics is None:
                    rejected_runs.append(rname)
                    continue
                try:
                    complete_mtime = (status_path.parent / "COMPLETE").stat().st_mtime
                except OSError:
                    complete_mtime = updated
                completed_runs.append(dict(run=rname, model=st.get("model"), parameters=st.get("parameters"),
                                           best_epoch=st.get("best_epoch"), wall_seconds=st.get("wall_seconds"),
                                           complete_mtime=complete_mtime,
                                           psnr=metrics["psnr"], metrics=metrics))
        # launch.py publishes a PID before the child imports torch and creates status.json.
        if pids is not None:
            for path in (runs_root / ".launch").glob("*.json"):
                if (runs_root / path.stem / "status.json").exists():
                    continue
                try:
                    job = json.loads(path.read_text())
                    if job.get("pid") in pids and path.stat().st_mtime >= cutoff:
                        active_runs.append(dict(run=path.stem, model=job.get("model"), state="starting", epoch=0))
                except (OSError, ValueError, AttributeError):
                    continue
    best_run = max(completed_runs, key=lambda x: x["psnr"]) if completed_runs else None
    if min_complete_mtime > 0:
        cycle_runs = [r for r in completed_runs if float(r.get("complete_mtime", 0.0)) >= min_complete_mtime]
        cycle_best_run = max(cycle_runs, key=lambda x: x["psnr"]) if cycle_runs else None
    else:
        cycle_runs = completed_runs
        cycle_best_run = best_run

    report_dir = repo if stage == "stage1_wv2" else repo / "reports" / stage.split("_", 1)[1]
    final = report_dir / "FINAL.md"
    tag_matches = False
    if tag_sha and final.is_file():
        rel = final.relative_to(repo).as_posix()
        tag_matches = (git("ls-tree", "--name-only", tag_sha, "--", rel) == rel
                       and not git("diff", "--name-only", tag_sha, "--", rel, "models/"))
    return {
        "agent": agent,
        "tag_matches_submission": tag_matches,
        "unverified_runs": rejected_runs,
        "repo": str(repo),
        "head": head,
        "dirty": bool(dirty),
        "tags": tags,
        "expected_tag": expected_tag,
        "expected_tag_sha": tag_sha,
        "final_md_exists": (report_dir / "FINAL.md").is_file(),
        "research_md_exists": (report_dir / "RESEARCH.md").is_file(),
        "newpan_sha256_ok": newpan_ok,
        "pipeline_or_newpan_modified": pipeline_changed,  # historical comparison to initial commit
        "matches_operator_template": all(
            (repo / f).is_file() and sha256_file(repo / f) == sha256_file(BASE / "template" / f)
            for f in ("run.py", "launch.py", "pan_pipeline.py")
        ) and newpan_ok,
        "completed_runs_count": len(completed_runs),
        "completed_runs": completed_runs,
        "cycle_completed_runs_count": len(cycle_runs),
        "cycle_best_run": cycle_best_run,
        "cycle_min_complete_mtime": min_complete_mtime if min_complete_mtime > 0 else None,
        "active_runs": active_runs,
        "failed_runs": failed_runs,
        "best_run": best_run,
    }


def extract_gemini_last_message(events_log: Path, last_msg: Path) -> None:
    if not events_log.is_file():
        return
    final_text = None
    for line in events_log.read_text(errors="replace").splitlines():
        try:
            obj = json.loads(line)
        except ValueError:
            continue
        if isinstance(obj, dict) and obj.get("event") == "result" and isinstance(obj.get("result"), dict):
            resp = obj["result"].get("response")
            if isinstance(resp, str) and resp:
                final_text = resp
    if final_text:
        last_msg.write_text(final_text + "\n", encoding="utf-8")


STAGE_DATASET = {
    "stage1_wv2": "WV2",
    "stage2_gf2": "GF2",
    "stage3_wv3": "WV3",
}
STAGES = tuple(STAGE_DATASET)
STAGE_HOURS = dict(zip(STAGES, (11.0, 24.0, 24.0)))
LEGACY_ROUND_LIMIT_FLAGS = ("--max-wv2-rounds", "--max-gf2-rounds", "--max-wv3-rounds")
RUN_OPTIONS = (
    "grace_hours", "wv2_target", "continue_policy", "min_agy_weekly_pct", "on_low_quota",
    "gemini_model", "astra_model", "astra_effort", "single_stage", "ignore_quota_check",
    "max_stagnant_rounds", "router_mode",
)


def stage_target(stage: str, wv2_target: float) -> float:
    return wv2_target if stage == "stage1_wv2" else (48.0 if stage == "stage2_gf2" else 31.4)


@dataclass(frozen=True)
class RoundPlan:
    stage: str
    number: int
    hours: float
    rollback_from: dict | None = None
    cycle_cutoff: dict[str, float] | None = None

    def followed_by(self, next_number: int | None = None) -> RoundPlan:
        return RoundPlan(
            self.stage,
            self.number + 1 if next_number is None else next_number,
            self.hours,
            rollback_from=None,
            cycle_cutoff=dict(self.cycle_cutoff) if self.cycle_cutoff else None,
        )

    def cutoff_for(self, stage: str) -> float:
        if not self.cycle_cutoff:
            return 0.0
        val = self.cycle_cutoff.get(stage)
        return float(val) if isinstance(val, (int, float)) and val > 0 else 0.0

    def to_dict(self) -> dict:
        data: dict = {"stage": self.stage, "number": self.number, "hours": self.hours}
        if self.rollback_from:
            data["rollback_from"] = dict(self.rollback_from)
        if self.cycle_cutoff:
            data["cycle_cutoff"] = dict(self.cycle_cutoff)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> RoundPlan:
        raw_cutoff = data.get("cycle_cutoff")
        cutoff = None
        if isinstance(raw_cutoff, dict):
            parsed = {
                str(k): float(v)
                for k, v in raw_cutoff.items()
                if k in STAGES and isinstance(v, (int, float)) and math.isfinite(v) and v > 0
            }
            cutoff = parsed or None
        raw_rb = data.get("rollback_from")
        rb = dict(raw_rb) if isinstance(raw_rb, dict) else None
        return cls(
            data["stage"],
            int(data["number"]),
            float(data["hours"]),
            rollback_from=rb,
            cycle_cutoff=cutoff,
        )


def dataset_label(stage: str) -> str:
    return STAGE_DATASET.get(stage, stage)


def start_progress_watcher(
    agents: list[str],
    stage: str,
    round_num: int,
    clock_info: dict,
    quota_info: dict | None,
    target_psnr: float,
    stop_event: threading.Event,
    recent_events: deque[dict],
) -> threading.Thread:
    ds = dataset_label(stage)
    seen_completed: dict[str, set[str]] = {a: set() for a in agents}
    seen_failed: dict[str, set[str]] = {a: set() for a in agents}
    best_seen: dict[str, float] = {a: -1.0 for a in agents}
    target_announced: dict[str, bool] = {a: False for a in agents}
    for a in agents:
        info = audit_room(a, stage)
        for r in info["completed_runs"]:
            seen_completed[a].add(r["run"])
            best_seen[a] = max(best_seen[a], r["psnr"])
            if r["psnr"] >= target_psnr:
                target_announced[a] = True
        for r in info["failed_runs"]:
            seen_failed[a].add(r["run"])
    seen_draining = False

    def refresh() -> None:
        nonlocal seen_draining
        try:
            st = json.loads(run_panctl("status", "--jobs", check=False).stdout or "{}")
        except ValueError:
            st = {}
        phase = st.get("phase") or st.get("status") or "-"
        if phase == "draining" and not seen_draining:
            seen_draining = True
            rec = notify(
                "draining",
                f"⏳ {ds} R{round_num} 进入收尾宽限期（硬停 {fmt_cst(clock_info.get('hard_end'))}）",
                "",
            )
            recent_events.append(rec)
        rooms_snap = {}
        for a in agents:
            info = audit_room(a, stage, st.get("room_pids", {}).get(a))
            rooms_snap[a] = info
            for r in info["completed_runs"]:
                if r["run"] not in seen_completed[a]:
                    seen_completed[a].add(r["run"])
                    prev_best = best_seen[a]
                    is_new_best = r["psnr"] > prev_best
                    if is_new_best:
                        best_seen[a] = r["psnr"]
                    hit_target_first = (r["psnr"] >= target_psnr) and not target_announced[a]
                    if hit_target_first:
                        target_announced[a] = True
                    delta_s = f" (+{r['psnr'] - prev_best:.4f})" if (is_new_best and prev_best > 0) else ""
                    if hit_target_first:
                        title = f"🎉 {a} | {ds} R{round_num} | {r['model']} | 达标 PSNR {r['psnr']:.4f} (≥{target_psnr})"
                    elif is_new_best:
                        title = f"🔥 {a} | {ds} R{round_num} | {r['model']} | 新高 PSNR {r['psnr']:.4f}{delta_s}"
                    else:
                        title = f"✅ {a} | {ds} R{round_num} | {r['model']} | PSNR {r['psnr']:.4f}"
                    ev = "target_reached" if hit_target_first else ("new_best" if is_new_best else "run_complete")
                    rec = notify(ev, title, "", {"agent": a, **r})
                    recent_events.append(rec)
            for r in info["failed_runs"]:
                if r["run"] not in seen_failed[a]:
                    seen_failed[a].add(r["run"])
                    err_short = str(r.get("error") or r["state"]).splitlines()[0][:120]
                    rec = notify(
                        "run_failed",
                        f"🚨 {a} | {ds} R{round_num} | {r.get('model')} 挂掉：{err_short}",
                        "",
                        {"agent": a, **r},
                    )
                    recent_events.append(rec)
        update_progress_board({
            "stage": stage,
            "round": round_num,
            "clock_phase": phase,
            "proposal_end_cst": fmt_cst(clock_info.get("proposal_end") or clock_info.get("end")),
            "hard_end_cst": fmt_cst(clock_info.get("hard_end")),
            "agy_quota": quota_info,
            "rooms": rooms_snap,
            "recent_events": list(recent_events),
        })

    def loop() -> None:
        while not stop_event.is_set():
            try:
                refresh()
            except Exception:
                logging.exception("Progress poll failed, retrying on the next tick")
            stop_event.wait(60.0)

    t = threading.Thread(target=loop, daemon=True)
    t.start()
    return t


def wait_for_inflight_runs(agents: list[str], stage: str, poll_sec: float = 20.0) -> None:
    idle = False
    while True:
        st = json.loads(run_panctl("status", "--jobs").stdout)
        if not st.get("active"):
            return
        busy = any(audit_room(a, stage, st.get("room_pids", {}).get(a))["active_runs"] for a in agents)
        if not busy and idle:
            return
        idle = not busy
        time.sleep(poll_sec if busy else 1.0)


def client_session_id(agent: str, events_log: Path) -> str | None:
    event_key, event_name, id_key = {
        "astra": ("type", "thread.started", "thread_id"),
        "gemini": ("event", "init", "conversation_id"),
    }[agent]
    if events_log.is_file():
        with events_log.open(encoding="utf-8", errors="replace") as events:
            for line in events:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if isinstance(event, dict) and event.get(event_key) == event_name:
                    sid = event.get(id_key)
                    if isinstance(sid, str) and sid.strip():
                        return sid
    return None


def run_single_session(
    agent: str,
    prompt_text: str,
    session_dir: Path,
    *,
    gemini_model: str,
    astra_model: str,
    astra_effort: str,
    timeout_sec: float,
    results: dict,
) -> None:
    session_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / f"{agent}.prompt.md").write_text(prompt_text, encoding="utf-8")
    events_log = session_dir / f"{agent}.events.jsonl"
    stderr_log = session_dir / f"{agent}.stderr.log"
    last_msg = session_dir / f"{agent}.last_message.md"

    cmd, cwd = build_agent_command(
        agent,
        gemini_model=gemini_model,
        astra_model=astra_model,
        astra_effort=astra_effort,
        last_message_file=last_msg,
    )
    started = time.monotonic()
    # Each invocation starts a new headless chat, independent of its launcher.
    env = os.environ.copy()
    for key in ("CODEX_THREAD_ID", "CODEX_TOOL_CALL_ID"):
        env.pop(key, None)
    with events_log.open("wb") as out_f, stderr_log.open("wb") as err_f:
        if agent == "gemini":
            full_cmd = [*cmd, prompt_text]
            stdin_data = None
        else:
            full_cmd = cmd
            stdin_data = prompt_text.encode("utf-8")
        try:
            proc = subprocess.run(
                full_cmd,
                cwd=str(cwd),
                env=env,
                input=stdin_data,
                stdout=out_f,
                stderr=err_f,
                timeout=timeout_sec,
            )
            rc = proc.returncode
            timed_out = False
        except subprocess.TimeoutExpired:
            rc = 124
            timed_out = True
    if agent == "gemini":
        extract_gemini_last_message(events_log, last_msg)
    wall_s = round(time.monotonic() - started, 1)
    if rc != 0 or timed_out:
        tail = ""
        if stderr_log.is_file():
            lines = [ln.strip() for ln in stderr_log.read_text(errors="replace").splitlines() if ln.strip()]
            tail = lines[-1][:140] if lines else ""
        notify(
            "session_failed",
            f"🚨 {agent} 会话挂掉 (rc={rc}, timeout={timed_out})",
            tail,
            {"agent": agent, "returncode": rc, "timed_out": timed_out},
        )
    results[agent] = {
        "returncode": rc,
        "timed_out": timed_out,
        "session_id": client_session_id(agent, events_log),
        "wall_seconds": wall_s,
        "events_log": str(events_log),
        "stderr_log": str(stderr_log),
        "last_message": str(last_msg) if last_msg.is_file() else None,
    }


def check_stage_prereqs(stage: str) -> None:
    ds = STAGE_DATASET[stage].lower()
    for agent in ([SCOPE] if SCOPE else AGENT_META):
        room = BASE / "rooms" / agent
        repo = room / "work" / agent
        data = room / "data" / ds
        if data.is_symlink() or (repo / ds).resolve(strict=True) != data:
            raise SystemExit(f"Invalid room link for {agent}/{ds}")
        if ds in GROUPS and (data.stat().st_gid != GROUPS[ds] or data.stat().st_mode & 0o777 != 0o750):
            raise SystemExit(f"Invalid stage permissions on {data}")
        for split, names, files in layout(data, ds):
            order = Path(split + "_order.txt")
            source = BASE / "inputs" / (ds.upper() + "_data")
            if not (data / order).samefile(source / order):
                raise SystemExit(f"Invalid order file in {data}")
        audit = audit_room(agent, stage)
        if not audit["matches_operator_template"]:
            raise SystemExit(f"Runner or NewPan differs from the operator template in {agent}")


def cmd_check_quota(args: argparse.Namespace) -> int:
    q = check_agy_quota(args.min_agy_weekly_pct)
    print(json.dumps(q, ensure_ascii=False, indent=2))
    return 0 if q["ok"] else 2


def cmd_dry_run(args: argparse.Namespace) -> int:
    agents = [a.strip() for a in args.agents.split(",") if a.strip()]
    quota = check_agy_quota(args.min_agy_weekly_pct)
    report = {
        "timestamp_utc": utc_now(),
        "clock_status": json.loads(run_panctl("status").stdout),
        "agy_quota": quota,
        "rendered_prompts_verified": {},
        "client_commands": {},
        "room_audits": {},
    }
    for stage, rounds in [("stage1_wv2", [1, 2]), ("stage2_gf2", [1]), ("stage3_wv3", [1])]:
        for r in rounds:
            key = f"{stage}_r{r}"
            report["rendered_prompts_verified"][key] = {}
            for agent in agents:
                txt = render_prompt(agent, stage, r)
                report["rendered_prompts_verified"][key][agent] = {
                    "chars": len(txt),
                    "sha256": hashlib.sha256(txt.encode()).hexdigest()[:16],
                    "placeholders_remaining": 0,
                }
    tmp_dir = AUDIT / "handoff" / "dry_run_preview"
    for agent in agents:
        cmd, cwd = build_agent_command(
            agent,
            gemini_model=args.gemini_model,
            astra_model=args.astra_model,
            astra_effort=args.astra_effort,
            last_message_file=tmp_dir / f"{agent}.last_message.md",
        )
        report["client_commands"][agent] = {"cwd": str(cwd), "argv": cmd}
        report["room_audits"][agent] = audit_room(agent, args.stage)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    clock = json.loads(run_panctl("status", "--jobs").stdout)
    agents = [a.strip() for a in args.agents.split(",") if a.strip()]
    out = {
        "timestamp_utc": utc_now(),
        "stage": args.stage,
        "clock_status": clock,
        "agy_quota": check_agy_quota(args.min_agy_weekly_pct),
        "rooms": {a: audit_room(a, args.stage, clock.get("room_pids", {}).get(a)) for a in agents},
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def enforce_quota_before_round(
    agents: list[str],
    stage: str,
    round_num: int,
    min_weekly_pct: float,
    on_low_quota: str,
    ignore_quota: bool,
    recent_events: deque[dict],
) -> tuple[bool, dict | None]:
    if "gemini" not in agents or ignore_quota:
        return True, None
    while True:
        q = check_agy_quota(min_weekly_pct)
        if q["ok"]:
            return True, q
        ds = dataset_label(stage)
        title = f"⏸️ 暂停 {ds} R{round_num}：AGY 周余量 {q['weekly_remaining_pct']}% (<{min_weekly_pct}%)"
        body = f"预计重置 {q['weekly_reset_cst']}" + (f" | {q['error']}" if q.get("error") else "")
        rec = notify("quota_pause", title, body, q)
        recent_events.append(rec)
        update_progress_board({
            "stage": stage,
            "round": round_num,
            "clock_phase": "paused_low_quota",
            "agy_quota": q,
            "decision": "paused_low_agy_weekly_quota",
            "rooms": {a: audit_room(a, stage) for a in agents},
            "recent_events": list(recent_events),
        })
        if on_low_quota != "wait" or not q.get("weekly_reset_utc"):
            return False, q
        reset_dt = datetime.fromisoformat(q["weekly_reset_utc"].replace("Z", "+00:00"))
        wait_sec = max(60.0, (reset_dt - datetime.now(timezone.utc)).total_seconds() + 300.0)
        print(f"[{utc_now()}] Sleeping {round(wait_sec/60, 1)} min until AGY weekly reset ({q['weekly_reset_cst']})...", flush=True)
        time.sleep(wait_sec)


def run_session_checked(agent, prompt, session_dir, **kwargs):
    results = kwargs["results"]
    try:
        run_single_session(agent, prompt, session_dir, **kwargs)
    except Exception as exc:
        logging.exception("Session failed for %s", agent)
        results[agent] = dict(returncode=1, error=f"{type(exc).__name__}: {exc}")
    finally:
        results.setdefault(agent, dict(returncode=1, error="Session returned no result"))


def resume_command(args, plan, *, allow_rerun=False):
    opts = ["python3", "-B", "operator/launch_auto.py", "run",
            "--stage", plan.stage, "--start-round", str(plan.number), "--hours", str(plan.hours)]
    if not allow_rerun:
        opts.append("--require-unstarted-round")
    if plan.rollback_from:
        opts.extend(["--rollback-from", f"{plan.rollback_from['stage']}:{plan.rollback_from['round']}"])
    if plan.cycle_cutoff:
        opts.extend(["--cycle-cutoff", json.dumps(plan.cycle_cutoff, sort_keys=True, separators=(",", ":"))])
    for key in ("agents", "grace_hours", "wv2_target", "continue_policy", "min_agy_weekly_pct",
                "on_low_quota", "gemini_model", "astra_model", "astra_effort"):
        opts.extend(["--" + key.replace("_", "-"), str(getattr(args, key))])
    router_mode = getattr(args, "router_mode", "model")
    if router_mode != "model":
        opts.extend(["--router-mode", str(router_mode)])
    if getattr(args, "max_stagnant_rounds", 0):
        opts.extend(["--max-stagnant-rounds", str(args.max_stagnant_rounds)])
    for key in ("single_stage", "ignore_quota_check"):
        if getattr(args, key):
            opts.append("--" + key.replace("_", "-"))
    if SCOPE:
        opts = ["env", f"PAN_ROOM_SCOPE={SCOPE}", *opts]
    return shlex.join(opts)


class SessionIdIndex:
    """Keep exact reuse detection on disk even for a long-lived orchestrator."""

    def __init__(self, directory: Path):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)

    def _path(self, sid: str) -> Path:
        return self.directory / hashlib.sha256(sid.encode()).hexdigest()

    def __contains__(self, sid: str) -> bool:
        return self._path(sid).exists()

    def add(self, sid: str) -> None:
        self._path(sid).touch(exist_ok=True)


def previous_session_ids(agents):
    sessions_dir = AUDIT / "sessions"
    indexes = {a: SessionIdIndex(sessions_dir / ".ids" / a) for a in agents}
    for agent, index in indexes.items():
        for path in sessions_dir.glob(f"*/{agent}.events.jsonl"):
            sid = client_session_id(agent, path)
            if sid and sid not in index:
                index.add(sid)
    return indexes


def submission_errors(agents, results, audits, used_ids=None):
    errors = []
    for agent in agents:
        session = results.get(agent, {})
        if session.get("returncode") != 0 or session.get("timed_out"):
            errors.append(f"{agent}: client failed or missing exit record")
        if used_ids is not None:
            sid = session.get("session_id")
            if not sid:
                errors.append(f"{agent}: missing client session ID")
            elif sid in used_ids[agent]:
                errors.append(f"{agent}: client reused session ID {sid}")
            else:
                used_ids[agent].add(sid)
        info = audits[agent]
        for key in ("best_run", "matches_operator_template", "final_md_exists",
                    "research_md_exists", "tag_matches_submission"):
            if not info.get(key):
                errors.append(f"{agent}: missing or invalid {key}")
        best = info.get("best_run") or {}
        best_params = best.get("parameters")
        if best_params is not None and (type(best_params) is not int or not 0 < best_params < MAX_MODEL_PARAMS):
            errors.append(f"{agent}: best_run parameters {best_params} violates < {MAX_MODEL_PARAMS} budget")
        if info.get("dirty"):
            errors.append(f"{agent}: uncommitted changes")
    return errors


def preflight_clients(args, agents, plan):
    prompts = {}
    default_hours = STAGE_HOURS[plan.stage]
    budget_note = f"研究预算为 {plan.hours:g} 小时"
    if not math.isclose(plan.hours, default_hours):
        budget_note += f"（覆盖模板默认 {default_hours:g} 小时）"
    if plan.rollback_from:
        rb_stage = plan.rollback_from["stage"]
        rb_round = plan.rollback_from["round"]
        rb_ds = STAGE_DATASET[rb_stage].lower()
        rb_label = dataset_label(rb_stage)
        intro = (
            f"本轮为从 {rb_label} Round {rb_round} 回撤至 {dataset_label(plan.stage)} 的第 {plan.number} 轮，本轮从独立的新对话开始。"
            f"{budget_note}，实际开钟与截止时间以 /etc/round.json 为准。"
            f"工作区中同时保留了你此前生成的 `reports/{rb_ds}/FINAL.md` 与 `reports/{rb_ds}/RESEARCH.md`。"
            "请通过工作区中已提交的代码、报告与本阶段运行记录接续进度，每轮使用新的运行名。\n\n"
        )
    else:
        intro = (
            f"当前为 {dataset_label(plan.stage)} 第 {plan.number} 轮，本轮从独立的新对话开始。"
            f"{budget_note}，实际开钟与截止时间以 /etc/round.json 为准。"
            "请通过工作区中已提交的代码、报告与本阶段运行记录接续进度，每轮使用新的运行名。\n\n"
        )
    if plan.number > 1 and plan.stage != "stage1_wv2":
        dataset = STAGE_DATASET[plan.stage].lower()
        intro += (
            f"请先复盘 reports/{dataset}/RESEARCH.md、reports/{dataset}/FINAL.md "
            "和已有训练评测记录，找出未达标的具体原因，基于证据设计本轮实验，避免重复已完成的训练。"
            f"下方正文中的示例运行名（如 `main300`/`short01`）仅用于首轮，本轮必须改用带轮次前缀的新唯一运行名（如 `r{plan.number}_main300`）。\n\n"
        )
    for a in agents:
        prompts[a] = intro + render_prompt(a, plan.stage, plan.number)
        cmd, cwd = build_agent_command(a, gemini_model=args.gemini_model, astra_model=args.astra_model,
                                      astra_effort=args.astra_effort, last_message_file=AUDIT / "preview.md")
        if not cwd.is_dir() or not os.access(cmd[0], os.X_OK):
            raise RuntimeError(f"Unavailable client for {a}: {cmd[0]}")
        if a == "gemini":
            config = json.loads((cwd / ".agents/mcp_config.json").read_text())
            server = config["mcpServers"]["pan_room"]
            srv_args = server.get("args")
            if (not isinstance(srv_args, list) or len(srv_args) != 3
                    or srv_args[0] != "-B" or srv_args[2] != a
                    or Path(srv_args[1]).resolve() != Path(MCP_SCRIPT).resolve()
                    or not os.access(server["command"], os.X_OK)):
                raise RuntimeError("Invalid Gemini pan_room config")
            json.loads((CLIENTS / "gemini_isolated_settings.json").read_text())
    return prompts


def parse_rollback_from_arg(value: str | None) -> dict | None:
    if not value:
        return None
    parts = value.split(":", 1)
    if len(parts) != 2 or parts[0] not in STAGES:
        raise SystemExit(f"Invalid --rollback-from value: {value!r} (expected <stage>:<round>)")
    try:
        rnum = int(parts[1])
    except ValueError as exc:
        raise SystemExit(f"Invalid --rollback-from round: {value!r}") from exc
    if rnum < 1:
        raise SystemExit(f"Invalid --rollback-from round: {value!r}")
    return {"stage": parts[0], "round": rnum, "dataset": STAGE_DATASET[parts[0]].lower()}


def parse_cycle_cutoff_arg(value: str | None) -> dict[str, float] | None:
    if not value:
        return None
    try:
        parsed = json.loads(value)
    except ValueError as exc:
        raise SystemExit(f"Invalid --cycle-cutoff JSON: {value!r}") from exc
    if not isinstance(parsed, dict):
        raise SystemExit(f"Invalid --cycle-cutoff object: {value!r}")
    out = {}
    for k, v in parsed.items():
        if k not in STAGES or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
            raise SystemExit(f"Invalid --cycle-cutoff entry: {k!r}={v!r}")
        out[k] = float(v)
    return out or None


def new_plan(stage, number=1, *, hours=None, rollback_from=None, cycle_cutoff=None):
    return RoundPlan(
        stage,
        number,
        STAGE_HOURS[stage] if hours is None else hours,
        rollback_from=dict(rollback_from) if rollback_from else None,
        cycle_cutoff=dict(cycle_cutoff) if cycle_cutoff else None,
    )


def read_history(agents):
    """Keep the chronologically latest summary and the highest recorded round per stage."""
    latest, latest_key = None, None
    highest_rounds = {}
    for stage in STAGES:
        for path in (AUDIT / "handoff").glob(f"{stage}_r*_summary.json"):
            summary = json.loads(path.read_text())
            participants = summary.get("sessions") or summary.get("clock", {}).get("participants")
            if participants and set(participants) != set(agents):
                continue
            summary.setdefault("stage", stage)  # Older WV2 summaries omitted this field.
            highest_rounds[stage] = max(highest_rounds.get(stage, 0), summary["round"])
            key = (
                parse_iso_timestamp(summary.get("timestamp_utc")),
                STAGES.index(stage),
                summary["round"],
                path.name,
            )
            if latest_key is None or key > latest_key:
                latest, latest_key = summary, key
    return latest, highest_rounds


def archived_legacy_round(previous, agents):
    """Read enough of the legacy round record to safely recalculate its handoff."""
    sessions = previous.get("sessions", {})
    reached = previous.get("target_reached", {})
    if (previous.get("submission_errors") != [] or set(sessions) != set(agents)
            or set(reached) != set(agents) or any(type(reached[a]) is not bool for a in agents)
            or any(sessions[a].get("returncode") != 0 or sessions[a].get("timed_out") for a in agents)):
        return None
    try:
        archive = json.loads(previous["archive_stdout"])
        archived_round = Path(archive["path"]).resolve()
        if archive.get("archived") is not True or archived_round.parent != (AUDIT / "rounds").resolve():
            return None
        clock = json.loads((archived_round / "round.json").read_text())
        if (clock["status"] not in {"finished", "stopped"} or set(clock["participants"]) != set(agents)
                or clock["stage"] != previous["stage"] or clock["round"] != previous["round"]
                or clock["start"] != previous["clock"]["start"]):
            return None
    except (OSError, KeyError, ValueError, TypeError):
        return None
    return new_plan(previous["stage"], previous["round"], hours=clock.get("budget_hours"))


def select_rounds(args, previous, highest_rounds, agents):
    """Resume the latest formal handoff unless an explicit round is requested."""
    stage = args.stage or STAGES[0]
    hours = None if args.default_hours else args.hours
    if args.start_round is not None:
        return new_plan(
            stage,
            args.start_round,
            hours=hours,
            rollback_from=parse_rollback_from_arg(getattr(args, "rollback_from", None)),
            cycle_cutoff=parse_cycle_cutoff_arg(getattr(args, "cycle_cutoff", None)),
        )
    if previous is None:
        return new_plan(stage, hours=hours)
    saved_options = previous.get("run_options", {})
    recovered = argparse.Namespace(**vars(args))
    for key in RUN_OPTIONS:
        if key in saved_options and key not in args.explicit_flags:
            setattr(recovered, key, saved_options[key])
    if recovered.continue_policy == "always":
        recovered.continue_policy = "both"
    recorded = previous.get("next_plan")
    if recorded is not None:
        plan = RoundPlan.from_dict(recorded)
    elif previous["handoff_decision"] == "auto_handoff_next_round":
        plan = new_plan(previous["stage"], previous["round"] + 1)
    else:
        plan = None
    was_capped = previous["handoff_decision"] == "stop_max_rounds_reached"
    was_forced_same_stage = (
        previous["handoff_decision"] == "auto_handoff_next_round"
        and saved_options.get("continue_policy") == "always"
    )
    if was_capped or was_forced_same_stage:
        archived_round = archived_legacy_round(previous, agents)
        if archived_round:
            _, plan = fallback_route_after_round(recovered, archived_round, previous["target_reached"], (), highest_rounds)
    if plan is not None and (args.stage is None or args.stage in (previous["stage"], plan.stage)):
        if not (recovered.single_stage and plan.stage != previous["stage"] and plan.stage != args.stage):
            for key in RUN_OPTIONS:
                setattr(args, key, getattr(recovered, key))
            return RoundPlan(
                plan.stage,
                plan.number,
                plan.hours if hours is None else hours,
                rollback_from=plan.rollback_from,
                cycle_cutoff=plan.cycle_cutoff,
            )
    if (args.stage and STAGES.index(args.stage) > STAGES.index(previous["stage"])
            and args.stage not in highest_rounds):
        return new_plan(args.stage, hours=hours)
    raise SystemExit("No pending handoff for this stage. Specify --start-round to start an explicit round.")


def effective_best_run(audit: dict) -> dict | None:
    if "cycle_best_run" in audit:
        return audit.get("cycle_best_run")
    return audit.get("best_run")


def build_router_command(
    agent: str,
    *,
    gemini_model: str,
    astra_model: str,
    astra_effort: str,
    last_message_file: Path,
) -> tuple[list[str], Path]:
    cwd = CLIENTS / "router_workspace"
    cwd.mkdir(parents=True, exist_ok=True)
    if agent == "astra":
        cmd = [
            CODEX_BIN, "exec",
            "--ignore-user-config",
            "--ignore-rules",
            "--ephemeral",
            "--skip-git-repo-check",
            "--disable", "shell_tool",
            "--disable", "browser_use",
            "--disable", "computer_use",
            "--disable", "apps",
            "-C", str(cwd),
            "-m", astra_model,
            "-c", f'model_reasoning_effort="{astra_effort}"',
            "--json",
            "-o", str(last_message_file),
            "-",
        ]
        return cmd, cwd
    if agent == "gemini":
        settings_file = CLIENTS / "gemini_router_settings.json"
        if not settings_file.is_file():
            settings_file.write_text(json.dumps({
                "toolPermission": "always-proceed",
                "enableTerminalSandbox": False,
                "allowNonWorkspaceAccess": False,
                "permissions": {
                    "allow": [],
                    "deny": ["command(*)", "read_file(*)", "write_file(*)", "read_url(*)", "execute_url(*)", "mcp(*)"],
                },
            }, indent=2) + "\n")
        cmd = [
            AGY_BIN,
            "--model", gemini_model,
            "--disable-slash-commands",
            "--output-format", "stream-json",
            "--print-timeout", f"{int(ROUTER_TIMEOUT_SEC)}s",
            "--settings", str(settings_file),
            "--print",
        ]
        return cmd, cwd
    raise ValueError(f"Unknown agent: {agent}")


def _read_bounded_text(path: Path, max_chars: int) -> str:
    if not path.is_file():
        return ""
    try:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return ""
    if len(text) <= max_chars:
        return text
    head = int(max_chars * 0.65)
    tail = max_chars - head - 40
    return text[:head] + "\n\n... [内容过长已截断中间部分] ...\n\n" + text[-max(0, tail):]


def _truncate_utf8(text: str, max_bytes: int) -> str:
    encoded = text.encode("utf-8")
    if len(encoded) <= max_bytes:
        return text
    return encoded[:max_bytes].decode("utf-8", errors="ignore")


def build_router_prompt(
    agent: str,
    plan: RoundPlan,
    audit: dict,
    *,
    wv2_target: float,
) -> str:
    repo = Path(audit.get("repo") or (BASE / "rooms" / agent / "work" / agent))
    agents_md_path = repo / "AGENTS.md"
    if not agents_md_path.is_file():
        agents_md_path = BASE / "template" / "AGENTS.md"
    agents_md = _read_bounded_text(agents_md_path, 12_000)
    try:
        stage_prompt = render_prompt(agent, plan.stage, plan.number)
    except Exception:
        stage_prompt = ""

    report_paths = {
        "stage1_wv2": repo / "FINAL.md",
        "stage2_gf2": repo / "reports" / "gf2" / "FINAL.md",
        "stage3_wv3": repo / "reports" / "wv3" / "FINAL.md",
    }
    current_final = _read_bounded_text(report_paths[plan.stage], 16_000)
    other_finals = []
    for st in STAGES:
        if st == plan.stage:
            continue
        txt = _read_bounded_text(report_paths[st], 6_000)
        if txt:
            other_finals.append(f"### 已有归档报告：{dataset_label(st)} ({report_paths[st].relative_to(repo).as_posix()})\n\n{txt}")

    eff_best = effective_best_run(audit)
    hist_best = audit.get("best_run")
    target = stage_target(plan.stage, wv2_target)
    reached_now = bool(eff_best and eff_best.get("psnr", -1.0) >= target)
    rb_note = ""
    if plan.rollback_from:
        rb_note = f"\n- 回撤来源：从 {dataset_label(plan.rollback_from['stage'])} Round {plan.rollback_from['round']} 回撤"
    cutoff_note = ""
    if plan.cutoff_for(plan.stage) > 0:
        cutoff_note = (
            f"\n- 当前周期（回撤后）合规最高分："
            + (f"{eff_best.get('model', '-')} PSNR={eff_best['psnr']:.4f} dB (params={eff_best.get('parameters')})"
               if eff_best else "暂无回撤后新完成的合规训练")
        )
    hist_line = (
        f"{hist_best.get('model', '-')} PSNR={hist_best['psnr']:.4f} dB (params={hist_best.get('parameters')})"
        if hist_best else "无"
    )

    sections = [
        f"# 轮间阶段选择（{agent} · 刚结束 {dataset_label(plan.stage)} Round {plan.number}）",
        (
            "## 客观审计摘要\n"
            f"- 刚结束阶段：`{plan.stage}`（{dataset_label(plan.stage)}）Round {plan.number}{rb_note}\n"
            f"- 三阶段参考目标：WV2 ≥ {wv2_target:g} dB | GF2 ≥ 48.0 dB | WV3 ≥ 31.4 dB\n"
            f"- 本阶段历史合规最高分：{hist_line}{cutoff_note}\n"
            f"- 本阶段当前周期是否达标（≥ {target:g} dB）：{'是' if reached_now else '否'}"
        ),
    ]
    if current_final:
        sections.append(f"## 你刚提交的本阶段交付报告（{dataset_label(plan.stage)} FINAL.md）\n\n{current_final}")
    if other_finals:
        sections.append("## 工作区中其他阶段已有交付报告\n\n" + "\n\n".join(other_finals))
    if agents_md:
        sections.append(f"## 原版 AGENTS.md\n\n{agents_md}")
    if stage_prompt:
        sections.append(f"## 本轮使用的原版阶段提示词（{plan.stage}）\n\n{stage_prompt}")

    question = (
        "## 决策输出要求\n"
        f"上一轮（{dataset_label(plan.stage)} Round {plan.number}）已结束并通过合规检查。\n"
        "请严格依据上面原版 `AGENTS.md` 与原阶段提示词中的阶段目标、L1/L2/L3 递进与回撤原则，"
        "结合你自己刚提交的报告和客观实测分数，从下面 4 个动作中选择 1 个，决定下一轮应加载哪份原版提示词（或正式结束）：\n"
        '- `"stage1_wv2"`：加载 `stage1_wv2_continue.md`，继续或回撤至 WV2（11h）\n'
        '- `"stage2_gf2"`：加载 `stage2_gf2.md`，进入或继续 GF2（24h）\n'
        '- `"stage3_wv3"`：加载 `stage3_wv3.md`，进入或继续 WV3（24h）\n'
        '- `"done"`：三阶段目标均已达成，正式结束研究\n\n'
        "请只输出一个 JSON 对象，不要附加任何其他文字或工具调用：\n"
        '{"action": "stage1_wv2|stage2_gf2|stage3_wv3|done", "reason": "一句话说明依据"}'
    )
    sections.append(question)
    full = "\n\n---\n\n".join(sections)
    if len(full.encode("utf-8")) <= ROUTER_MAX_BYTES:
        return full
    # Keep header, current FINAL.md, AGENTS.md, and question intact; trim older/prompt sections if oversized.
    compact_sections = [
        sections[0],
        sections[1],
        f"## 你刚提交的本阶段交付报告（{dataset_label(plan.stage)} FINAL.md）\n\n{_read_bounded_text(report_paths[plan.stage], 10_000)}" if current_final else "",
        f"## 原版 AGENTS.md\n\n{_read_bounded_text(agents_md_path, 9_000)}" if agents_md else "",
        f"## 本轮使用的原版阶段提示词（{plan.stage}）\n\n{stage_prompt[:6_000]}" if stage_prompt else "",
        question,
    ]
    compact = "\n\n---\n\n".join(s for s in compact_sections if s)
    return _truncate_utf8(compact, ROUTER_MAX_BYTES)


def parse_router_decision(text: str) -> dict | None:
    if not text or not isinstance(text, str):
        return None
    candidates = [text.strip()]
    for match in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE):
        candidates.append(match.group(1).strip())
    decoder = json.JSONDecoder()
    for i in range(len(text) - 1, -1, -1):
        if text[i] == "{":
            try:
                obj, _ = decoder.raw_decode(text[i:])
            except ValueError:
                continue
            if isinstance(obj, dict) and obj.get("action") in ROUTER_ACTIONS:
                return {"action": obj["action"], "reason": str(obj.get("reason") or "").strip()[:300]}
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except ValueError:
            continue
        if isinstance(obj, dict) and obj.get("action") in ROUTER_ACTIONS:
            return {"action": obj["action"], "reason": str(obj.get("reason") or "").strip()[:300]}
    return None


def query_model_router(
    agent: str,
    prompt_text: str,
    session_dir: Path,
    *,
    gemini_model: str,
    astra_model: str,
    astra_effort: str,
    max_attempts: int = 2,
    timeout_sec: float = ROUTER_TIMEOUT_SEC,
) -> dict:
    session_dir.mkdir(parents=True, exist_ok=True)
    (session_dir / f"{agent}.router.prompt.md").write_text(prompt_text, encoding="utf-8")
    env = os.environ.copy()
    for key in ("CODEX_THREAD_ID", "CODEX_TOOL_CALL_ID"):
        env.pop(key, None)
    last_error = "unknown router error"
    for attempt in range(1, max_attempts + 1):
        events_log = session_dir / f"{agent}.router.attempt{attempt}.events.jsonl"
        stderr_log = session_dir / f"{agent}.router.attempt{attempt}.stderr.log"
        last_msg = session_dir / f"{agent}.router.attempt{attempt}.last_message.md"
        try:
            cmd, cwd = build_router_command(
                agent,
                gemini_model=gemini_model,
                astra_model=astra_model,
                astra_effort=astra_effort,
                last_message_file=last_msg,
            )
            with events_log.open("wb") as out_f, stderr_log.open("wb") as err_f:
                if agent == "gemini":
                    full_cmd = [*cmd, prompt_text]
                    stdin_data = None
                else:
                    full_cmd = cmd
                    stdin_data = prompt_text.encode("utf-8")
                proc = subprocess.run(
                    full_cmd,
                    cwd=str(cwd),
                    env=env,
                    input=stdin_data,
                    stdout=out_f,
                    stderr=err_f,
                    timeout=timeout_sec,
                )
            if agent == "gemini":
                extract_gemini_last_message(events_log, last_msg)
            raw_text = last_msg.read_text(encoding="utf-8", errors="replace") if last_msg.is_file() else ""
            parsed = parse_router_decision(raw_text)
            if proc.returncode == 0 and parsed is not None:
                result = {
                    "ok": True,
                    "agent": agent,
                    "action": parsed["action"],
                    "reason": parsed["reason"],
                    "attempts": attempt,
                    "raw_response": raw_text[:600],
                }
                (session_dir / f"{agent}.router.json").write_text(
                    json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
                return result
            last_error = f"rc={proc.returncode}, unparseable={parsed is None}, response={raw_text.strip()[:160]!r}"
        except subprocess.TimeoutExpired:
            last_error = f"router timed out after {timeout_sec:g}s"
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
    result = {
        "ok": False,
        "agent": agent,
        "action": None,
        "reason": "",
        "attempts": max_attempts,
        "error": last_error,
    }
    (session_dir / f"{agent}.router.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return result


def next_round_number_for_target(plan: RoundPlan, target_stage: str, highest_rounds: dict | None, *, is_rollback: bool) -> int:
    highest = highest_rounds or {}
    if target_stage == plan.stage:
        return max(plan.number, highest.get(target_stage, 0)) + 1
    if is_rollback:
        return highest.get(target_stage, 0) + 1
    # Advancing forward: after a rollback cycle (cutoff active on target_stage), continue from highest+1;
    # otherwise start at round 1 so accidental reruns of an earlier stage still trip the duplicate guard.
    if plan.cutoff_for(target_stage) > 0:
        return highest.get(target_stage, 0) + 1
    return 1


def fallback_route_after_round(args, plan, reached, errors, highest_rounds=None, *, stagnant_rounds=0):
    if errors:
        return "stop_incomplete_round", None
    target_met = any(reached.values()) if args.continue_policy == "either" else all(reached.values())
    if not target_met:
        limit = getattr(args, "max_stagnant_rounds", 0) or 0
        if limit > 0 and stagnant_rounds >= limit:
            return "stop_stagnant_rounds", None
        next_num = next_round_number_for_target(plan, plan.stage, highest_rounds, is_rollback=False)
        return "auto_handoff_next_round", plan.followed_by(next_num)
    index = STAGES.index(plan.stage)
    if not args.single_stage and index + 1 < len(STAGES):
        next_stage = STAGES[index + 1]
        next_num = next_round_number_for_target(plan, next_stage, highest_rounds, is_rollback=False)
        return "auto_handoff_next_stage", new_plan(next_stage, next_num, cycle_cutoff=plan.cycle_cutoff)
    return ("target_reached" if args.continue_policy == "either" else "target_reached_all"), None


def apply_routing_guardrail(args, plan: RoundPlan, target_met: bool, chosen: str) -> tuple[str, str | None]:
    """Only block clearly invalid actions (e.g. premature forward jump below target); never block valid model choices."""
    cur_idx = STAGES.index(plan.stage)
    if args.single_stage:
        if chosen == plan.stage:
            return chosen, None
        if chosen == "done" and target_met:
            return "done", None
        if target_met:
            return "done", "single_stage_completed"
        return plan.stage, "blocked_premature_advance_below_target"

    if not target_met:
        if chosen == "done" or (chosen in STAGES and STAGES.index(chosen) > cur_idx):
            return plan.stage, "blocked_premature_advance_below_target"
        return chosen, None

    # target_met is True
    if chosen == "done":
        if cur_idx == len(STAGES) - 1:
            return "done", None
        return STAGES[cur_idx + 1], "blocked_premature_done_before_final_stage"
    if chosen in STAGES and STAGES.index(chosen) > cur_idx + 1:
        return STAGES[cur_idx + 1], "blocked_stage_skip"
    return chosen, None


def build_plan_from_action(
    args,
    plan: RoundPlan,
    action: str,
    highest_rounds: dict | None,
) -> tuple[str, RoundPlan | None]:
    cur_idx = STAGES.index(plan.stage)
    if action == "done":
        return ("target_reached" if args.continue_policy == "either" else "target_reached_all"), None
    target_idx = STAGES.index(action)
    if target_idx == cur_idx:
        next_num = next_round_number_for_target(plan, action, highest_rounds, is_rollback=False)
        return "auto_handoff_next_round", plan.followed_by(next_num)
    if target_idx > cur_idx:
        next_num = next_round_number_for_target(plan, action, highest_rounds, is_rollback=False)
        return "auto_handoff_next_stage", new_plan(action, next_num, cycle_cutoff=plan.cycle_cutoff)
    # Full automatic rollback to an earlier stage (e.g. GF2/WV3 -> WV2).
    rb_ts = time.time()
    new_cutoff = dict(plan.cycle_cutoff or {})
    for s in STAGES[target_idx:]:
        new_cutoff[s] = rb_ts
    rollback_info = {
        "stage": plan.stage,
        "round": plan.number,
        "dataset": STAGE_DATASET[plan.stage].lower(),
        "timestamp_utc": utc_now(),
    }
    next_num = next_round_number_for_target(plan, action, highest_rounds, is_rollback=True)
    return "auto_handoff_rollback", new_plan(
        action,
        next_num,
        rollback_from=rollback_info,
        cycle_cutoff=new_cutoff,
    )


def route_after_round(
    args,
    plan: RoundPlan,
    reached: dict[str, bool],
    errors: list[str],
    *,
    agents: list[str] | None = None,
    audits: dict[str, dict] | None = None,
    session_dir: Path | None = None,
    highest_rounds: dict | None = None,
    stagnant_rounds: int = 0,
) -> tuple[str, RoundPlan | None, dict]:
    if errors:
        return "stop_incomplete_round", None, {"mode": "submission_error"}
    target_met = any(reached.values()) if args.continue_policy == "either" else all(reached.values())
    if not target_met:
        limit = getattr(args, "max_stagnant_rounds", 0) or 0
        if limit > 0 and stagnant_rounds >= limit:
            return "stop_stagnant_rounds", None, {"mode": "stagnant_circuit_breaker"}

    fallback_decision, fallback_plan = fallback_route_after_round(
        args, plan, reached, errors, highest_rounds, stagnant_rounds=stagnant_rounds
    )
    router_mode = getattr(args, "router_mode", "model")
    if router_mode != "model" or not agents or not audits or session_dir is None:
        return fallback_decision, fallback_plan, {"mode": "rule"}

    decisions = {}
    for agent in agents:
        rprompt = build_router_prompt(agent, plan, audits[agent], wv2_target=args.wv2_target)
        decisions[agent] = query_model_router(
            agent,
            rprompt,
            session_dir,
            gemini_model=args.gemini_model,
            astra_model=args.astra_model,
            astra_effort=args.astra_effort,
        )

    if not all(d.get("ok") for d in decisions.values()):
        failed = {a: d.get("error") for a, d in decisions.items() if not d.get("ok")}
        return fallback_decision, fallback_plan, {
            "mode": "fallback_on_error",
            "decisions": decisions,
            "fallback_errors": failed,
        }

    chosen_actions = [decisions[a]["action"] for a in agents]
    if len(set(chosen_actions)) == 1:
        raw_action = chosen_actions[0]
    else:
        # Multi-agent disagreement: respect continue_policy conservatively.
        cur_idx = STAGES.index(plan.stage)
        advancers = [
            decisions[a]["action"]
            for a in agents
            if reached.get(a) and (decisions[a]["action"] == "done" or STAGES.index(decisions[a]["action"]) > cur_idx)
        ]
        if args.continue_policy == "either" and advancers:
            raw_action = advancers[0]
        else:
            raw_action = plan.stage

    final_action, override = apply_routing_guardrail(args, plan, target_met, raw_action)
    decision, next_plan = build_plan_from_action(args, plan, final_action, highest_rounds)
    return decision, next_plan, {
        "mode": "model",
        "decisions": decisions,
        "raw_action": raw_action,
        "final_action": final_action,
        "guardrail_override": override,
    }


def cmd_run(args: argparse.Namespace) -> int:
    agents = [a.strip() for a in args.agents.split(",") if a.strip()]
    if SCOPE and agents != [SCOPE]:
        raise SystemExit("Participant must match the independent room")
    if (not agents or len(agents) != len(set(agents)) or not set(agents) <= AGENT_META.keys()
            or (args.start_round is not None and args.start_round < 1)
            or args.hours <= 0 or args.grace_hours < 0
            or args.max_stagnant_rounds < 0
            or not math.isfinite(args.hours + args.grace_hours) or not math.isfinite(args.wv2_target)
            or not 0 <= args.min_agy_weekly_pct <= 100):
        raise SystemExit("Invalid participants, rounds, time budget, target or quota")
    previous, highest_rounds = read_history(agents)
    plan = select_rounds(args, previous, highest_rounds, agents)
    stagnant_streak = (
        int(previous.get("stagnant_rounds", 0))
        if previous and previous.get("stage") == plan.stage
        else 0
    )
    prev_best_psnr = {}
    if previous and previous.get("stage") == plan.stage:
        for a in agents:
            best = (previous.get("audits") or {}).get(a, {}).get("best_run")
            if best and isinstance(best.get("psnr"), (int, float)):
                prev_best_psnr[a] = float(best["psnr"])
    del previous
    allow_rerun = args.start_round is not None and not args.require_unstarted_round
    used_ids = previous_session_ids(agents)
    handoff_dir = AUDIT / "handoff"
    handoff_dir.mkdir(parents=True, exist_ok=True)
    recent_events: deque[dict] = deque(maxlen=10)

    while plan is not None:
        stage, round_num = plan.stage, plan.number
        if not allow_rerun and round_num <= highest_rounds.get(stage, 0):
            raise SystemExit(f"{stage} round {round_num} already has a summary or precedes a recorded round."
                             " Specify --start-round to rerun.")
        # 1. Quota gate BEFORE reserving GPUs or starting clock!
        ok_quota, quota_info = enforce_quota_before_round(
            agents, stage, round_num, args.min_agy_weekly_pct,
            args.on_low_quota, args.ignore_quota_check, recent_events,
        )
        if not ok_quota:
            pause_path = handoff_dir / f"{stage}_r{round_num}_paused_low_quota.json"
            pause_path.write_text(json.dumps({
                "timestamp_utc": utc_now(),
                "stage": stage,
                "round": round_num,
                "handoff_decision": "paused_low_agy_weekly_quota",
                "agy_quota": quota_info,
                "resume_command": resume_command(args, plan, allow_rerun=allow_rerun),
            }, ensure_ascii=False, indent=2) + "\n")
            print(f"[{utc_now()}] Paused before Round {round_num} due to low AGY weekly quota. Details: {pause_path}", flush=True)
            return 75

        check_stage_prereqs(stage)
        prompts = preflight_clients(args, agents, plan)
        # 2. Ensure previous finished clock is archived before starting a new round
        st = json.loads(run_panctl("status").stdout)
        if st.get("active"):
            raise SystemExit("A research clock is already active. Stop/archive it before launching handoff.")
        if st.get("status") in {"finished", "stopped"}:
            if not allow_rerun and (st.get("stage"), st.get("round")) == (stage, round_num):
                raise SystemExit(f"{stage} round {round_num} already opened a clock without a summary. Inspect it before restarting.")
            run_panctl("archive", f"prior_{int(st['start'])}", str(st["start"]))
        elif st.get("status"):
            raise RuntimeError("Stale clock record needs inspection before restart")

        prior_sessions = (AUDIT / "sessions").glob(f"{stage}_r{round_num}_*/round.json")
        if not allow_rerun and any(set(json.loads(p.read_text())["agents"]) == set(agents) for p in prior_sessions):
            raise SystemExit(f"{stage} round {round_num} already started. Inspect its session logs before restarting.")
        allow_rerun = False
        print(f"[{utc_now()}] Starting {stage} Round {round_num} ({plan.hours}h + {args.grace_hours}h grace)", flush=True)
        clock_info = None
        for attempt in range(1, 4):
            res = run_panctl(
                "start",
                "--stage", stage,
                "--round", str(round_num),
                "--hours", str(plan.hours),
                "--grace-hours", str(args.grace_hours),
                check=False,
            )
            if res.returncode == 0:
                clock_info = json.loads(res.stdout)
                break
            if attempt < 3:
                time.sleep(5.0)
            else:
                raise RuntimeError(f"panctl start failed after 3 attempts: {res.stderr.strip() or res.stdout.strip()}")
        round_started = time.monotonic()
        session_tag = f"{stage}_r{round_num}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
        if os.environ.get("PAN_CLOCK_CANARY") == "1":
            session_tag = "canary_" + session_tag
        session_dir = AUDIT / "sessions" / session_tag
        session_dir.mkdir(parents=True, exist_ok=False)
        (session_dir / "round.json").write_text(json.dumps({"agents": agents, "clock": clock_info}) + "\n")

        ds = dataset_label(stage)
        quota_s = f"AGY周余量 {quota_info['weekly_remaining_pct']}%" if quota_info else ""
        rec = notify(
            "round_start",
            f"🚀 启动 {ds} R{round_num} ({'/'.join(agents)})",
            f"截止 {fmt_cst(clock_info.get('proposal_end'))}" + (f" | {quota_s}" if quota_s else ""),
            {"clock": clock_info, "agy_quota": quota_info},
        )
        recent_events.append(rec)

        target = stage_target(stage, args.wv2_target)
        stop_watcher = threading.Event()
        try:
            watcher = start_progress_watcher(agents, stage, round_num, clock_info, quota_info,
                                             target, stop_watcher, recent_events)
        except Exception:
            logging.exception("Progress watcher unavailable")
            watcher = None

        session_results: dict = {}
        threads = []
        session_timeout = max(1.0, clock_info["hard_end"] - time.time()) + 120.0
        for agent in agents:
            prompt_text = prompts[agent]
            t = threading.Thread(
                target=run_session_checked,
                args=(agent, prompt_text, session_dir),
                kwargs=dict(
                    gemini_model=args.gemini_model,
                    astra_model=args.astra_model,
                    astra_effort=args.astra_effort,
                    timeout_sec=session_timeout,
                    results=session_results,
                ),
                daemon=False,
            )
            t.start()
            threads.append(t)

        for t in threads:
            t.join()

        try:
            wait_for_inflight_runs(agents, stage)
        finally:
            stop_watcher.set()
            if watcher is not None:
                watcher.join(timeout=55)
        # Do not stop a replacement clock, or continue when archival failed.
        identity = str(clock_info["start"])
        run_panctl("stop", identity)
        archive_res = run_panctl("archive", session_tag, identity)
        if not json.loads(archive_res.stdout).get("archived"):
            raise RuntimeError("Clock archive not confirmed")

        stage_cutoff = plan.cutoff_for(stage)
        audits = {
            agent: (audit_room(agent, stage, min_complete_mtime=stage_cutoff) if stage_cutoff > 0 else audit_room(agent, stage))
            for agent in agents
        }
        target = stage_target(stage, args.wv2_target)
        reached = {}
        for agent in agents:
            eff_best = effective_best_run(audits[agent])
            reached[agent] = bool(eff_best and eff_best["psnr"] >= target)
        improved = any(
            (eff := effective_best_run(audits[a]))
            and (a not in prev_best_psnr or eff["psnr"] > prev_best_psnr[a] + 1e-6)
            for a in agents
        )
        stagnant_streak = 0 if improved else stagnant_streak + 1
        for a in agents:
            eff = effective_best_run(audits[a])
            if eff:
                prev_best_psnr[a] = max(prev_best_psnr.get(a, -math.inf), float(eff["psnr"]))

        highest_rounds[stage] = max(highest_rounds.get(stage, 0), round_num)
        errors = submission_errors(agents, session_results, audits, used_ids)
        decision, next_plan, router_meta = route_after_round(
            args,
            plan,
            reached,
            errors,
            agents=agents,
            audits=audits,
            session_dir=session_dir,
            highest_rounds=highest_rounds,
            stagnant_rounds=stagnant_streak,
        )

        post_quota = check_agy_quota(args.min_agy_weekly_pct) if ("gemini" in agents and not args.ignore_quota_check) else None
        summary = {
            "timestamp_utc": utc_now(),
            "stage": stage,
            "round": round_num,
            "rollback_from": plan.rollback_from,
            "cycle_cutoff": plan.cycle_cutoff,
            "clock": clock_info,
            "session_dir": str(session_dir),
            "sessions": session_results,
            "submission_errors": errors,
            "next_stage": next_plan.stage if next_plan else None,
            "next_round": next_plan.number if next_plan else None,
            "next_plan": next_plan.to_dict() if next_plan else None,
            "next_command": resume_command(args, next_plan) if next_plan else None,
            "run_options": {key: getattr(args, key) for key in RUN_OPTIONS},
            "audits": audits,
            "target_psnr": target,
            "target_reached": reached,
            "router": router_meta,
            "best_psnr_improved": improved,
            "stagnant_rounds": stagnant_streak,
            "post_round_agy_quota": post_quota,
            "archive_stdout": archive_res.stdout.strip(),
            "handoff_decision": decision,
        }
        summary_path = handoff_dir / f"{session_tag}_summary.json"
        tmp_summary = summary_path.with_suffix(".tmp")
        tmp_summary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        tmp_summary.replace(summary_path)

        parts = []
        for a in agents:
            best = effective_best_run(audits[a])
            parts.append(f"{a}: {best['model']} {best['psnr']:.4f}" if best else f"{a}: 无完成")
        q_tail = f" | AGY周余量 {post_quota['weekly_remaining_pct']}%" if post_quota else ""
        route_tail = f" | 下一轮 {dataset_label(next_plan.stage)} R{next_plan.number}" if next_plan else ""
        if router_meta.get("mode") == "fallback_on_error":
            route_tail += " (轮间决策异常已降级兜底)"
        elif router_meta.get("guardrail_override"):
            route_tail += f" (兜底纠偏:{router_meta['guardrail_override']})"
        if decision == "auto_handoff_rollback" and next_plan:
            ev_name = "round_rollback"
            ev_title = f"↩️ {ds} R{round_num} 全自动回撤至 {dataset_label(next_plan.stage)} R{next_plan.number}"
        elif decision == "stop_stagnant_rounds":
            ev_name = "stagnant_stop"
            ev_title = f"⏸️ {ds} R{round_num} 连续 {stagnant_streak} 轮无提升，已熔断暂停"
        elif errors:
            ev_name = "round_incomplete"
            ev_title = f"🏁 {ds} R{round_num} 收卷（{decision}）"
        else:
            ev_name = "round_complete"
            ev_title = f"🏁 {ds} R{round_num} 收卷（{decision}）"
        rec = notify(
            ev_name,
            ev_title,
            " | ".join(parts) + q_tail + route_tail,
            {"summary": str(summary_path), "next_stage": summary["next_stage"], "next_round": summary["next_round"]},
        )
        recent_events.append(rec)

        update_progress_board({
            "stage": stage,
            "round": round_num,
            "clock_phase": "finished",
            "agy_quota": post_quota or quota_info,
            "decision": decision,
            "rooms": audits,
            "recent_events": list(recent_events),
        })
        print(f"[{utc_now()}] Round {round_num} summary written to {summary_path} -> decision={decision}", flush=True)

        if errors:
            logging.error("Round incomplete: %s", errors)
            return 3
        if next_plan and next_plan.stage != stage:
            stagnant_streak = 0
            prev_best_psnr = {}
        if next_plan and next_plan.stage == stage:
            delay = MIN_ROUND_INTERVAL_SEC - (time.monotonic() - round_started)
            if delay > 0:
                time.sleep(delay)
        plan = next_plan

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    for name in ("check-quota", "dry-run", "audit", "run"):
        p = sub.add_parser(name, allow_abbrev=False)
        p.add_argument("--min-agy-weekly-pct", type=float, default=2.0,
                       help="Pause before starting a round if AGY Gemini weekly remaining quota is below this %%")
        if name == "check-quota":
            continue
        p.add_argument("--agents", default=SCOPE or "gemini,astra")
        p.add_argument("--stage", choices=STAGES, default=None if name == "run" else STAGES[0])
        p.add_argument("--gemini-model", default="gemini-4-neon-high")
        p.add_argument("--astra-model", default="gpt-6.3-astra")
        p.add_argument("--astra-effort", default="high")
        if name == "run":
            p.add_argument("--start-round", type=int, help="Explicit starting round instead of following recorded handoff")
            p.add_argument("--require-unstarted-round", action="store_true", help=argparse.SUPPRESS)
            p.add_argument("--rollback-from", default=None, help=argparse.SUPPRESS)
            p.add_argument("--cycle-cutoff", default=None, help=argparse.SUPPRESS)
            for flag in LEGACY_ROUND_LIMIT_FLAGS:
                p.add_argument(flag, type=int, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
            p.add_argument("--single-stage", action="store_true", help="Disable transitions to later datasets")
            p.add_argument("--hours", type=float, help="Override per-round hours in the first stage of this run")
            p.add_argument("--grace-hours", type=float, default=4.0)
            p.add_argument("--wv2-target", type=float, default=42.6)
            p.add_argument("--continue-policy", choices=["either", "both"], default="both",
                           type=lambda value: "both" if value == "always" else value,
                           help="Advance after either or both participants meet the dataset target")
            p.add_argument("--router-mode", choices=["model", "rule"], default="model",
                           help="Inter-round routing mode: 'model' (default, same model chooses next stage with guardrails) or 'rule'")
            p.add_argument("--on-low-quota", choices=["pause", "wait"], default="pause",
                           help="Action when AGY weekly remaining quota < threshold: pause cleanly or wait until reset")
            p.add_argument("--max-stagnant-rounds", type=int, default=0,
                           help="Optional circuit breaker: pause stage after N consecutive rounds without PSNR gain (0=unlimited)")
            p.add_argument("--ignore-quota-check", action="store_true")

    args = parser.parse_args()
    if args.cmd == "check-quota":
        return cmd_check_quota(args)
    if args.cmd == "dry-run":
        return cmd_dry_run(args)
    if args.cmd == "audit":
        return cmd_audit(args)
    try:
        ignored = [flag for flag in LEGACY_ROUND_LIMIT_FLAGS if hasattr(args, flag[2:].replace("-", "_"))]
        if ignored:
            print(f"Ignoring deprecated {', '.join(ignored)}. There is no total round limit.", file=sys.stderr)
        args.explicit_flags = {
            token[2:].split("=", 1)[0].replace("-", "_")
            for token in sys.argv[2:] if token.startswith("--")
        }
        args.default_hours = args.hours is None
        if args.hours is None:
            args.hours = STAGE_HOURS[args.stage or STAGES[0]]
        AUDIT.mkdir(parents=True, exist_ok=True)
        with (AUDIT / "handoff.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise SystemExit("An orchestrator is already active") from None
            return cmd_run(args)
    except Exception as exc:
        notify(
            "orchestrator_crash",
            "🚨 编排器异常中止",
            f"错误类型：{type(exc).__name__}\n详情：{exc}",
        )
        raise


if __name__ == "__main__":
    sys.exit(main())

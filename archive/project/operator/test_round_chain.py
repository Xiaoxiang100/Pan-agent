"""Exercise handoff with real client subprocesses and a simulated research room."""

import contextlib
import io
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import handoff


WV2 = "stage1_wv2"
GF2 = "stage2_gf2"
WV3 = "stage3_wv3"
AGENTS = ["gemini", "astra"]

CLIENT = r"""
import json
import os
from pathlib import Path
import sys
import uuid

args = sys.argv[1:]
is_codex = Path(sys.argv[0]).name == "simulated-codex"
resume_flags = {"resume", "--resume", "--continue", "--conversation", "-r"}
if not is_codex:
    resume_flags.add("-c")
assert all(arg.partition("=")[0] not in resume_flags for arg in args)
assert "CODEX_THREAD_ID" not in os.environ and "CODEX_TOOL_CALL_ID" not in os.environ
session_id = str(uuid.uuid4())
if os.environ.get("TEST_PAN_DUPLICATE_SESSION") == "1":
    session_id = Path(sys.argv[0]).name + "-stable-id"

if is_codex:
    assert args[0] == "exec" and "--ephemeral" in args and "--ignore-user-config" in args
    assert sys.stdin.read().strip()
    print(json.dumps({"type": "thread.started", "thread_id": session_id}))
    Path(args[args.index("-o") + 1]).write_text("Astra report\n")
else:
    assert "--print" in args and args[-1].strip()
    print(json.dumps({"event": "init", "conversation_id": session_id,
                      "init": {"model": args[args.index("--model") + 1]}}))
    print(json.dumps({"event": "result", "result": {"response": "Gemini report"}}))
"""


class RoundChain(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(directory)
        self.clock = None
        self.clock_steps = []
        self.started = []
        self.max_starts = 16
        self.participants = AGENTS
        self.points = {
            (WV2, 1): 42.3,
            (WV2, 2): 43.0,
            (GF2, 1): 47.9,
            (GF2, 2): 48.8,
            (WV3, 1): 31.3,
            (WV3, 2): 31.5,
        }
        self.healthy_quota = {"ok": True, "weekly_remaining_pct": 10.0}
        self.quota_pauses = False

        clients = self.root / "clients"
        gemini_config = clients / "gemini_workspace" / ".agents"
        gemini_config.mkdir(parents=True)
        (gemini_config / "mcp_config.json").write_text(json.dumps({
            "mcpServers": {
                "pan_room": {"command": sys.executable, "args": ["-B", handoff.MCP_SCRIPT, "gemini"]},
            },
        }))
        (clients / "gemini_isolated_settings.json").write_text("{}")
        astra_bin, gemini_bin = (self.root / f"simulated-{name}" for name in ("codex", "agy"))
        for binary in (astra_bin, gemini_bin):
            binary.write_text(f"#!{sys.executable}\n{CLIENT}")
            binary.chmod(0o700)

        self.enterContext(patch.multiple(
            handoff, AUDIT=self.root / "audit", SCOPE="", CLIENTS=clients,
            CODEX_BIN=str(astra_bin), AGY_BIN=str(gemini_bin),
        ))
        self.enterContext(patch.object(handoff, "MIN_ROUND_INTERVAL_SEC", 0, create=True))
        self.enterContext(patch.dict(os.environ, {"PAN_CLOCK_CANARY": "0"}))
        os.environ.pop("CODEX_THREAD_ID", None)
        os.environ.pop("CODEX_TOOL_CALL_ID", None)
        self.notifications = self.enterContext(patch.object(handoff, "notify", return_value={}))
        self.router_responses = None
        self.router_mock = self.enterContext(patch.object(handoff, "query_model_router", side_effect=self._router))
        for name, kwargs in (
            ("update_progress_board", {}),
            ("check_stage_prereqs", {}),
            ("start_progress_watcher", {"return_value": None}),
            ("check_agy_quota", {"side_effect": self.quota}),
            ("run_panctl", {"side_effect": self.panctl}),
            ("wait_for_inflight_runs", {"side_effect": self.finish_runs}),
            ("audit_room", {"side_effect": self.audit}),
        ):
            self.enterContext(patch.object(handoff, name, **kwargs))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def _router(self, agent, prompt_text, session_dir, **kwargs):
        if self.router_responses is not None:
            action = self.router_responses.pop(0)
            if isinstance(action, dict):
                return action
            return {"ok": True, "agent": agent, "action": action, "reason": f"model chose {action}", "attempts": 1}
        return {"ok": False, "agent": agent, "action": None, "reason": "", "attempts": 1, "error": "rule_fallback_stub"}

    def run_handoff(self, *args):
        with patch.object(sys, "argv", ["handoff.py", "run", *args]):
            return handoff.main()

    def summaries(self):
        rows = (json.loads(path.read_text()) for path in handoff.AUDIT.glob("handoff/*_summary.json"))
        return {(r["stage"], r["round"]): r for r in rows}

    def write_legacy_capped_summary(self, *, reached, submission_errors=()):
        tag = f"{GF2}_r1_legacy"
        path = handoff.AUDIT / "handoff" / f"{tag}_summary.json"
        path.parent.mkdir(parents=True)
        clock = {"participants": AGENTS, "budget_hours": 24, "start": 123, "stage": GF2, "round": 1}
        archive = handoff.AUDIT / "rounds" / tag
        archive.mkdir(parents=True)
        (archive / "round.json").write_text(json.dumps(dict(clock, status="stopped")))
        path.write_text(json.dumps({
            "stage": GF2,
            "round": 1,
            "clock": dict(clock, status="running"),
            "sessions": {agent: {"returncode": 0, "timed_out": False} for agent in AGENTS},
            "submission_errors": list(submission_errors),
            "target_reached": dict.fromkeys(AGENTS, reached),
            "handoff_decision": "stop_max_rounds_reached",
            "next_plan": None,
            "archive_stdout": json.dumps({"archived": True, "path": str(archive)}),
        }))
        return archive

    def quota(self, _threshold):
        if self.quota_pauses and self.started:
            return {
                "ok": False,
                "weekly_remaining_pct": 0,
                "weekly_reset_utc": None,
                "weekly_reset_cst": "-",
            }
        return self.healthy_quota

    def audit(self, _agent, stage, *_args, **_kwargs):
        matching = [key[:2] for key in self.started if key[0] == stage]
        score = self.points[matching[-1]] if matching else None
        return {
            "best_run": {"model": "model", "psnr": score} if score is not None else None,
            "tag_matches_submission": score is not None,
            "final_md_exists": score is not None,
            "research_md_exists": score is not None,
            "matches_operator_template": True,
            "active_runs": [],
        }

    def finish_runs(self, agents, stage):
        self.assertEqual(stage, self.clock["stage"])
        self.assertEqual(agents, self.participants)
        self.assertEqual(self.clock_steps[-1], "start")
        self.clock_steps.append("training_finished")

    def panctl(self, command, *args, **_kwargs):
        if command == "status":
            result = self.clock or {"active": False}
        elif command == "start":
            self.assertIsNone(self.clock)
            options = dict(zip(args[::2], args[1::2]))
            stage, round_num = options["--stage"], int(options["--round"])
            self.assertLess(len(self.started), self.max_starts, "Orchestrator started too many simulated rounds")
            self.assertIn((stage, round_num), self.points, "Orchestrator opened an unexpected simulated round")
            hours = float(options["--hours"])
            self.started.append((stage, round_num, hours))
            result = self.clock = {
                "status": "running",
                "active": True,
                "stage": stage,
                "round": round_num,
                "start": len(self.started),
                "hard_end": time.time() + 10,
                "participants": self.participants,
            }
            self.clock_steps.append(command)
        elif command == "stop":
            self.assertEqual(self.clock_steps[-1], "training_finished")
            self.assertEqual(args, (str(self.clock["start"]),))
            self.clock.update(status="stopped", active=False)
            self.clock_steps.append(command)
            result = self.clock
        elif command == "archive":
            self.assertEqual(self.clock["status"], "stopped")
            self.assertEqual(args[1], str(self.clock["start"]))
            archive = handoff.AUDIT / "rounds" / args[0]
            archive.mkdir(parents=True)
            (archive / "round.json").write_text(json.dumps(self.clock))
            self.clock = None
            self.clock_steps.append(command)
            result = {"archived": True, "path": str(archive)}
        else:
            self.fail(f"Unexpected panctl command {command!r}")
        return subprocess.CompletedProcess([], 0, json.dumps(result), "")

    def test_gf2_target_hands_off_to_wv3(self):
        self.points[GF2, 1] = 48.8
        self.points[WV3, 1] = 31.5
        self.assertEqual(self.run_handoff("--stage", GF2), 0)
        self.assertEqual(self.started, [(GF2, 1, 24), (WV3, 1, 24)])
        summary = self.summaries()[GF2, 1]
        self.assertEqual(summary["handoff_decision"], "auto_handoff_next_stage")
        self.assertEqual((summary["next_stage"], summary["next_round"]), (WV3, 1))

    def test_scoped_astra_uses_default_stage_hours_and_notifies_the_handoff(self):
        self.participants = ["astra"]
        self.points[WV2, 1] = 43.0
        self.points[GF2, 1] = 48.8
        self.points[WV3, 1] = 31.5
        with patch.object(handoff, "SCOPE", "astra"):
            self.assertEqual(self.run_handoff(), 0)
        self.assertEqual(self.started, [(WV2, 1, 11), (GF2, 1, 24), (WV3, 1, 24)])
        summaries = self.summaries()
        for summary in summaries.values():
            self.assertEqual(list(summary["sessions"]), self.participants)
        self.assertEqual(summaries[WV2, 1]["next_stage"], GF2)
        self.assertTrue(summaries[WV2, 1]["next_command"].startswith("env PAN_ROOM_SCOPE=astra "))
        completes = [call.args for call in self.notifications.call_args_list if call.args[0] == "round_complete"]
        self.assertEqual(len(completes), 3)
        self.assertIn("WV2 R1", completes[0][1])
        self.assertIn("auto_handoff_next_stage", completes[0][1])
        self.assertIn("GF2 R1", completes[1][1])
        self.assertIn("auto_handoff_next_stage", completes[1][1])
        self.assertIn("WV3 R1", completes[2][1])
        self.assertIn("target_reached_all", completes[2][1])

    def test_same_dataset_rounds_and_cross_dataset_handoffs_use_new_sessions(self):
        self.points = {
            (stage, round_num): passing if round_num == 4 else failing
            for stage, failing, passing in ((WV2, 42.3, 43.0), (GF2, 47.9, 48.8), (WV3, 31.3, 31.5))
            for round_num in range(1, 5)
        }
        expected = [(stage, number, hours) for stage, hours in ((WV2, 3.5), (GF2, 24), (WV3, 24))
                    for number in range(1, 5)]
        self.max_starts = len(expected)
        with patch.dict(os.environ, {"CODEX_THREAD_ID": "parent-thread", "CODEX_TOOL_CALL_ID": "parent-tool-call"}):
            self.assertEqual(self.run_handoff("--hours", "3.5"), 0)
        self.assertEqual(self.started, expected)
        self.assertEqual(self.clock_steps, ["start", "training_finished", "stop", "archive"] * len(expected))
        rounds = self.summaries()
        route = [(stage, number) for stage, number, _ in expected]
        self.assertEqual(set(rounds), set(route))
        ids = []
        for (stage, number), next_round in zip(route, route[1:] + [None]):
            with self.subTest(stage=stage, round=number):
                summary = rounds[stage, number]
                self.assertFalse(summary["submission_errors"])
                if next_round is None:
                    self.assertEqual(summary["handoff_decision"], "target_reached_all")
                    self.assertIsNone(summary["next_command"])
                else:
                    decision = "auto_handoff_next_round" if next_round[0] == stage else "auto_handoff_next_stage"
                    self.assertEqual(summary["handoff_decision"], decision)
                    self.assertEqual((summary["next_stage"], summary["next_round"]), next_round)
                    self.assertNotIn("remaining", summary["next_plan"])
                    self.assertNotIn("--max-", summary["next_command"])
                self.assertEqual(set(summary["sessions"]), set(AGENTS))
                for agent in AGENTS:
                    session = summary["sessions"][agent]
                    event = json.loads(Path(session["events_log"]).read_text().splitlines()[0])
                    id_key = "thread_id" if agent == "astra" else "conversation_id"
                    self.assertEqual(session["session_id"], event[id_key])
                    self.assertEqual(Path(session["last_message"]).read_text().strip(), f"{agent.title()} report")
                    ids.append(session["session_id"])
        self.assertEqual(len(set(ids)), 24)

    def test_a_high_round_number_still_continues_until_target_is_reached(self):
        self.points = {(WV3, 999): 31.3, (WV3, 1000): 31.5}
        self.assertEqual(self.run_handoff("--stage", WV3, "--start-round", "999"), 0)
        self.assertEqual(self.started, [(WV3, 999, 24), (WV3, 1000, 24)])
        summaries = self.summaries()
        self.assertEqual(summaries[WV3, 999]["target_reached"], dict.fromkeys(AGENTS, False))
        self.assertEqual(summaries[WV3, 999]["handoff_decision"], "auto_handoff_next_round")
        self.assertEqual(summaries[WV3, 1000]["handoff_decision"], "target_reached_all")
        self.assertIsNone(summaries[WV3, 1000]["next_command"])

    def test_legacy_cli_flags_cannot_cap_rounds_or_delay_crossing_after_target(self):
        self.points[WV3, 1] = 31.5
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            self.assertEqual(self.run_handoff("--stage", GF2, "--max-gf2-rounds=1",
                                              "--max-wv3-rounds", "4", "--continue-policy", "always"), 0)
        self.assertEqual(self.started, [(GF2, 1, 24), (GF2, 2, 24), (WV3, 1, 24)])
        self.assertIn("--max-gf2-rounds", stderr.getvalue())
        self.assertNotIn("--max-", self.summaries()[GF2, 1]["next_command"])

    def test_single_stage_continues_until_target_without_switching_datasets(self):
        self.assertEqual(self.run_handoff("--stage", GF2, "--single-stage"), 0)
        self.assertEqual(self.started, [(GF2, 1, 24), (GF2, 2, 24)])
        summary = self.summaries()[GF2, 2]
        self.assertEqual(summary["target_reached"], dict.fromkeys(AGENTS, True))
        self.assertIsNone(summary["next_command"])

    def test_reused_session_blocks_cross_dataset_handoff(self):
        self.points[WV2, 1] = 43.0
        self.points[GF2, 1] = 48.8
        with patch.dict(os.environ, {"TEST_PAN_DUPLICATE_SESSION": "1"}), self.assertLogs(level="ERROR"):
            self.assertEqual(self.run_handoff(), 3)
        self.assertEqual(self.started, [(WV2, 1, 11), (GF2, 1, 24)])
        summary = self.summaries()[GF2, 1]
        self.assertEqual(summary["handoff_decision"], "stop_incomplete_round")
        self.assertTrue(summary["submission_errors"])
        self.assertIsNone(summary["next_command"])

    def pause_between_wv2_and_gf2(self):
        self.points[WV2, 1] = 43.0
        self.quota_pauses = True
        self.assertEqual(self.run_handoff("--hours", "3"), 75)
        self.assertEqual(self.started, [(WV2, 1, 3)])
        self.assertIsNone(self.clock)
        pause_path, = handoff.AUDIT.glob("handoff/*_paused_low_quota.json")
        pause = json.loads(pause_path.read_text())
        self.assertEqual((pause["stage"], pause["round"]), (GF2, 1))
        self.quota_pauses = False
        return shlex.split(pause["resume_command"])

    def test_cross_stage_quota_pause_resumes_the_correct_round(self):
        self.points[WV3, 1] = 31.5
        args = self.pause_between_wv2_and_gf2()
        self.assertEqual(self.run_handoff(*args[args.index("run") + 1:]), 0)
        self.assertEqual(self.started, [(WV2, 1, 3), (GF2, 1, 24), (GF2, 2, 24), (WV3, 1, 24)])

    def test_plain_restart_continues_pending_stage_without_replaying_previous_round(self):
        self.pause_between_wv2_and_gf2()
        self.assertEqual(self.run_handoff(), 0)
        expected = [(WV2, 1, 3), (GF2, 1, 24), (GF2, 2, 24), (WV3, 1, 24), (WV3, 2, 24)]
        self.assertEqual(self.started, expected)
        with self.assertRaises(SystemExit):
            self.run_handoff()
        self.assertEqual(self.started, expected)

    def test_plain_restart_ignores_round_caps_in_legacy_handoff_records(self):
        self.pause_between_wv2_and_gf2()
        summary_path, = handoff.AUDIT.glob("handoff/*_summary.json")
        legacy_summary = json.loads(summary_path.read_text())
        legacy_summary["next_plan"]["remaining"] = 1
        legacy_summary["run_options"].update(max_wv2_rounds=1, max_gf2_rounds=1, max_wv3_rounds=1)
        summary_path.write_text(json.dumps(legacy_summary))
        self.assertEqual(self.run_handoff(), 0)
        self.assertEqual(self.started, [(WV2, 1, 3), (GF2, 1, 24), (GF2, 2, 24), (WV3, 1, 24), (WV3, 2, 24)])
        self.assertNotIn("--max-", self.summaries()[GF2, 1]["next_command"])

    def test_plain_restart_continues_a_below_target_legacy_capped_stage(self):
        self.write_legacy_capped_summary(reached=False)
        self.points[WV3, 1] = 31.5
        self.assertEqual(self.run_handoff(), 0)
        self.assertEqual(self.started, [(GF2, 2, 24), (WV3, 1, 24)])

    def test_plain_restart_advances_a_passing_legacy_capped_stage(self):
        self.write_legacy_capped_summary(reached=True)
        self.points[WV3, 1] = 31.5
        self.assertEqual(self.run_handoff(), 0)
        self.assertEqual(self.started, [(WV3, 1, 24)])

    def test_incomplete_legacy_submission_cannot_resume(self):
        self.write_legacy_capped_summary(reached=True, submission_errors=("Missing report.",))
        with self.assertRaises(SystemExit):
            self.run_handoff()
        self.assertFalse(self.started)

    def test_legacy_summary_cannot_resume_with_the_wrong_archived_clock(self):
        archive = self.write_legacy_capped_summary(reached=True)
        state_path = archive / "round.json"
        state = json.loads(state_path.read_text())
        state["start"] += 1
        state_path.write_text(json.dumps(state))
        with self.assertRaises(SystemExit):
            self.run_handoff()
        self.assertFalse(self.started)

    def test_plain_restart_keeps_single_stage_threshold_and_model(self):
        self.points[WV2, 2] = 44.5
        self.quota_pauses = True
        self.assertEqual(self.run_handoff("--single-stage", "--wv2-target", "44.1",
                                          "--gemini-model", "custom gemini"), 75)
        self.assertEqual(self.started, [(WV2, 1, 11)])
        self.quota_pauses = False
        self.assertEqual(self.run_handoff(), 0)
        self.assertEqual(self.started, [(WV2, 1, 11), (WV2, 2, 11)])
        summary = self.summaries()[WV2, 2]
        self.assertEqual(summary["target_psnr"], 44.1)
        event_log = Path(summary["sessions"]["gemini"]["events_log"])
        init = json.loads(event_log.read_text().splitlines()[0])
        self.assertEqual(init["init"]["model"], "custom gemini")
        self.assertIsNone(summary["next_command"])

    def test_explicit_rerun_does_not_repeat_an_already_completed_later_stage(self):
        self.points[GF2, 1] = 48.8
        self.points[WV3, 1] = 31.5
        self.assertEqual(self.run_handoff("--stage", GF2), 0)
        with self.assertRaises(SystemExit):
            self.run_handoff("--stage", GF2, "--start-round", "1")
        self.assertEqual(self.started, [(GF2, 1, 24), (WV3, 1, 24), (GF2, 1, 24)])

    def test_model_router_full_automatic_rollback_and_readvance(self):
        self.participants = ["astra"]
        self.points = {
            (WV2, 1): 42.8,
            (GF2, 1): 47.2,
            (WV2, 2): 42.9,
            (GF2, 2): 48.5,
            (WV3, 1): 31.6,
        }
        # WV2 R1 -> GF2 R1 -> L3 rollback to WV2 R2 -> re-advance to GF2 R2 -> WV3 R1 -> done
        self.router_responses = [GF2, WV2, GF2, WV3, "done"]
        with patch.object(handoff, "SCOPE", "astra"):
            self.assertEqual(self.run_handoff("--stage", WV2), 0)
        self.assertEqual(self.started, [
            (WV2, 1, 11), (GF2, 1, 24), (WV2, 2, 11), (GF2, 2, 24), (WV3, 1, 24),
        ])
        rounds = self.summaries()
        self.assertEqual(rounds[GF2, 1]["handoff_decision"], "auto_handoff_rollback")
        self.assertEqual((rounds[GF2, 1]["next_stage"], rounds[GF2, 1]["next_round"]), (WV2, 2))
        self.assertEqual(rounds[GF2, 1]["next_plan"]["rollback_from"]["stage"], GF2)
        self.assertEqual(rounds[GF2, 1]["next_plan"]["rollback_from"]["round"], 1)
        # Verify the WV2 R2 session prompt contains the objective rollback notice AND untouched template body.
        wv2_r2_prompt = Path(rounds[WV2, 2]["session_dir"], "astra.prompt.md").read_text(encoding="utf-8")
        self.assertIn("从 GF2 Round 1 回撤至 WV2 的第 2 轮", wv2_r2_prompt)
        self.assertIn("reports/gf2/FINAL.md", wv2_r2_prompt)
        self.assertIn("Stage 1 · WV2 `Round 2` 续跑", wv2_r2_prompt)
        # Verify rollback notification was sent.
        self.assertTrue(any(c.args[0] == "round_rollback" for c in self.notifications.call_args_list))
        self.assertEqual(rounds[WV3, 1]["handoff_decision"], "target_reached_all")

    def test_model_router_allows_stay_after_reaching_target(self):
        self.participants = ["gemini"]
        self.points = {(WV2, 1): 42.65, (WV2, 2): 42.85, (GF2, 1): 48.2, (WV3, 1): 31.6}
        # Model chooses to stay on WV2 R2 even though R1 already reached 42.65!
        self.router_responses = [WV2, GF2, WV3, "done"]
        with patch.object(handoff, "SCOPE", "gemini"):
            self.assertEqual(self.run_handoff("--stage", WV2), 0)
        self.assertEqual(self.started, [(WV2, 1, 11), (WV2, 2, 11), (GF2, 1, 24), (WV3, 1, 24)])
        self.assertEqual(self.summaries()[WV2, 1]["handoff_decision"], "auto_handoff_next_round")
        self.assertIsNone(self.summaries()[WV2, 1]["router"]["guardrail_override"])

    def test_guardrail_blocks_premature_advance_below_target(self):
        self.participants = ["gemini"]
        self.points = {(WV2, 1): 42.3, (WV2, 2): 42.8, (GF2, 1): 48.2, (WV3, 1): 31.6}
        # Below target on WV2 R1, model hallucinates jumping to GF2 -> guardrail must keep it on WV2 R2.
        self.router_responses = [GF2, GF2, WV3, "done"]
        with patch.object(handoff, "SCOPE", "gemini"):
            self.assertEqual(self.run_handoff("--stage", WV2), 0)
        self.assertEqual(self.started, [(WV2, 1, 11), (WV2, 2, 11), (GF2, 1, 24), (WV3, 1, 24)])
        s1 = self.summaries()[WV2, 1]
        self.assertEqual(s1["router"]["raw_action"], GF2)
        self.assertEqual(s1["router"]["final_action"], WV2)
        self.assertEqual(s1["router"]["guardrail_override"], "blocked_premature_advance_below_target")

    def test_rollback_quota_pause_preserves_rollback_context_on_resume(self):
        self.participants = ["gemini"]
        self.points = {(GF2, 1): 47.1, (WV2, 1): 42.8, (GF2, 2): 48.3, (WV3, 1): 31.5}
        self.router_responses = [WV2, GF2, WV3, "done"]
        self.quota_pauses = True
        with patch.object(handoff, "SCOPE", "gemini"):
            self.assertEqual(self.run_handoff("--stage", GF2), 75)
        self.assertEqual(self.started, [(GF2, 1, 24)])
        pause_path, = handoff.AUDIT.glob("handoff/*_paused_low_quota.json")
        pause = json.loads(pause_path.read_text())
        self.assertIn("--rollback-from stage2_gf2:1", pause["resume_command"])
        self.assertIn("--cycle-cutoff", pause["resume_command"])
        self.quota_pauses = False
        with patch.object(handoff, "SCOPE", "gemini"):
            self.assertEqual(self.run_handoff(), 0)
        self.assertEqual(self.started, [(GF2, 1, 24), (WV2, 1, 11), (GF2, 2, 24), (WV3, 1, 24)])
        wv2_prompt = Path(self.summaries()[WV2, 1]["session_dir"], "gemini.prompt.md").read_text(encoding="utf-8")
        self.assertIn("从 GF2 Round 1 回撤至 WV2 的第 1 轮", wv2_prompt)

    def test_optional_stagnant_rounds_circuit_breaker(self):
        self.participants = ["astra"]
        self.points = {(GF2, 1): 47.8, (GF2, 2): 47.8, (GF2, 3): 47.8}
        with patch.object(handoff, "SCOPE", "astra"):
            self.assertEqual(self.run_handoff("--stage", GF2, "--max-stagnant-rounds", "2"), 0)
        # Round 1 improves from None -> 47.8 (streak=0); R2 & R3 do not improve -> streak=2 -> stop.
        self.assertEqual(self.started, [(GF2, 1, 24), (GF2, 2, 24), (GF2, 3, 24)])
        summary = self.summaries()[GF2, 3]
        self.assertEqual(summary["handoff_decision"], "stop_stagnant_rounds")
        self.assertEqual(summary["stagnant_rounds"], 2)
        self.assertIsNone(summary["next_command"])

    def test_read_history_chronological_handles_rollback_and_ignores_mtime(self):
        hdir = handoff.AUDIT / "handoff"
        hdir.mkdir(parents=True)
        wv2_r1 = hdir / "stage1_wv2_r1_20261214T120000Z_summary.json"
        gf2_r1 = hdir / "stage2_gf2_r1_20261215T120000Z_summary.json"
        wv2_r2_rb = hdir / "stage1_wv2_r2_20261216T120000Z_summary.json"
        wv2_r1.write_text(json.dumps({
            "stage": WV2, "round": 1, "timestamp_utc": "2026-12-14T12:00:00+00:00",
            "sessions": {"astra": {"returncode": 0}}, "handoff_decision": "auto_handoff_next_stage",
        }))
        gf2_r1.write_text(json.dumps({
            "stage": GF2, "round": 1, "timestamp_utc": "2026-12-15T12:00:00+00:00",
            "sessions": {"astra": {"returncode": 0}}, "handoff_decision": "auto_handoff_rollback",
        }))
        wv2_r2_rb.write_text(json.dumps({
            "stage": WV2, "round": 2, "timestamp_utc": "2026-12-16T12:00:00+00:00",
            "sessions": {"astra": {"returncode": 0}}, "handoff_decision": "auto_handoff_next_round",
        }))
        # Tamper mtime of the oldest file to be far in the future.
        future = time.time() + 3600
        os.utime(wv2_r1, (future, future))
        latest, highest = handoff.read_history(["astra"])
        self.assertEqual((latest["stage"], latest["round"]), (WV2, 2))
        self.assertEqual(highest, {WV2: 2, GF2: 1})


if __name__ == "__main__":
    unittest.main()

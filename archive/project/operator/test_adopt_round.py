"""Verify legacy single-room handoff using isolated clock and submission records."""
import contextlib
import fcntl
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import adopt_round as adopt
import launch_auto as launch


class AdoptRound(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.room = "gemini"
        self.directory = self.root / "audit/single" / self.room
        self.directory.mkdir(parents=True)
        self.state_path = self.directory / "orchestrator.json"
        self.clock_path = self.directory / "round.json"
        self.tag = "stage1_wv2_r2_test"
        self.archive = self.directory / "rounds" / self.tag
        self.log_file = str(self.directory / "old_orchestrator.log")
        self.op = self.root / "operator"
        self.start = 1600000001.5
        self.clock = dict(start=self.start, participants=[self.room], stage="stage1_wv2", round=2, status="running")
        self.state = dict(
            state="running", supervisor_pid=123, started_at_utc="2020-09-13T12:26:40+00:00",
            log_file=self.log_file,
            command=[sys.executable, "-u", str(self.op / "handoff.py"), "run",
                     "--agents", self.room, "--stage", "stage1_wv2", "--start-round", "2",
                     "--max-wv2-rounds", "1", "--hours", "11", "--grace-hours", "4", "--ignore-quota-check",
                     "--gemini-model", "custom model"],
        )
        self.audit = dict(head="commit", expected_tag_sha="tag", best_run={"psnr": 43.0},
                          matches_operator_template=True, final_md_exists=True,
                          research_md_exists=True, tag_matches_submission=True)
        self.write(self.state_path, self.state)
        self.write(self.clock_path, self.clock)
        self.enterContext(patch.multiple(adopt, BASE=self.root, OPERATOR=self.op))
        self.enterContext(patch.object(adopt, "audit_room", return_value=self.audit))
        self.enterContext(patch.object(adopt, "supervisor_alive", side_effect=lambda s: s["state"] == "running"))
        self.router_mock = self.enterContext(patch("handoff.query_model_router", side_effect=self._default_router))
        self.run_cmd = self.enterContext(patch.object(adopt.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)))
        self.stdout = self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def _default_router(self, agent, prompt_text, session_dir, **kwargs):
        # Default test stub simulates router failure -> deterministic fallback unless overridden per test.
        return {"ok": False, "agent": agent, "action": None, "reason": "", "attempts": 1, "error": "stub"}

    @staticmethod
    def write(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))

    def finish(self, reached=True, **overrides):
        self.clock_path.unlink()
        self.write(self.archive / "round.json", dict(self.clock, status="stopped"))
        events = self.directory / "sessions" / self.tag / f"{self.room}.events.jsonl"
        self.write(events, {"event": "init", "conversation_id": "legacy-chat"})
        self.audit["best_run"]["psnr"] = 43.0 if reached else 42.0
        summary = dict(
            timestamp_utc="2020-09-13T13:00:00+00:00", clock=self.clock, stage=self.clock["stage"],
            round=self.clock["round"], archive_stdout=json.dumps(dict(archived=True, path=str(self.archive))),
            handoff_decision="stop_max_rounds_reached", submission_errors=[], next_command=None,
            sessions={self.room: dict(returncode=0, events_log=str(events))},
            target_reached={self.room: reached}, target_psnr=42.6, audits={self.room: self.audit},
        )
        summary.update(overrides)
        self.write(self.directory / "handoff" / f"{self.tag}_summary.json", summary)
        self.state.update(state="completed", finished_at_utc="2020-09-13T13:00:01+00:00", returncode=0)
        self.write(self.state_path, self.state)

    def test_completed_check_does_not_launch(self):
        self.finish()
        self.assertEqual(adopt.adopt(self.room, self.start, check=True), 0)
        self.assertIn("--stage stage2_gf2 --start-round 1", self.stdout.getvalue())
        self.assertIn("--require-unstarted-round", self.stdout.getvalue())
        self.run_cmd.assert_not_called()

    def test_waits_for_active_source_before_crossing_stages(self):
        def finish_while_waiting(_):
            self.run_cmd.assert_not_called()
            self.finish()

        with patch.object(adopt.time, "sleep", side_effect=finish_while_waiting):
            self.assertEqual(adopt.adopt(self.room, self.start, check=False), 0)
        argv = self.run_cmd.call_args.args[0]
        self.assertEqual(argv[argv.index("--stage") + 1], "stage2_gf2")
        self.assertEqual(argv[argv.index("--start-round") + 1], "1")
        self.assertEqual(argv[argv.index("--gemini-model") + 1], "custom model")
        self.assertIn("--require-unstarted-round", argv)
        self.assertNotIn("--max-wv2-rounds", argv)
        self.assertIn("--ignore-quota-check", argv)
        self.assertNotIn("--hours", argv)
        self.assertEqual(self.run_cmd.call_args.kwargs["env"]["PAN_ROOM_SCOPE"], self.room)
        self.assertEqual(self.run_cmd.call_args.kwargs["env"]["PAN_ADOPT_FROM_LOG"], self.log_file)

    def test_rereads_terminal_state_if_supervisor_just_exited(self):
        def just_exited(state):
            if state["state"] == "running" and self.clock_path.exists():
                self.finish()
            return False

        with patch.object(adopt, "supervisor_alive", side_effect=just_exited):
            self.assertEqual(adopt.adopt(self.room, self.start, check=False), 0)
        self.run_cmd.assert_called_once()

    def test_below_target_continues_without_old_limit(self):
        self.finish(reached=False)
        self.assertEqual(adopt.adopt(self.room, self.start, check=False), 0)
        argv = self.run_cmd.call_args.args[0]
        self.assertEqual(argv[argv.index("--stage") + 1], "stage1_wv2")
        self.assertEqual(argv[argv.index("--start-round") + 1], "3")
        self.assertIn("--require-unstarted-round", argv)
        self.assertNotIn("--max-wv2-rounds", argv)
        self.assertEqual(argv[argv.index("--hours") + 1], "11")

    def configure_wv3_source(self):
        self.clock.update(stage="stage3_wv3", round=1)
        cmd = self.state["command"]
        for flag, value in (("--stage", "stage3_wv3"), ("--start-round", "1"), ("--hours", "24")):
            cmd[cmd.index(flag) + 1] = value
        cmd.extend(["--max-gf2-rounds", "1", "--max-wv3-rounds", "1"])
        self.write(self.state_path, self.state)
        self.write(self.clock_path, self.clock)

    def test_wv3_below_target_restarts_at_next_wv3_round(self):
        self.configure_wv3_source()
        self.finish(reached=False, next_stage=None, next_round=None, next_plan=None)
        self.assertEqual(adopt.adopt(self.room, self.start, check=False), 0)
        argv = self.run_cmd.call_args.args[0]
        self.assertEqual(argv[argv.index("--stage") + 1], "stage3_wv3")
        self.assertEqual(argv[argv.index("--start-round") + 1], "2")
        self.assertFalse(any(flag.startswith("--max-") for flag in argv))
        self.assertIn("--require-unstarted-round", argv)

    def test_wv3_at_target_completes(self):
        self.configure_wv3_source()
        self.finish(handoff_decision="target_reached_all")
        self.assertEqual(adopt.adopt(self.room, self.start, check=False), 0)
        self.run_cmd.assert_not_called()

    def test_rejects_unclean_or_superseded_source(self):
        self.finish(submission_errors=["failed gate"])
        with self.assertRaisesRegex(ValueError, "clean terminal"):
            adopt.adopt(self.room, self.start, check=False)
        self.write(self.clock_path, dict(self.clock, start=self.start + 500))
        with self.assertRaisesRegex(ValueError, "latest round"):
            adopt.adopt(self.room, self.start, check=False)
        self.run_cmd.assert_not_called()

    def test_rejects_modified_submission(self):
        self.finish()
        self.audit["expected_tag_sha"] = "different"
        with self.assertRaisesRegex(ValueError, "changed or failed"):
            adopt.adopt(self.room, self.start, check=False)
        self.run_cmd.assert_not_called()

    def test_accepts_legacy_summary_without_complete_mtime(self):
        self.finish()
        self.audit["best_run"] = dict(self.audit["best_run"], complete_mtime=1797352260.82)
        self.assertEqual(adopt.adopt(self.room, self.start, check=True), 0)
        self.assertIn("--stage stage2_gf2 --start-round 1", self.stdout.getvalue())
        self.audit["best_run"] = dict(self.audit["best_run"], psnr=42.9)
        with self.assertRaisesRegex(ValueError, "changed or failed"):
            adopt.adopt(self.room, self.start, check=True)

    def test_accepts_symlinked_operator_path_in_legacy_command(self):
        link_root = self.root / "legacy_link"
        link_root.symlink_to(self.root)
        self.state["command"][2] = str(link_root / "operator" / "handoff.py")
        self.finish()
        self.assertEqual(adopt.adopt(self.room, self.start, check=True), 0)
        self.assertIn("--stage stage2_gf2 --start-round 1", self.stdout.getvalue())

    def test_legacy_notification_relay_can_send_completion_before_handoff(self):
        self.finish()
        prefix = self.directory / f"feishu_{int(self.start)}"

        def send_completion(_):
            self.run_cmd.assert_not_called()
            prefix.with_suffix(".jsonl").write_text('{"event":"round_complete","ok":true}\n')

        with prefix.with_suffix(".lock").open("a") as relay_lock:
            fcntl.flock(relay_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with patch.object(adopt.time, "sleep", side_effect=send_completion) as sleep:
                self.assertEqual(adopt.adopt(self.room, self.start, check=False), 0)
                sleep.assert_called_once()
        self.run_cmd.assert_called_once()

    def test_legacy_notification_relay_wait_is_bounded(self):
        prefix = self.directory / f"feishu_{int(self.start)}"
        with prefix.with_suffix(".lock").open("a") as relay_lock:
            fcntl.flock(relay_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with patch.object(adopt.time, "monotonic", side_effect=[0, 40]):
                adopt.wait_for_round_notification(self.directory, self.start)
        self.assertIn("Continuing after 40 seconds", self.stdout.getvalue())

    def test_adopt_full_automatic_rollback_from_wv3_to_wv2(self):
        self.configure_wv3_source()
        # Simulate prior WV2 R2 summary so rollback advances WV2 round number to 3.
        self.write(self.directory / "handoff" / "stage1_wv2_r2_prev_summary.json", {
            "stage": "stage1_wv2", "round": 2, "sessions": {self.room: {"returncode": 0}},
        })
        self.finish(reached=False, next_stage=None, next_round=None, next_plan=None)
        self.router_mock.side_effect = None
        self.router_mock.return_value = {
            "ok": True, "agent": self.room, "action": "stage1_wv2",
            "reason": "WV3 hit L3 ceiling; rolling back to WV2", "attempts": 1,
        }
        with patch.object(adopt, "notify_room") as notified:
            self.assertEqual(adopt.adopt(self.room, self.start, check=False), 0)
        argv = self.run_cmd.call_args.args[0]
        self.assertEqual(argv[argv.index("--stage") + 1], "stage1_wv2")
        self.assertEqual(argv[argv.index("--start-round") + 1], "3")
        self.assertEqual(argv[argv.index("--rollback-from") + 1], "stage3_wv3:1")
        cutoff = json.loads(argv[argv.index("--cycle-cutoff") + 1])
        self.assertEqual(set(cutoff), {"stage1_wv2", "stage2_gf2", "stage3_wv3"})
        notified.assert_called_once()
        self.assertEqual(notified.call_args.args[1], "round_rollback")

    def test_adopt_failure_sends_notification(self):
        stderr = io.StringIO()
        with (
            patch.object(sys, "argv", ["adopt_round.py", "--room", self.room, "--start", str(self.start)]),
            patch.object(adopt, "adopt", side_effect=ValueError("broken handoff")),
            patch.object(adopt, "notify_room") as notified,
            contextlib.redirect_stderr(stderr),
        ):
            self.assertEqual(adopt.main(), 1)
        notified.assert_called_once()
        self.assertEqual(notified.call_args.args[1], "adopt_failed")
        self.assertIn("broken handoff", notified.call_args.args[3])

    def test_launcher_rechecks_source_before_starting(self):
        self.finish()
        new_state = dict(self.state, log_file="another_launcher_started")
        self.write(self.state_path, new_state)
        with (
            patch.multiple(launch, AUDIT=self.directory, STATE_FILE=self.state_path, SCOPE=self.room),
            patch.dict(os.environ, {"PAN_ADOPT_FROM_LOG": self.log_file}),
            patch.object(sys, "argv", ["launch_auto.py", "run"]),
            patch.object(launch.subprocess, "Popen") as popen,
        ):
            with self.assertRaisesRegex(SystemExit, "source orchestrator changed"):
                launch.main()
            self.assertNotIn("PAN_ADOPT_FROM_LOG", os.environ)
        popen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
